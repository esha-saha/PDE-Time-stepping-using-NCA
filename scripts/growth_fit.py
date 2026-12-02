#!/usr/bin/env python
"""How does the rollout error grow with the number of steps n?

For each PDE and model: take the per-step error curves saved in errors.npz (all test ICs, all
seeds), use the median over ICs (averaged over seeds), and fit a power law e(n) = a * n^p
  - on the training range        n in [100, 500]
  - on the extrapolation range   n in [500, 2000]
for both the absolute (RMS) error and the relative error. p ~ 1 means linear growth,
p ~ 2 quadratic, p ~ 0 a plateau. Also reports e(2000)/e(1000) (2 for linear, 4 for quadratic)
and the R^2 of the fit.

  python scripts/growth_fit.py                 # table to stdout + figures/growth_loglog.{pdf,png}
"""
import glob
import os

import numpy as np

RES = "results"
PDES = ["heat", "burgers", "fisher", "allen_cahn", "advection", "advection_lw", "burgers2d", "advection2d"]
# advection_lw: NCA trained on Lax-Wendroff data (CFL 0.05); written by scripts/eval_advection_lw_curve.py
MODELS = [("nca", "NCA"), ("pdenet", "PDE-Net"), ("rescnn", "Local CNN"), ("fno_lr0.0001", "FNO"),
          ("icprcnn", "IC-PR-CNN"), ("pinn_mlp", "PINN")]


def curve(pde, model, key):
    cs = []
    for d in sorted(glob.glob(os.path.join(RES, pde, model, "sig0", "seed*"))):
        f = os.path.join(d, "errors.npz")
        if not os.path.exists(f) or not os.path.exists(os.path.join(d, "metrics.json")):
            continue
        a = np.load(f)[key].astype(np.float64)          # [n_max, n_ics]
        a[~np.isfinite(a)] = np.nan
        cs.append(np.nanmedian(a, axis=1))
    if not cs:
        return None
    return np.nanmean(np.stack(cs), axis=0)


def fit(c, lo, hi):
    n = np.arange(1, len(c) + 1)
    m = (n >= lo) & (n <= hi) & np.isfinite(c) & (c > 0)
    if m.sum() < 10:
        return np.nan, np.nan
    x, y = np.log(n[m]), np.log(c[m])
    p, b = np.polyfit(x, y, 1)
    r2 = 1 - np.sum((y - (p * x + b)) ** 2) / np.sum((y - y.mean()) ** 2)
    return p, r2


rows = []
print(f"{'PDE':12s} {'model':10s} | {'RMS p[100-500]':>14s} {'RMS p[500-2000]':>15s} {'R2':>5s} {'RMS 2000/1000':>13s} | "
      f"{'rel p[500-2000]':>15s} {'rel 2000/1000':>13s}")
curves = {}
for pde in PDES:
    for mk, ml in MODELS:
        rms, rel = curve(pde, mk, "rms"), curve(pde, mk, "rel")
        if rms is None or len(rms) < 2000:
            continue
        p1, _ = fit(rms, 100, 500)
        p2, r2 = fit(rms, 500, 2000)
        q2, _ = fit(rel, 500, 2000)
        print(f"{pde:12s} {ml:10s} | {p1:14.2f} {p2:15.2f} {r2:5.2f} {rms[1999] / rms[999]:13.2f} | "
              f"{q2:15.2f} {rel[1999] / rel[999]:13.2f}")
        curves[(pde, ml)] = (rms, rel)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 18, "axes.titlesize": 20, "axes.labelsize": 19, "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 17, "figure.titlesize": 19})
    TITLE = {"heat": "Heat", "burgers": "Burgers", "fisher": "Fisher\u2013KPP", "allen_cahn": "Allen\u2013Cahn",
             "burgers2d": "2D Burgers", "advection2d": "2D advection",
             "advection_lw": "Advection (Lax\u2013Wendroff)"}
    # one fixed colour per model so every panel and the shared legend agree
    COLOR = {"NCA": "#1f77b4", "PDE-Net": "#ff7f0e", "Local CNN": "#9467bd", "FNO": "#8c564b",
             "IC-PR-CNN": "#2ca02c", "PINN": "#d62728"}
    pdes = [p for p in PDES if p != "advection" and (p, "NCA") in curves]
    ncol = 3
    nr = -(-len(pdes) // ncol)                     # rows per error type
    fig, axs = plt.subplots(2 * nr, ncol, figsize=(6.2 * ncol, 4.9 * 2 * nr), squeeze=False)
    for k, lab in [(0, "RMS error"), (1, "relative error")]:
        for j, p in enumerate(pdes):
            ax = axs[k * nr + j // ncol, j % ncol]
            for (pp, ml), cc in curves.items():
                if pp == p:
                    ax.loglog(np.arange(1, 2001), cc[k][:2000], lw=4.2 if ml == "NCA" else 3.0, label=ml,
                              color=COLOR[ml], zorder=3 if ml == "NCA" else 2)
            c = curves[(p, "NCA")][k]
            n = np.arange(100, 2001)
            for sgn, ls in [(1, ":"), (2, "--")]:
                ax.loglog(n, c[999] * (n / 1000.0) ** sgn, "k" + ls, lw=2.4, label=f"$\\propto n^{sgn}$")
            ax.axvline(200 if p == "advection_lw" else 500, color="grey", lw=1.2)   # training rollout
            ax.set_title(f"{TITLE.get(p, p)} ({'RMS' if k == 0 else 'relative'})")
            ax.set_xlabel("$n$")
            if j % ncol == 0:
                ax.set_ylabel(lab)
            ax.tick_params(width=1.6, length=7)
            ax.grid(alpha=0.3, which="major", lw=0.6)
        for j in range(len(pdes), nr * ncol):
            axs[k * nr + j // ncol, j % ncol].axis("off")
    # legend from ALL panels (a model missing on heat, e.g. Local CNN, was previously left out)
    from matplotlib.lines import Line2D
    present = [ml for _, ml in MODELS if any(k[1] == ml and k[0] in pdes for k in curves)]
    h = [Line2D([], [], color=COLOR[ml], lw=4.2 if ml == "NCA" else 3.0) for ml in present]
    h += [Line2D([], [], color="k", ls=":", lw=2.4), Line2D([], [], color="k", ls="--", lw=2.4),
          Line2D([], [], color="grey", lw=1.2)]
    l = present + ["$\\propto n^1$", "$\\propto n^2$", "training rollout"]
    fig.legend(h, l, loc="lower center", ncol=min(len(l), 8), frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    os.makedirs("figures", exist_ok=True)
    for e in ("pdf", "png"):
        fig.savefig(f"figures/growth_loglog.{e}", dpi=150, bbox_inches="tight")
    print("wrote figures/growth_loglog.pdf")
except Exception as ex:  # plotting is optional
    print("plot skipped:", ex)