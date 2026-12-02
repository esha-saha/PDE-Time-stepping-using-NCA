#!/usr/bin/env python
"""Figures for the revision.

  python scripts/figures.py --results results --out figures            # error-growth curves (new Fig. 3)
  python scripts/figures.py --results results --out figures --snapshot burgers   # new Fig. 2 (needs torch)

Fig. 3 (R1.3, R3.6, R4.7): per PDE, the median relative error over the 200 test ICs (per IC
averaged over training seeds) with the inter-quartile band, log scale, training horizon marked.
Fig. 2 (R4 minor): ground truth / NCA / difference for one test IC at n = 100, 500, 1000, 2000,
larger panels, a shared colour scale per column and a symmetric diverging scale for the difference.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

MODELS = ["nca", "pdenet", "fno", "icprcnn", "pinn_mlp", "rescnn", "picnn", "persistence"]
LABEL = {"nca": "NCA", "pdenet": "PDE-Net", "fno": "FNO", "icprcnn": "IC-PR-CNN", "pinn_mlp": "PINN",
         "rescnn": "Local CNN", "picnn": "PI-CNN", "persistence": "Persistence"}
# fixed colour per model (colour-blind-safe Okabe-Ito order); persistence in grey, dashed
COLOR = {"nca": "#0072B2", "pdenet": "#E69F00", "fno": "#009E73", "icprcnn": "#CC79A7", "pinn_mlp": "#D55E00",
         "rescnn": "#56B4E9", "picnn": "#8C564B", "persistence": "#7f7f7f"}
PDES = ["heat", "burgers", "fisher", "allen_cahn", "advection", "burgers2d", "advection2d"]
FIG3_PDES = ["heat", "burgers", "allen_cahn"]
FIG3_MODELS = ["nca", "pdenet", "icprcnn", "pinn_mlp"]   # the four models available on all three PDEs
TITLE = {"heat": "Heat", "burgers": "Burgers", "fisher": "Fisher–KPP", "allen_cahn": "Allen–Cahn",
         "advection": "Advection", "burgers2d": "2D Burgers", "advection2d": "2D advection"}


def per_ic_curve(results, pde, model, sigma="0"):
    dirs = sorted(glob.glob(os.path.join(results, pde, model, f"sig{sigma}", "seed*")))
    arrs = [np.load(os.path.join(d, "errors.npz"))["rel"] for d in dirs if os.path.exists(os.path.join(d, "errors.npz"))]
    if not arrs:
        return None
    a = np.stack(arrs).astype(np.float64)        # [seeds, n_max, n_ics]
    a[~np.isfinite(a)] = np.nan
    return np.nanmean(a, axis=0)                 # [n_max, n_ics]


def error_curves(results, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 18, "axes.titlesize": 20, "axes.labelsize": 19, "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 17, "figure.titlesize": 19})
    pdes = [p for p in FIG3_PDES if os.path.isdir(os.path.join(results, p))]
    ncol = 3
    nrow = int(np.ceil(len(pdes) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(6.2 * ncol, 5.0 * nrow), squeeze=False)
    for ax, p in zip(axs.flat, pdes):
        for m in FIG3_MODELS:
            c = per_ic_curve(results, p, m)
            if c is None and m == "fno":
                c = per_ic_curve(results, p, "fno_lr0.0001")
            if c is None:
                continue
            c = c[:1000]   # main-text figure stops at T = 1000; n up to 2000 is in Appendix C
            n = np.arange(1, c.shape[0] + 1)
            med = np.nanmedian(c, axis=1)
            q25, q75 = np.nanpercentile(c, 25, axis=1), np.nanpercentile(c, 75, axis=1)
            ls = "--" if m == "persistence" else "-"
            ax.plot(n, med, ls, color=COLOR[m], lw=4.2 if m == "nca" else 3.0, label=LABEL[m])
            if m != "persistence":
                ax.fill_between(n, q25, q75, color=COLOR[m], alpha=0.25, lw=0)
        ax.axvline(500, color="k", lw=1.5, ls=":")
        ax.tick_params(width=1.6, length=7)
        ax.set_yscale("log")
        ax.set_title(TITLE[p])
        ax.set_xlabel("rollout step $n$")
        ax.set_ylabel("relative $\\ell_2$ error")
        ax.grid(alpha=0.3, which="both", lw=0.5)
    for ax in list(axs.flat)[len(pdes):]:
        ax.axis("off")
    h, l = axs.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=min(len(l), 4), frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig3_error_growth.{ext}"), dpi=200, bbox_inches="tight")
    print(f"wrote {out}/fig3_error_growth.pdf")


def snapshot(results, data, out, pde_name, model_name="nca", seed=0, ic_index=0, steps=(100, 500, 800, 1000)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 18, "axes.titlesize": 20, "axes.labelsize": 19, "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 17, "figure.titlesize": 19})
    import torch
    from nca_pde.models import build_model
    from nca_pde.pdes import make_pde, test_ics
    torch.set_num_threads(4)   # login nodes enforce a CPU-time limit; many threads burn it fast
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run = os.path.join(results, pde_name, model_name, "sig0", f"seed{seed}")
    cfg = json.load(open(os.path.join(run, "metrics.json")))["config"]
    pde = make_pde(pde_name, N=cfg.get("N", 64), ac_scale=cfg["pde_desc"].get("scale", 5.0),
                   burgers_upwind=cfg["pde_desc"].get("upwind", "signed"))
    model = build_model(model_name)
    model.load_state_dict(torch.load(os.path.join(run, "ckpt.pt"), map_location="cpu", weights_only=False)["model"])
    model.to(dev).eval()
    u0 = test_ics(pde_name, n_ics=cfg["n_test"], N=pde.N, ic_kind=cfg["ic_kind"], cache_dir=data)[ic_index:ic_index + 1].to(dev)
    gen = torch.Generator().manual_seed(7)
    snaps = {}
    with torch.no_grad():
        u, z = u0.clone(), model.init_state(u0, gen).to(dev)
        for n in range(1, max(steps) + 1):
            u, z = pde.step(u), model(z)
            if n in steps:
                snaps[n] = (u[0, 0].cpu().numpy(), model.observe(z)[0, 0].cpu().numpy())
    ext = [0, pde.L, 0, pde.L]
    fig, axs = plt.subplots(3, len(steps), figsize=(3.4 * len(steps), 9.6))
    for j, n in enumerate(steps):
        gt, pr = snaps[n]
        lo, hi = min(gt.min(), pr.min()), max(gt.max(), pr.max())
        for i, (img, cm, vmin, vmax) in enumerate([(gt, "viridis", lo, hi), (pr, "viridis", lo, hi)]):
            im = axs[i, j].imshow(img, cmap=cm, vmin=vmin, vmax=vmax, origin="lower", extent=ext)
            fig.colorbar(im, ax=axs[i, j], fraction=0.046, pad=0.03)
        d = gt - pr
        dm = np.abs(d).max()
        im = axs[2, j].imshow(d, cmap="RdBu_r", vmin=-dm, vmax=dm, origin="lower", extent=ext)
        fig.colorbar(im, ax=axs[2, j], fraction=0.046, pad=0.03)
        axs[0, j].set_title(f"$n={n}$, $t={n*pde.dt:.3g}$", fontsize=20)
        for i in range(3):
            axs[i, j].set_xticks([0, 1, 2])
            axs[i, j].set_yticks([0, 1, 2])
    for i, lab in enumerate(["finite difference", LABEL.get(model_name, model_name), "difference"]):
        axs[i, 0].set_ylabel(lab, fontsize=20)
    fig.tight_layout()
    os.makedirs(out, exist_ok=True)
    for e in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig2_snapshot_{pde_name}.{e}"), dpi=200, bbox_inches="tight")
    print(f"wrote {out}/fig2_snapshot_{pde_name}.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--snapshot", default=None, help="PDE name for the new Figure 2")
    ap.add_argument("--ic_index", type=int, default=0)
    a = ap.parse_args()
    error_curves(a.results, a.out)
    if a.snapshot:
        snapshot(a.results, a.data, a.out, a.snapshot, ic_index=a.ic_index)


if __name__ == "__main__":
    main()
 