#!/usr/bin/env python
"""Collect every results/<pde>/<model>/sig<s>/seed<k>/metrics.json into the revised tables.

  python scripts/aggregate.py --results results --out tables

Writes CSV + LaTeX (booktabs) for:
  T4_main            mean over seeds of the per-seed mean rel. error, +- SD ACROSS SEEDS (R1.3), sigma=0
  T4b_distribution   median over ICs [IQR] and failure counts (rel>1 or non-finite) (R3.6, R4.7)
  T5_noise           sigma in {0, 5%, 10%}; paired NCA difference vs clean with bootstrap 95% CI (R1.4, R4.6)
  T6_gates           scale-invariant importance shares + eval-time removal (R1.5, R3.4, R4.4)
  T7_ablation        NCA component ablation / retrained operator removal (R3.1)
  T8_reference       model-vs-FD, model-vs-reference, FD-vs-reference (R3.5, R4.2)
  T9_cost            params, training time, inference time vs FD, break-even (R1.8, R3.7, R4.8)
  latent_zero        NCA with zero vs random latent initialisation (R4 minor)
and checks.txt: anomaly report (identical rows across configurations, noise fingerprint
mismatches, unfinished / diverged runs, CFL violations) - run it before trusting any table.
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

PDE_ORDER = ["heat", "burgers", "fisher", "allen_cahn", "advection", "burgers2d", "advection2d"]
PDE_LABEL = {"heat": "Heat", "burgers": "Burgers", "fisher": "Fisher--KPP", "allen_cahn": "Allen--Cahn",
             "advection": "Advection", "burgers2d": "2D Burgers", "advection2d": "2D Advection"}
MODEL_ORDER = ["nca", "pdenet", "pdenet_moment", "fno", "rescnn", "picnn", "icprcnn", "pinn_mlp", "persistence"]
MODEL_LABEL = {"nca": "NCA", "pdenet": "PDE-Net", "pdenet_moment": "PDE-Net (moment)", "fno": "FNO",
               "rescnn": "Local res-CNN", "picnn": "PI-CNN (time-marching)", "icprcnn": "IC-PR-CNN", "pinn_mlp": "PINN (MLP, autograd)",
               "persistence": "Persistence", "nca_nogate": "NCA, no gates", "nca_learnstencil": "NCA, learned stencils",
               "nca_c1": "NCA, $C{=}1$ (no latent)", "nca_featnorm": "NCA, normalised features",
               "nca_no_I": "NCA without $I$", "nca_no_dx": "NCA without $\\partial_x$",
               "nca_no_dy": "NCA without $\\partial_y$", "nca_no_lap": "NCA without $\\Delta$",
               "nca_c64": "NCA, $C{=}64$"}
H_MAIN = ["100", "200", "600", "1000", "2000"]


def load(results):
    runs = []
    for p in glob.glob(os.path.join(results, "*", "*", "sig*", "seed*", "metrics.json")):
        m = json.load(open(p))
        if "config" not in m:
            continue
        c = m["config"]
        if c.get("smoke"):
            continue
        m["_dir"] = os.path.dirname(p)
        parts = os.path.normpath(os.path.dirname(p)).split(os.sep)
        # key from the directory (results/<pde_key>/<model_key>/sig*/seed*), so runs moved by
        # scripts/fix_fno.py (fno -> fno_lr0.0005) are grouped where they now live
        m["_key"] = (parts[-4], parts[-3], float(c["sigma"]), int(c["seed"]))
        runs.append(m)
    return runs


def fmt(mu, sd=None, d=3):
    if mu is None or not np.isfinite(mu):
        return "--"
    if sd is None or not np.isfinite(sd):
        return f"{mu:.{d}f}"
    return f"{mu:.{d}f}$\\pm${sd:.{d}f}"


def write(out, name, header, rows, caption):
    with open(os.path.join(out, name + ".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows([[str(c).replace("$\\pm$", " +- ").replace("$", "") for c in r] for r in rows])
    with open(os.path.join(out, name + ".tex"), "w") as f:
        f.write("\\begin{table}[t]\n\\centering\\small\n\\caption{" + caption + "}\n")
        f.write("\\begin{tabular}{" + "l" * 2 + "c" * (len(header) - 2) + "}\n\\toprule\n")
        f.write(" & ".join(header) + " \\\\\n\\midrule\n")
        prev = None
        for r in rows:
            if prev is not None and r[0] and r[0] != prev:
                f.write("\\midrule\n")
            prev = r[0] or prev
            f.write(" & ".join(str(c) for c in r) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def seed_stats(runs, metric, h, field="mean"):
    v = [r[metric][h][field] for r in runs if h in r.get(metric, {})]
    v = np.array([x for x in v if x is not None and np.isfinite(x)])
    if v.size == 0:
        return None, None, 0
    return float(v.mean()), (float(v.std(ddof=1)) if v.size > 1 else None), int(v.size)


def group(runs):
    """Runs that diverged during training are left out of every mean (they have no meaningful
    error curve); they are listed in checks.txt and counted in diverged_runs.csv."""
    g = defaultdict(list)
    for r in runs:
        if r.get("status") == "diverged_in_training":
            continue
        p, m, s, _ = r["_key"]
        g[(p, m, s)].append(r)
    return g


def group_all(runs):
    g = defaultdict(list)
    for r in runs:
        p, m, s, _ = r["_key"]
        g[(p, m, s)].append(r)
    return g


def table_diverged(runs, out):
    c = defaultdict(lambda: [0, 0])
    for r in runs:
        p, m, s, _ = r["_key"]
        c[(p, m, s)][1] += 1
        if r.get("status") == "diverged_in_training":
            c[(p, m, s)][0] += 1
    with open(os.path.join(out, "diverged_runs.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pde", "model", "sigma", "diverged", "finished"])
        for k in sorted(c):
            if c[k][0]:
                w.writerow([*k, *c[k]])


def table_main(G, out, models):
    hdr = ["PDE", "Model", "seeds"] + [f"$n{{=}}{h}$" for h in H_MAIN]
    rows = []
    for p in PDE_ORDER:
        best = {}
        for h in H_MAIN:
            cand = [(seed_stats(G[(p, m, 0.0)], "rel", h)[0], m) for m in models
                    if (p, m, 0.0) in G and m != "persistence"]
            cand = [c for c in cand if c[0] is not None]
            if cand:
                best[h] = min(cand)[1]
        first = True
        for m in models:
            if (p, m, 0.0) not in G:
                continue
            rr = G[(p, m, 0.0)]
            cells = []
            for h in H_MAIN:
                mu, sd, _ = seed_stats(rr, "rel", h)
                c = fmt(mu, sd)
                cells.append(f"\\textbf{{{c}}}" if best.get(h) == m and c != "--" else c)
            rows.append([PDE_LABEL[p] if first else "", MODEL_LABEL.get(m, m), len(rr)] + cells)
            first = False
    write(out, "T4_main", hdr, rows, "Mean relative $\\ell_2$ error on 200 held-out ICs; mean over training seeds "
          "of the per-seed mean, $\\pm$ SD across seeds. $n$ = rollout step (training horizon $R{=}500$).")

    hdr = ["PDE", "Model"] + [f"$n{{=}}{h}$ median [IQR]" for h in ("1000", "2000")] + \
          [f"fail $n{{=}}{h}$" for h in ("1000", "2000")]
    rows = []
    for p in PDE_ORDER:
        first = True
        for m in models:
            if (p, m, 0.0) not in G:
                continue
            rr = G[(p, m, 0.0)]
            cells = []
            for h in ("1000", "2000"):
                med = seed_stats(rr, "rel", h, "median")[0]
                q25 = seed_stats(rr, "rel", h, "q25")[0]
                q75 = seed_stats(rr, "rel", h, "q75")[0]
                cells.append("--" if med is None else f"{med:.3f} [{q25:.3f}, {q75:.3f}]")
            for h in ("1000", "2000"):
                nf = sum(r["rel"][h]["n_fail"] for r in rr if h in r["rel"])
                nt = sum(r["rel"][h]["n"] for r in rr if h in r["rel"])
                cells.append(f"{nf}/{nt}" if nt else "--")
            rows.append([PDE_LABEL[p] if first else "", MODEL_LABEL.get(m, m)] + cells)
            first = False
    write(out, "T4b_distribution", hdr, rows, "Error distribution over ICs (seed-averaged median and "
          "inter-quartile range) and number of failed rollouts (relative error $>1$ or non-finite), summed over seeds.")


def paired_diff(dir_a_list, dir_b_list, h, n_boot=2000, rng=np.random.default_rng(0)):
    """Per-IC errors averaged over seeds for configuration a and b on the SAME test ICs; returns
    mean(b - a) and a bootstrap 95% CI over ICs."""
    def per_ic(dirs):
        arr = [np.load(os.path.join(d, "errors.npz"))["rel"][int(h) - 1] for d in dirs]
        return np.nanmean(np.stack(arr), axis=0)
    a, b = per_ic(dir_a_list), per_ic(dir_b_list)
    d = b - a
    d = d[np.isfinite(d)]
    if d.size == 0:
        return None
    boots = [rng.choice(d, d.size).mean() for _ in range(n_boot)]
    return float(d.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def table_noise(G, out):
    models = ["nca", "pdenet", "fno", "icprcnn", "pinn_mlp"]
    hdr = ["PDE", "Model"] + [f"$\\sigma{{=}}{s}$ $n{{=}}{h}$" for s in ("0", "5\\%", "10\\%") for h in ("100", "1000")]
    rows, paired = [], []
    for p in PDE_ORDER[:5]:
        first = True
        for m in models:
            if not any((p, m, s) in G for s in (0.0, 0.05, 0.1)):
                continue
            cells = []
            for s in (0.0, 0.05, 0.1):
                for h in ("100", "1000"):
                    mu, sd, _ = seed_stats(G.get((p, m, s), []), "rel", h)
                    cells.append(fmt(mu, sd))
            rows.append([PDE_LABEL[p] if first else "", MODEL_LABEL[m]] + cells)
            first = False
            for s in (0.05, 0.1):
                if (p, m, 0.0) in G and (p, m, s) in G:
                    r = paired_diff([x["_dir"] for x in G[(p, m, 0.0)]], [x["_dir"] for x in G[(p, m, s)]], "1000")
                    if r:
                        paired.append([PDE_LABEL[p], MODEL_LABEL[m], f"{int(s*100)}\\%", f"{r[0]:+.3f}",
                                       f"[{r[1]:+.3f}, {r[2]:+.3f}]"])
    write(out, "T5_noise", hdr, rows, "Mean relative $\\ell_2$ error under additive Gaussian noise on the training "
          "targets ($\\pm$ SD across training seeds). Evaluation is on clean solutions and the same 200 ICs.")
    write(out, "T5b_noise_paired", ["PDE", "Model", "$\\sigma$", "mean diff vs clean ($n{=}1000$)", "95\\% CI"],
          paired, "Paired change in error at $n{=}1000$ relative to clean training (same ICs, seed-averaged); "
          "negative = noise helped. Bootstrap over ICs.")


def table_gates(G, out):
    hdr = ["PDE", "measure", "$I$", "$\\partial_x$", "$\\partial_y$", "$\\Delta$"]
    rows = []
    names = ["I", "dx", "dy", "lap"]
    for p in PDE_ORDER:
        rr = [r for r in G.get((p, "nca", 0.0), []) if "gates" in r]
        if not rr:
            continue
        first = True
        for label, getter in [
            ("$|g|$, mean over channels (old Table 6)", lambda r: r["gates"]["gate_abs_mean_over_channels"]),
            ("$s_{\\rm raw}$ share, sum over channels", lambda r: r["gates"]["s_raw"]["sum_share"]),
            ("$s_{\\rm feat}$ share, channel 0", lambda r: r["gates"]["s_feat"]["ch0_share"]),
            ("$s_{\\rm feat}$ share, sum over channels", lambda r: r["gates"]["s_feat"]["sum_share"]),
        ]:
            vals = np.array([[getter(r)[n] for n in names] for r in rr])
            sd = vals.std(0, ddof=1) if len(rr) > 1 else [None] * 4
            rows.append([PDE_LABEL[p] if first else "", label] + [fmt(vals[:, j].mean(), sd[j]) for j in range(4)])
            first = False
        rem = [r["gates"]["eval_time_removal_rel_err"] for r in rr]
        hk = "1000" if "1000" in rem[0]["none"] else list(rem[0]["none"])[-1]
        base = np.mean([x["none"][hk] for x in rem])
        rows.append(["", f"error at $n{{=}}{hk}$ with stencil zeroed (base {base:.3f})"] +
                    [fmt(np.nanmean([x[n][hk] for x in rem])) for n in names])
    write(out, "T6_gates", hdr, rows, "Learned perception: raw gates (as in the submitted Table 6), "
          "scale-invariant importance $s_{\\rm raw}=|g_{c,j}|\\,\\|W_0[:,(c,j)]\\|_2$ and "
          "$s_{\\rm feat}=s_{\\rm raw}\\cdot\\mathrm{RMS}(K_j*z_c)$ as shares across stencils (mean $\\pm$ SD "
          "over seeds), and the error after zeroing one stencil at evaluation time (no retraining).")


def table_ablation(G, out):
    variants = ["nca", "nca_nogate", "nca_learnstencil", "nca_c1", "nca_featnorm", "nca_no_I", "nca_no_dx",
                "nca_no_dy", "nca_no_lap", "nca_c64", "rescnn"]
    hdr = ["PDE", "Variant", "params", "train (s)", "$n{=}100$", "$n{=}1000$", "$n{=}2000$"]
    rows = []
    for p in ["heat", "burgers"]:
        first = True
        for v in variants:
            rr = G.get((p, v, 0.0))
            if not rr:
                continue
            ts = np.mean([r["train_seconds"] for r in rr])
            rows.append([PDE_LABEL[p] if first else "", MODEL_LABEL.get(v, v), f"{rr[0]['n_params']:,}", f"{ts:.0f}"] +
                        [fmt(*seed_stats(rr, "rel", h)[:2]) for h in ("100", "1000", "2000")])
            first = False
    write(out, "T7_ablation", hdr, rows, "NCA component ablation and retrained operator removal "
          "(same protocol and test ICs; mean $\\pm$ SD over seeds).")


def table_reference(G, out, models):
    hdr = ["PDE", "Model", "reference", "vs FD", "vs reference", "FD vs reference"]
    rows = []
    for p in PDE_ORDER:
        first = True
        for m in models:
            rr = [r for r in G.get((p, m, 0.0), []) if "reference" in r]
            if not rr:
                continue
            hk = "1000" if "1000" in rr[0]["reference"]["errors"] else sorted(rr[0]["reference"]["errors"], key=int)[-1]
            g = lambda k: np.mean([r["reference"]["errors"][hk][k]["mean"] for r in rr])
            rows.append([PDE_LABEL[p] if first else "", MODEL_LABEL.get(m, m),
                         rr[0]["reference"]["kind"].replace("_", " "), f"{g('model_vs_fd'):.3f}",
                         f"{g('model_vs_ref'):.3f}", f"{g('fd_vs_ref'):.3f}"])
            first = False
    write(out, "T8_reference", hdr, rows, "Relative $\\ell_2$ error at $n{=}1000$ against the finite-difference "
          "training data and against the exact (Fourier) or converged fine-grid ($4\\times$ in space, "
          "$16\\times$ in time) solution of the continuous PDE.")


def table_cost(G, out, timing_files):
    tim = {}
    for f in timing_files:
        t = json.load(open(f))
        tim[t["pde"]] = t
    rows, b_small, b_big = [], None, None
    for p in PDE_ORDER:
        if p not in tim:
            continue
        T = tim[p]["results"]
        bs = sorted(T["fd"], key=int)                 # batch sizes actually timed (e.g. "1", "200")
        b_small, b_big = bs[0], bs[-1]
        nb = int(b_big)
        fd_big = T["fd"][b_big]["median_s"]
        first = True
        for m in ["nca", "pdenet", "fno", "rescnn", "picnn", "icprcnn", "pinn_mlp"]:
            if m not in T or b_big not in T[m]:
                continue
            rr = G.get((p, m, 0.0), [])
            tr = np.mean([r["train_seconds"] for r in rr]) / 3600 if rr else float("nan")
            t1, tb = T[m][b_small]["median_s"], T[m][b_big]["median_s"]
            gain = (fd_big - tb) / nb  # seconds saved per trajectory in large batches
            be = f"{tr*3600/gain:,.0f}" if gain > 0 and np.isfinite(tr) else "none (FD faster)"
            rows.append([PDE_LABEL[p] if first else "", MODEL_LABEL[m], f"{T[m][b_small]['n_params']:,}",
                         f"{tr:.2f}", f"{t1*1e3:.1f}", f"{tb*1e3:.1f}", f"{fd_big*1e3:.1f}", be])
            first = False
    b_small, b_big = b_small or "1", b_big or "200"
    hdr = ["PDE", "Model", "params", "train (GPU-h)", f"infer B={b_small} (ms)", f"infer B={b_big} (ms)",
           f"FD B={b_big} (ms)", "break-even trajectories"]
    write(out, "T9_cost", hdr, rows, "Cost of one 1000-step trajectory on one H100 (median of 5, no other jobs "
          "on the GPU) and training cost. Break-even = training time / time saved per trajectory vs the FD solver.")


def table_latent(G, out):
    hdr = ["PDE", "latent init", "$n{=}100$", "$n{=}1000$"]
    rows = []
    for p in PDE_ORDER:
        rr = [r for r in G.get((p, "nca", 0.0), []) if "rel_latent_zero" in r]
        if not rr:
            continue
        rows.append([PDE_LABEL[p], "$0.01\\,\\mathcal{N}(0,1)$ (fixed seed)"] +
                    [fmt(*seed_stats(rr, "rel", h)[:2]) for h in ("100", "1000")])
        rows.append(["", "zeros"] + [fmt(*seed_stats(rr, "rel_latent_zero", h)[:2]) for h in ("100", "1000")])
    write(out, "latent_zero", hdr, rows, "Sensitivity of NCA to the initialisation of the latent channels at evaluation.")


def table_time(runs, out):
    """Physical time reached at each step index (R1.6, R4 minor)."""
    seen = {}
    for r in runs:
        c = r["config"]
        if c.get("N", 64) == 64 and c["pde"] not in seen:
            seen[c["pde"]] = c["pde_desc"]["dt"]
    hdr = ["PDE", "", "$\\Delta t$"] + [f"$t$ at $n{{=}}{h}$" for h in ("100", "500", "1000", "2000")]
    rows = [[PDE_LABEL[p], "", f"{seen[p]:.3e}"] + [f"{seen[p]*int(h):.4g}" for h in ("100", "500", "1000", "2000")]
            for p in PDE_ORDER if p in seen]
    write(out, "T2_time", hdr, rows, "Time step and physical time $t=n\\Delta t$ reached at rollout step $n$ "
          "($N{=}64$; the models are trained on $n\\le 500$).")


def table_abs(G, out, models):
    """Absolute (RMS) error and error normalised by ||u0|| - meaningful when the solution decays (heat)."""
    hdr = ["PDE", "Model", "rel. $n{=}1000$", "RMS $n{=}1000$", "$/\\|u_0\\|$ $n{=}1000$", "RMS $n{=}2000$"]
    rows = []
    for p in PDE_ORDER:
        first = True
        for m in models:
            rr = G.get((p, m, 0.0))
            if not rr:
                continue
            rows.append([PDE_LABEL[p] if first else "", MODEL_LABEL.get(m, m),
                         fmt(*seed_stats(rr, "rel", "1000")[:2]), fmt(*seed_stats(rr, "rms", "1000")[:2], d=4),
                         fmt(*seed_stats(rr, "rel_u0", "1000")[:2]), fmt(*seed_stats(rr, "rms", "2000")[:2], d=4)])
            first = False
    write(out, "T4c_abs_errors", hdr, rows, "Relative, absolute (RMS) and initial-norm-normalised errors "
          "(mean $\\pm$ SD over seeds).")


def table_resolution(G, out):
    """Models retrained at each grid size (R1.9)."""
    hdr = ["PDE", "Model", "$N$", "params", "train (s)", "$n{=}100$", "$n{=}1000$", "$n{=}2000$"]
    rows = []
    for p in ["heat", "burgers"]:
        first = True
        for m in ["nca", "pdenet", "fno", "icprcnn"]:
            for N, key in [(32, f"{p}_N32"), (64, p), (128, f"{p}_N128")]:
                rr = G.get((key, m, 0.0))
                if not rr:
                    continue
                ts = np.mean([r["train_seconds"] for r in rr])
                rows.append([PDE_LABEL[p] if first else "", MODEL_LABEL.get(m, m), N, f"{rr[0]['n_params']:,}", f"{ts:.0f}"] +
                            [fmt(*seed_stats(rr, "rel", h)[:2]) for h in ("100", "1000", "2000")])
                first = False
    write(out, "T7b_resolution", hdr, rows, "Each model retrained and evaluated at grid size $N$ "
          "(same $R{=}500$ rollout steps, so the physical horizon changes with $\\Delta t$). No cross-resolution transfer.")


def table_tuning(G, out):
    hdr = ["PDE", "Model", "learning rate", "$n{=}100$", "$n{=}1000$"]
    rows = []
    for p in ["heat", "burgers"]:
        first = True
        for (pk, mk, s), rr in sorted(G.items()):
            if pk != p or s != 0.0:
                continue
            base = mk.split("_lr")[0]
            if base not in ("fno", "pdenet", "nca", "icprcnn"):
                continue
            seed0 = [r for r in rr if r["_key"][3] == 0]
            if not seed0:
                continue
            r = seed0[0]
            if r.get("status") == "diverged_in_training":
                n_div = sum(x.get("status") == "diverged_in_training" for x in rr)
                rows.append([PDE_LABEL[p] if first else "", MODEL_LABEL.get(base, base), f"{r['config']['lr']:g}",
                             f"diverged in training ({n_div}/{len(rr)} seeds)", "--"])
            else:
                rows.append([PDE_LABEL[p] if first else "", MODEL_LABEL.get(base, base), f"{r['config']['lr']:g}"] +
                            [fmt(r["rel"][h]["mean"]) for h in ("100", "1000")])
            first = False
    write(out, "T3b_lr_sweep", hdr, rows, "Learning-rate sensitivity of the baselines (training seed 0). "
          "The value used in the main table is the one marked in Table 3.")


def checks(runs, results, out):
    lines = []
    # 1. identical error summaries across DIFFERENT configurations (the Table 5 failure mode)
    sig = defaultdict(list)
    for r in runs:
        if r["_key"][1] == "persistence":
            continue
        s = tuple(round(r["rel"][h]["mean"], 6) for h in sorted(r["rel"], key=int))
        sig[s].append(r["_key"])
    for s, keys in sig.items():
        if len(keys) > 1:
            lines.append(f"IDENTICAL error summaries for different runs: {keys}")
    # 2. noise fingerprint must match sigma
    for r in runs:
        nc, s = r.get("noise_check_rel_std"), r["_key"][2]
        if nc is not None and abs(nc - s) > 0.2 * s + 1e-3:
            lines.append(f"noise fingerprint {nc:.4f} != sigma {s} for {r['_key']}")
    # 3. status, CFL
    for r in runs:
        if r.get("status") != "done" and r["_key"][1] != "persistence":
            lines.append(f"status {r.get('status')} for {r['_key']}")
        if r.get("cfl_violations_train_steps", 0) or r.get("cfl_violations_eval_steps", 0):
            lines.append(f"CFL violations {r.get('cfl_violations_train_steps')}/{r.get('cfl_violations_eval_steps')} for {r['_key']}")
    # 4. unfinished runs
    for p in glob.glob(os.path.join(results, "*", "*", "sig*", "seed*", "partial.json")):
        if not os.path.exists(os.path.join(os.path.dirname(p), "metrics.json")):
            lines.append(f"unfinished (checkpointed) run: {os.path.dirname(p)}")
    for p in glob.glob(os.path.join(results, "_claims", "*.failed")):
        lines.append(f"failed job id {os.path.basename(p)} (see results/_logs)")
    txt = "\n".join(lines) if lines else "no anomalies found"
    open(os.path.join(out, "checks.txt"), "w").write(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="tables")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = load(a.results)
    print(f"{len(runs)} completed runs")
    G = group(runs)
    table_diverged(runs, a.out)
    models = [m for m in MODEL_ORDER if any(k[1] == m for k in G)]
    table_main(G, a.out, models)
    table_noise(G, a.out)
    table_gates(G, a.out)
    table_ablation(G, a.out)
    table_reference(G, a.out, models)
    table_cost(G, a.out, glob.glob(os.path.join(a.results, "timing_*.json")))
    table_latent(G, a.out)
    table_time(runs, a.out)
    table_abs(G, a.out, models)
    table_resolution(G, a.out)
    table_tuning(group_all(runs), a.out)
    checks(runs, a.results, a.out)
    print(f"tables written to {a.out}/")


if __name__ == "__main__":
    main()
