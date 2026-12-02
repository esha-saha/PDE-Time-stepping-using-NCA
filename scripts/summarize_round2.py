#!/usr/bin/env python
"""One table with every number the round-2 runs produce, read straight from errors.npz
(mean over the test ICs per seed, then mean +- SD over seeds), next to the full NCA for comparison.

  python scripts/summarize_round2.py        # -> tables/round2_summary.txt
"""
import glob
import os

import numpy as np

H = (100, 1000, 2000)
ROWS = [("heat", "nca"), ("heat", "nca_nogate"),
        ("burgers", "nca"), ("burgers", "nca_nogate"),
        ("allen_cahn", "nca"), ("allen_cahn", "nca_nogate"),
        ("fisher", "nca"), ("fisher", "rescnn"),
        ("burgers2d", "nca"), ("burgers2d", "rescnn")]


def stats(pde, model):
    per_seed = []
    for d in sorted(glob.glob(f"results/{pde}/{model}/sig0/seed*")):
        f = os.path.join(d, "errors.npz")
        if os.path.exists(f) and os.path.exists(os.path.join(d, "metrics.json")):
            rel = np.load(f)["rel"].astype(np.float64)          # [n_max, n_ics]
            per_seed.append([np.nanmean(rel[T - 1]) if T <= len(rel) else np.nan for T in H])
    return np.array(per_seed)


out = [f"{'PDE':11s} {'model':11s} {'seeds':>5s} " + " ".join(f"{'n=' + str(T):>17s}" for T in H)]
for pde, model in ROWS:
    s = stats(pde, model)
    if len(s) == 0:
        out.append(f"{pde:11s} {model:11s} {0:5d}   (no finished runs)")
        continue
    cells = [f"{np.nanmean(s[:, k]):.3f} +- {np.nanstd(s[:, k]):.3f}" if len(s) > 1 else f"{s[0, k]:.3f}"
             for k in range(len(H))]
    out.append(f"{pde:11s} {model:11s} {len(s):5d} " + " ".join(f"{c:>17s}" for c in cells))
txt = "\n".join(out)
print(txt)
os.makedirs("tables", exist_ok=True)
open("tables/round2_summary.txt", "w").write(txt + "\n")
