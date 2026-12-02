#!/usr/bin/env python
"""Does the l1 penalty on the gates actually make them sparse? (Reviewer 3)
Reads the trained NCA checkpoints of the main benchmark and reports, per PDE (mean +- SD over seeds):
  - share of the 4C gates with |g| < 1% of the largest |g| in that model           ("near-zero gates")
  - share of the 4C (channel, stencil) pairs whose scale-invariant importance
    s_raw = |g| * ||W0[:, (c,j)]||_2 is below 1% of the largest                       ("inactive pairs")
  - effective number of active pairs, exp(entropy of the s_raw shares), out of 4C
The second and third are invariant to the gate <-> first-layer rescaling (Section 4.3), so they say
whether pairs are switched off, not merely whether gates were made small.

Run from the repository root, no GPU needed:
  python scripts/gate_sparsity.py                      # -> tables/gate_sparsity.txt
  python scripts/gate_sparsity.py --model nca_nogate   # same numbers for the no-gate runs (|g| = 1)
"""
import argparse
import glob
import os

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--model", default="nca")
ap.add_argument("--S", type=int, default=4, help="stencils per channel (I, dx, dy, lap)")
ap.add_argument("--rel_thr", type=float, default=0.01)
ap.add_argument("--out", default="tables/gate_sparsity.txt")
a = ap.parse_args()

PDES = ["heat", "burgers", "fisher", "allen_cahn", "advection", "burgers2d", "advection2d"]
rows = [f"{'PDE':12s} {'seeds':>5s} {'4C':>4s} | {'near-zero gates':>16s} | {'inactive pairs':>15s} | "
        f"{'effective active pairs':>22s}"]
for pde in PDES:
    stats = []
    for ck in sorted(glob.glob(os.path.join(a.results, pde, a.model, "sig0", "seed*", "ckpt.pt"))):
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        sd = sd.get("model", sd)
        g = sd["gate"].float().abs()
        if "gate_mask" in sd:
            g = g * sd["gate_mask"].float()
        w0 = sd["fc0.weight"].float().reshape(sd["fc0.weight"].shape[0], -1)   # [hidden, C*S]
        s = g * w0.norm(dim=0)
        share = s / s.sum()
        near0 = float((g < a.rel_thr * g.max()).float().mean())
        inact = float((s < a.rel_thr * s.max()).float().mean())
        p = share[share > 0]
        eff = float(torch.exp(-(p * p.log()).sum()))
        stats.append((near0, inact, eff, g.numel()))
    if not stats:
        continue
    st = np.array(stats)
    f = lambda k: f"{st[:, k].mean():.2f} +- {st[:, k].std():.2f}"
    rows.append(f"{pde:12s} {len(st):5d} {int(st[0, 3]):4d} | {f(0):>16s} | {f(1):>15s} | "
                f"{st[:, 2].mean():8.1f} +- {st[:, 2].std():.1f} of {int(st[0, 3])}")
txt = "\n".join(rows)
print(txt)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
open(a.out if a.model == "nca" else a.out.replace(".txt", f"_{a.model}.txt"), "w").write(txt + "\n")
