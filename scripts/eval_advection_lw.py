#!/usr/bin/env python
"""Evaluate the Lax-Wendroff advection NCA(s) on the SHARED test set (the same 200 held-out
initial conditions as every model in Table 4), instead of the 50 ICs used inside
advection_laxwendroff.py. Answers Reviewer 4 (test-set identity/size) and, with seeds 1 and 2,
gives a mean +- SD over training seeds like the rest of Table 4.

Run from the repository root (it imports nca_pde.pdes.test_ics):

  python scripts/eval_advection_lw.py                 # all noise-free LW checkpoints found
  python scripts/eval_advection_lw.py --sigma 0.05    # noisy runs (optional, for Table 6)

Checkpoints read (written by advection_laxwendroff.py):
  results_adv_lw/nca_lw_cfl0.05_sigma0.pt          original run (--seed 42)
  results_adv_lw/nca_lw_cfl0.05_sigma0_seed1.pt    extra seeds (round 2)
  results_adv_lw/nca_lw_cfl0.05_sigma0_seed2.pt

Writes, per checkpoint, results/advection_lw/nca/sig<sigma>/seed<k>/errors.npz (rms, rel;
shape [n_max, 200]) + metrics.json, in the layout growth_fit.py reads (Figure C.5), and a
summary table results/advection_lw/summary_sig<sigma>.txt.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nca_pde.pdes import test_ics  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt_dir", default="results_adv_lw")
ap.add_argument("--sigma", default="0", help="noise level as in the file name: 0, 0.05 or 0.1")
ap.add_argument("--cfl", type=float, default=0.05)
ap.add_argument("--N", type=int, default=64)
ap.add_argument("--L", type=float, default=2.0)
ap.add_argument("--chan", type=int, default=16)
ap.add_argument("--hidden", type=int, default=64)
ap.add_argument("--n_test", type=int, default=200)
ap.add_argument("--n_max", type=int, default=2000)
ap.add_argument("--data", default="data", help="cache folder of the shared test ICs (as run_one.py)")
ap.add_argument("--out", default="results/advection_lw")
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
N, C = a.N, a.chan
dx = a.L / N
nu = a.cfl                     # c = 1, dt = cfl * dx
HORIZONS = (100, 200, 600, 800, 1000, 2000)


def lw_step(u):
    up, um = torch.roll(u, -1, 3), torch.roll(u, 1, 3)
    return u - 0.5 * nu * (up - um) + 0.5 * nu ** 2 * (up - 2 * u + um)


class NCA(nn.Module):           # identical to advection_laxwendroff.py
    def __init__(self, ch, hidden):
        super().__init__()
        self.ch = ch
        sx = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=torch.float32) / 8.0
        k = torch.stack([torch.tensor([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=torch.float32),
                         sx, sx.t(),
                         torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32)])
        self.register_buffer("kernel", k.unsqueeze(1).repeat(ch, 1, 1, 1))
        self.gate = nn.Parameter(torch.ones(ch * 4))
        self.fc0 = nn.Conv2d(ch * 4, hidden, 1)
        self.fc1 = nn.Conv2d(hidden, ch, 1, bias=False)

    def forward(self, x):
        y = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="circular"), self.kernel, groups=self.ch)
        y = y * self.gate.view(1, -1, 1, 1)
        return x + self.fc1(F.relu(self.fc0(y)))


tag = f"nca_lw_cfl{a.cfl:g}_sigma{a.sigma}"
ckpts = sorted(glob.glob(os.path.join(a.ckpt_dir, f"{tag}.pt")) +
               glob.glob(os.path.join(a.ckpt_dir, f"{tag}_seed*.pt")))
if not ckpts:
    sys.exit(f"no checkpoints {a.ckpt_dir}/{tag}*.pt found (ls {a.ckpt_dir} to check the names)")

u0_all = test_ics("advection", n_ics=a.n_test, N=N, cache_dir=a.data).float()
print(f"shared test set: {tuple(u0_all.shape)}  device={dev}")

per_seed = {}
for ck in ckpts:
    m = re.search(r"_seed(\d+)\.pt$", ck)
    seed = m.group(1) if m else "42"                     # the original run used --seed 42
    model = NCA(C, a.hidden).to(dev)
    model.load_state_dict(torch.load(ck, map_location=dev))
    model.eval()
    torch.manual_seed(7)                                 # latent init, same for every checkpoint
    u = u0_all.to(dev)
    x = torch.zeros(u.shape[0], C, N, N, device=dev)
    x[:, :1] = u
    x[:, 1:] = 0.01 * torch.randn_like(x[:, 1:])
    rms = np.zeros((a.n_max, u.shape[0]), np.float32)
    rel = np.zeros_like(rms)
    with torch.no_grad():
        for n in range(a.n_max):
            u = lw_step(u)
            x = model(x)
            d = (x[:, :1] - u).flatten(1).norm(dim=1)
            rms[n] = (d / N).cpu().numpy()
            rel[n] = (d / u.flatten(1).norm(dim=1)).cpu().numpy()
    od = os.path.join(a.out, "nca", f"sig{a.sigma}", f"seed{seed}")
    os.makedirs(od, exist_ok=True)
    np.savez(os.path.join(od, "errors.npz"), rms=rms, rel=rel)
    res = {str(T): [float(rel[T - 1].mean()), float(rel[T - 1].std())] for T in HORIZONS if T <= a.n_max}
    json.dump({"status": "ok", "checkpoint": ck, "scheme": "laxwendroff", "cfl": a.cfl,
               "n_test": int(u.shape[0]), "test_set": "shared (nca_pde.pdes.test_ics)",
               "rel_mean_sd_over_ics": res}, open(os.path.join(od, "metrics.json"), "w"), indent=1)
    per_seed[seed] = {T: rel[T - 1].mean() for T in HORIZONS if T <= a.n_max}
    print(f"{ck}: " + "  ".join(f"T={T}: {v:.3f}" for T, v in per_seed[seed].items()))

lines = [f"Lax-Wendroff NCA (CFL {a.cfl:g}, sigma {a.sigma}) on the shared {a.n_test} test ICs, "
         f"{len(per_seed)} training run(s): seeds {', '.join(per_seed)}"]
for T in HORIZONS:
    v = np.array([s[T] for s in per_seed.values() if T in s])
    if len(v):
        lines.append(f"T={T:5d}: {v.mean():.3f} +- {v.std(ddof=0):.3f}" +
                     ("  (SD over training seeds)" if len(v) > 1 else "  (single run)"))
txt = "\n".join(lines)
print(txt)
os.makedirs(a.out, exist_ok=True)
open(os.path.join(a.out, f"summary_sig{a.sigma}.txt"), "w").write(txt + "\n")
