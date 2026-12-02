#!/usr/bin/env python
"""Build the fixed test set and the reference solutions ONCE per PDE (run before any training).

For each PDE writes data/refs_<pde>_<ic>_n<n_test>.pt containing
  fd[n]   finite-difference solution at each horizon (what all models are trained to reproduce)
  ref[n]  exact Fourier solution (heat, advection, advection2d) or a converged fine-grid
          solution (N*factor grid, same scheme, its own stable dt) for the nonlinear PDEs
and a small JSON summary of the FD-vs-reference discretisation error (R3.5, R4.2), plus a
grid-convergence check (factor 2 vs factor 4) for the fine-grid references.

  python scripts/prepare_data.py --pde all
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from nca_pde.evaluate import HORIZONS  # noqa: E402
from nca_pde.pdes import DEFAULT_IC, exact_solution, fine_grid_reference, make_pde, test_ics  # noqa: E402

ALL = ["heat", "burgers", "fisher", "allen_cahn", "advection", "burgers2d", "advection2d"]


def rel(a, b):
    return (a - b).flatten(1).norm(dim=1) / (b.flatten(1).norm(dim=1) + 1e-12)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pde", default="all")
    p.add_argument("--N", type=int, default=64)
    p.add_argument("--n_test", type=int, default=200)
    p.add_argument("--n_max", type=int, default=2000)
    p.add_argument("--factor", type=int, default=4)
    p.add_argument("--ac_scale", type=float, default=5.0)
    p.add_argument("--burgers_upwind", default="signed")
    p.add_argument("--data", default="data")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    dev = torch.device(a.device)
    os.makedirs(a.data, exist_ok=True)
    names = ALL if a.pde == "all" else a.pde.split(",")
    horizons = [h for h in HORIZONS if h <= a.n_max]
    for name in names:
        t0 = time.time()
        pde = make_pde(name, N=a.N, ac_scale=a.ac_scale, burgers_upwind=a.burgers_upwind)
        ic = DEFAULT_IC[name]
        u0 = test_ics(name, n_ics=a.n_test, N=a.N, ic_kind=ic, cache_dir=a.data).to(dev)
        # FD at horizons
        fd, u, umax_hist = {}, u0.clone(), []
        for n in range(1, a.n_max + 1):
            u = pde.step(u)
            if n in horizons:
                fd[n] = u.cpu()
                umax_hist.append(float(u.abs().amax()))
        info = {"pde": pde.describe(), "ic": ic, "u0_min": float(u0.min()), "u0_max": float(u0.max()),
                "fd_cfl_violation_steps": pde.cfl_violations,
                "fd_range_at_horizons": {str(n): [float(fd[n].min()), float(fd[n].max())] for n in horizons},
                "phys_time": {str(n): n * pde.dt for n in horizons}}
        if exact_solution(pde, u0[:1], 0.0) is not None:
            kind = "exact_fourier"
            ref = {n: exact_solution(pde, u0, n * pde.dt).cpu() for n in horizons}
        else:
            kind = f"fine_grid_x{a.factor}"
            ref, fine_desc = fine_grid_reference(pde, u0, horizons, factor=a.factor)
            ref = {n: v.cpu() for n, v in ref.items()}
            info["fine_grid"] = fine_desc
            # convergence check of the reference itself on 20 ICs: x2 vs x4
            ref2, _ = fine_grid_reference(pde, u0[:20], horizons, factor=max(2, a.factor // 2))
            info["ref_convergence_x2_vs_x4_rel"] = {str(n): float(rel(ref2[n].cpu(), ref[n][:20]).mean()) for n in horizons}
        info["fd_vs_ref_rel_mean"] = {str(n): float(rel(fd[n], ref[n]).mean()) for n in horizons}
        info["seconds"] = time.time() - t0
        path = os.path.join(a.data, f"refs_{name}_{ic}_N{a.N}_n{a.n_test}.pt")
        torch.save({"kind": kind, "fd": fd, "ref": ref, "info": info}, path)
        json.dump(info, open(path.replace(".pt", ".json"), "w"), indent=1)
        print(f"[{name}] {kind}  FD-vs-ref: " + "  ".join(f"n={k}: {v:.3e}" for k, v in info["fd_vs_ref_rel_mean"].items())
              + f"  ({info['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
