#!/usr/bin/env python
"""Day-1 checks (a few minutes, CPU or GPU). Run BEFORE launching the big job arrays.

  python scripts/sanity_checks.py | tee results/sanity.txt

Answers, with numbers you can quote in the response letter:
  * Fisher-KPP with the paper's IC4 data: range of u0, does the FD solution leave [0,1] / blow up?  (R4.9)
  * Burgers: max|u0| vs the 6.4 threshold, CFL violations, effect of the upwind fix               (R4.5)
  * Heat: decay of the solution norm by n=1000 (why relative error grows)                        (R4 minor)
  * Noise: the 5% and 10% targets really differ (Table 5 failure mode)                           (R3.3, R4.6)
  * Determinism of the test set; parameter counts of every model                                 (R1.10, R4.3)
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from nca_pde.evaluate import HORIZONS  # noqa: E402
from nca_pde.models import NCA_VARIANTS, build_model, count_params  # noqa: E402
from nca_pde.pdes import make_ic, make_pde, test_ics  # noqa: E402
from nca_pde.train import noisy_target  # noqa: E402


def hdr(s):
    print("\n" + "=" * 78 + "\n" + s + "\n" + "=" * 78)


@torch.no_grad()
def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_ic = 200
    g = lambda s: torch.Generator().manual_seed(s)

    hdr("Physical time reached (t = n * dt)")
    for name in ["heat", "burgers", "fisher", "allen_cahn", "advection", "burgers2d", "advection2d"]:
        p = make_pde(name)
        print(f"{name:12s} dt={p.dt:.4e}  " + "  ".join(f"n={n}: t={n*p.dt:.4g}" for n in HORIZONS))

    hdr("Fisher-KPP with the ORIGINAL paper IC (IC4, std-normalised) vs the revised [0,1] IC")
    for ic in ["ic4", "ic4_unit"]:
        u0 = make_ic(ic, n_ic, 64, g(1)).to(dev)
        p = make_pde("fisher")
        u = u0.clone()
        first_bad, ranges = None, {}
        for n in range(1, 2001):
            u = p.step(u)
            if first_bad is None and not torch.isfinite(u).all():
                first_bad = n
            if n in (500, 1000, 2000):
                fin = u[torch.isfinite(u)]
                ranges[n] = (float(fin.min()), float(fin.max()), int((~torch.isfinite(u)).flatten(1).any(1).sum()))
        print(f"IC={ic:9s} u0 in [{u0.min():.2f}, {u0.max():.2f}]  "
              f"(fraction of ICs with min<0: {(u0.flatten(1).min(1).values < 0).float().mean():.2f})")
        for n, (lo, hi, nbad) in ranges.items():
            print(f"    n={n:4d} (t={n*p.dt:.3f}): u in [{lo:.3g}, {hi:.3g}], ICs with non-finite values: {nbad}/{n_ic}")
        print(f"    first non-finite step: {first_bad}")

    hdr("Burgers: time-step limit and upwinding (R4.5)")
    u0 = make_ic("ic4", n_ic, 64, g(2)).to(dev)
    p = make_pde("burgers")
    thr = 0.4 * p.dx / (0.2 * p.dx ** 2 / p.params["nu"])
    m = u0.flatten(1).abs().max(1).values
    print(f"diffusive dt = {0.2*p.dx**2/p.params['nu']:.4e}; advective limit is smaller only if |u|max > {thr:.2f}")
    print(f"max |u0| over {n_ic} ICs: max {m.max():.2f}, median {m.median():.2f}  -> dt constant: {bool(m.max() < thr)}")
    out = {}
    for up in ["backward", "signed"]:
        p = make_pde("burgers", burgers_upwind=up)
        u = u0.clone()
        for n in range(1, 1001):
            u = p.step(u)
        out[up] = u
        print(f"upwind={up:8s}: CFL-violating steps over 1000 = {p.cfl_violations}, "
              f"finite = {bool(torch.isfinite(u).all())}")
    d = (out["signed"] - out["backward"]).flatten(1).norm(dim=1) / out["signed"].flatten(1).norm(dim=1)
    print(f"relative difference signed vs backward scheme at n=1000: mean {d.mean():.3e}, max {d.max():.3e}")

    hdr("Heat: decay of the solution (relative-error denominator)")
    p = make_pde("heat")
    u0 = make_ic("ic4", n_ic, 64, g(3)).to(dev)
    u = u0.clone()
    for n in range(1, 2001):
        u = p.step(u)
        if n in (100, 500, 1000, 2000):
            r = u.flatten(1).norm(dim=1) / u0.flatten(1).norm(dim=1)
            print(f"n={n:4d} t={n*p.dt:.4f}: ||u_n||/||u_0|| mean {r.mean():.3f}; slowest-mode factor exp(-pi^2 t) = "
                  f"{math.exp(-math.pi**2*n*p.dt):.3f}")

    hdr("Noise reaches the targets (guards against the Table 5 duplicate-row bug)")
    u = make_ic("ic4", 4, 64, g(4))
    t5 = noisy_target(u, 0.05, g(9))
    t10 = noisy_target(u, 0.10, g(9))
    rel = lambda t: float(((t - u).std(dim=(2, 3)) / u.std(dim=(2, 3))).mean())
    print(f"sigma=0.05 -> measured {rel(t5):.4f};  sigma=0.10 -> measured {rel(t10):.4f};  "
          f"targets identical: {bool(torch.equal(t5, t10))}")

    hdr("Determinism of the held-out test set")
    a = test_ics("heat", n_ics=8)
    b = test_ics("heat", n_ics=8)
    c = make_ic("ic4", 8, 64, g(1000))  # first training batch stream of seed 0
    print(f"test set reproducible: {bool(torch.equal(a, b))};  overlaps training stream: {bool(torch.equal(a, c))}")

    hdr("Parameter counts")
    for name in ["nca", *[k for k in NCA_VARIANTS if k != "nca"], "pdenet", "pdenet_moment", "fno", "rescnn",
                 "picnn", "icprcnn", "pinn_mlp"]:
        print(f"{name:18s} {count_params(build_model(name)):>10,d}")


if __name__ == "__main__":
    main()
