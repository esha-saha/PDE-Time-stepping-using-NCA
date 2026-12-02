#!/usr/bin/env python
"""Write the list of runs (one command-line per line) for the node workers.

  python scripts/make_jobs.py --seeds 3 --plans core,noise,ablation,twod,moment > jobs/all.txt
  python scripts/make_jobs.py --seeds 3 --plans core --count        # just count runs and GPU-hours

Plans (each maps to reviewer comments):
  core      5 PDEs x {nca, pdenet, fno, icprcnn, pinn_mlp, rescnn, picnn, persistence}, sigma=0 (C3, C6)
  noise     5 PDEs x {nca, pdenet, fno, icprcnn, pinn_mlp} x sigma in {0.05, 0.10}    (C5; Table 5)
  ablation  heat, burgers x NCA component / operator-removal variants                   (C7, C8)
  twod      burgers2d, advection2d x {nca, pdenet, fno, rescnn, persistence}           (C9)
  moment    5 PDEs x pdenet_moment                                                       (R4.3)
  resolution heat, burgers at N=32 and N=128 (retrained per grid) x {nca, pdenet, fno, icprcnn}
                                                                   (R1.9; N=64 comes from core)
  tuning    learning-rate sweep, heat + burgers, seed 0: fno {1e-4, 1e-3}, pdenet {1e-3},
            nca {1e-3}, icprcnn {1e-4} (defaults are already in core)  (R4.3, Table 3)
Jobs are emitted most-expensive first so the long FNO runs start early.
"""
import argparse

PDES = ["heat", "burgers", "fisher", "allen_cahn", "advection"]
# rough single-run hours on one H100 when 4 runs share the GPU (from Table 7 timings, scaled)
COST_H = {"fno": 2.5, "pinn_mlp": 0.8, "picnn": 1.2, "icprcnn": 0.6, "pdenet": 0.5, "pdenet_moment": 0.5, "rescnn": 0.4,
          "persistence": 0.02, "nca_c64": 1.0}


def cost(model, extra=""):
    c = COST_H.get(model, 0.35)  # NCA variants
    if "--N 128" in extra:
        c *= 4
    elif "--N 32" in extra:
        c *= 0.4
    return c


def plan_jobs(plan, seeds):
    """Returns tuples (pde, model, sigma, seed, extra_args)."""
    S = range(seeds)
    J = []
    if plan == "core":
        for p in PDES:
            for m in ["nca", "pdenet", "fno", "icprcnn", "pinn_mlp", "rescnn", "picnn"]:
                J += [(p, m, 0.0, s) for s in S]
            J.append((p, "persistence", 0.0, 0))
    elif plan == "noise":
        for p in PDES:
            for m in ["nca", "pdenet", "fno", "icprcnn", "pinn_mlp"]:
                for sig in (0.05, 0.10):
                    J += [(p, m, sig, s) for s in S]
    elif plan == "ablation":
        for p in ["heat", "burgers"]:
            for m in ["nca_nogate", "nca_learnstencil", "nca_c1", "nca_featnorm", "nca_no_I", "nca_no_dx",
                      "nca_no_dy", "nca_no_lap", "nca_c64"]:
                J += [(p, m, 0.0, s) for s in S]
    elif plan == "twod":
        for p in ["burgers2d", "advection2d"]:
            for m in ["nca", "pdenet", "fno", "rescnn"]:
                J += [(p, m, 0.0, s) for s in S]
            J.append((p, "persistence", 0.0, 0))
    elif plan == "moment":
        for p in PDES:
            J += [(p, "pdenet_moment", 0.0, s) for s in S]
    elif plan == "resolution":
        for p in ["heat", "burgers"]:
            for N in (32, 128):
                for m in ["nca", "pdenet", "fno", "icprcnn"]:
                    J += [(p, m, 0.0, s, f"--N {N}") for s in S]
    elif plan == "tuning":
        for p in ["heat", "burgers"]:
            for m, lrs in [("fno", (1e-4, 1e-3)), ("pdenet", (1e-3,)), ("nca", (1e-3,)), ("icprcnn", (1e-4,))]:
                J += [(p, m, 0.0, 0, f"--lr {lr:g}") for lr in lrs]
    else:
        raise ValueError(plan)
    return [j if len(j) == 5 else (*j, "") for j in J]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--plans", default="core,noise,ablation,twod,moment,resolution,tuning")
    ap.add_argument("--extra", default="", help="extra args appended to every run, e.g. '--ac_scale 5'")
    ap.add_argument("--count", action="store_true")
    a = ap.parse_args()
    jobs = []
    for plan in a.plans.split(","):
        jobs += plan_jobs(plan, a.seeds)
    jobs = sorted(set(jobs), key=lambda j: (-cost(j[1], j[4]), j))
    if a.count:
        h = sum(cost(j[1], j[4]) for j in jobs)
        print(f"{len(jobs)} runs, ~{h:.0f} slot-hours; with 4 GPUs x 4 slots per node ~{h/16:.1f} node-hours")
        return
    for p, m, sig, s, ex in jobs:
        print(" ".join(f"--pde {p} --model {m} --sigma {sig:g} --seed {s} {ex} {a.extra}".split()))


if __name__ == "__main__":
    main()
