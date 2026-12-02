#!/usr/bin/env python
"""Inference cost vs the finite-difference solver (R1.8, R3.7, R4.8).

Run ALONE on one GPU (nothing else packed on it) so timings are clean:
  python scripts/timing.py --pde heat --out results/timing_heat.json

Measures wall-clock per full trajectory of n_steps and peak GPU memory, for batch sizes 1 and
200, for the FD solver and every model (weights do not affect cost, so trained checkpoints are
loaded only if --results is given; otherwise freshly initialised models are timed).
Training cost and the break-even estimate are computed in aggregate.py from metrics.json.
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from nca_pde.models import build_model, count_params  # noqa: E402
from nca_pde.pdes import make_ic, make_pde  # noqa: E402

MODELS = ["nca", "pdenet", "fno", "rescnn", "picnn", "icprcnn", "pinn_mlp"]


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


@torch.no_grad()
def time_fn(fn, dev, reps):
    fn()  # warm-up (cuDNN autotune, allocator)
    sync(dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    ts = []
    for _ in range(reps):
        sync(dev)
        t = time.perf_counter()
        fn()
        sync(dev)
        ts.append(time.perf_counter() - t)
    peak = torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == "cuda" else None
    ts.sort()
    return {"median_s": ts[len(ts) // 2], "min_s": ts[0], "peak_mem_MiB": peak}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pde", default="heat")
    p.add_argument("--n_steps", type=int, default=1000)
    p.add_argument("--batches", default="1,200")
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    dev = torch.device(a.device)
    torch.backends.cudnn.benchmark = True
    pde = make_pde(a.pde)
    res = {"pde": a.pde, "n_steps": a.n_steps, "device": str(dev),
           "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None, "results": {}}
    for B in [int(b) for b in a.batches.split(",")]:
        u0 = make_ic("ic4", B, pde.N, torch.Generator().manual_seed(0)).to(dev)

        def run_fd():
            u = u0
            for _ in range(a.n_steps):
                u = pde.step(u)
            return u

        res["results"].setdefault("fd", {})[B] = time_fn(run_fd, dev, a.reps)
        for name in a.models.split(","):
            m = build_model(name).to(dev).eval()
            if hasattr(m, "set_pde"):
                m.set_pde(pde)
            if m.kind == "query":
                fn = lambda m=m: m(u0, a.n_steps)          # one forward pass gives u(n) directly
            else:
                def fn(m=m):
                    z = m.init_state(u0, torch.Generator().manual_seed(0)).to(dev)
                    for _ in range(a.n_steps):
                        z = m(z)
                    return z
            r = time_fn(fn, dev, a.reps)
            r["n_params"] = count_params(m)
            res["results"].setdefault(name, {})[B] = r
            print(f"B={B:4d} {name:10s} {r['median_s']*1e3:9.1f} ms/trajectory  "
                  f"peak {r['peak_mem_MiB']} MiB", flush=True)
        print(f"B={B:4d} {'fd':10s} {res['results']['fd'][B]['median_s']*1e3:9.1f} ms/trajectory", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
