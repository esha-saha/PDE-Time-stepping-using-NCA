#!/usr/bin/env python
"""Train + evaluate ONE (pde, model, noise level, seed) configuration. Idempotent and resumable.

Example:
  python scripts/run_one.py --pde heat --model nca --seed 0 --sigma 0
  python scripts/run_one.py --pde burgers --model fno --seed 1 --sigma 0.05 --time_limit_h 11.5

Outputs in <out>/<pde>/<model>/sig<sigma>/seed<seed>/:
  metrics.json   config, training time, parameter count, error summaries, gate analysis
  errors.npz     per-step, per-IC arrays rel / rms / rel_u0  [n_max, n_test]
  ckpt.pt        final weights (+ optimiser state; resumes automatically if the job was killed)
Exit code 3 = stopped at the time limit with a checkpoint; resubmit the same command.
"""
import argparse
import json
import os
import socket
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from nca_pde.evaluate import HORIZONS, gate_analysis, reference_errors, rollout_errors, summarize  # noqa: E402
from nca_pde.models import NCA, build_model, count_params, lr_for  # noqa: E402
from nca_pde.pdes import DEFAULT_IC, make_pde, test_ics  # noqa: E402
from nca_pde.train import train_icprcnn, train_pinn_mlp, train_stepper  # noqa: E402


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--pde", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sigma", type=float, default=0.0, help="relative training-target noise (0.05 = 5%%)")
    p.add_argument("--n_opt", type=int, default=10000)
    p.add_argument("--R", type=int, default=500)
    p.add_argument("--B", type=int, default=4)
    p.add_argument("--lr", type=float, default=None, help="default: Table 3 of the manuscript")
    p.add_argument("--l1", type=float, default=None)
    p.add_argument("--N", type=int, default=64, help="grid size (resolution study: 32, 128; models retrained per grid)")
    p.add_argument("--n_test", type=int, default=200)
    p.add_argument("--n_max", type=int, default=2000)
    p.add_argument("--ic", default=None, help="IC family; default per PDE (fisher -> ic4_unit)")
    p.add_argument("--ac_scale", type=float, default=5.0, help="Allen-Cahn reaction s(u-u^3)")
    p.add_argument("--burgers_upwind", default="signed", choices=["signed", "backward"])
    p.add_argument("--w_phys", type=float, default=0.1, help="PI-CNN physics weight")
    p.add_argument("--w_phys_ic", type=float, default=0.1, help="IC-PR-CNN physics weight")
    p.add_argument("--grad_clip", type=float, default=1.0, help="as in the authors' baseline script; 0 = off")
    p.add_argument("--ckpt_every", type=int, default=500)
    p.add_argument("--log_every", type=int, default=250)
    p.add_argument("--time_limit_h", type=float, default=None)
    p.add_argument("--no_gate_analysis", action="store_true")
    p.add_argument("--out", default="results")
    p.add_argument("--data", default="data")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--smoke", action="store_true", help="tiny settings to test the plumbing")
    p.add_argument("--force", action="store_true", help="re-run even if metrics.json exists")
    return p.parse_args()


def main():
    a = parse()
    torch.set_num_threads(a.threads)
    if a.smoke:
        a.n_opt, a.R, a.B, a.n_test, a.n_max, a.ckpt_every, a.log_every = 3, 6, 2, 4, min(a.n_max, 100), 2, 1
    # run keys: non-default grid or learning rate get their own directory (resolution / tuning studies)
    pde_key = a.pde if a.N == 64 else f"{a.pde}_N{a.N}"
    model_key = a.model if a.lr is None else f"{a.model}_lr{a.lr:g}"
    if a.l1 is not None:
        model_key = f"{model_key}_l1-{a.l1:g}"
        import nca_pde.train as _T; _T.L1_GATES = a.l1
    run_dir = os.path.join(a.out, pde_key, model_key, f"sig{a.sigma:g}", f"seed{a.seed}")
    os.makedirs(run_dir, exist_ok=True)
    mpath = os.path.join(run_dir, "metrics.json")
    if os.path.exists(mpath) and not a.force:
        print(f"[skip] {mpath} exists")
        return 0
    logf = open(os.path.join(run_dir, "log.txt"), "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    dev = torch.device(a.device)
    pde = make_pde(a.pde, N=a.N, ac_scale=a.ac_scale, burgers_upwind=a.burgers_upwind)
    ic_kind = a.ic or DEFAULT_IC[a.pde]
    torch.manual_seed(a.seed)                     # weight initialisation is part of the seed
    model = build_model(a.model).to(dev)
    if hasattr(model, "set_pde"):
        model.set_pde(pde)
    lr = a.lr if a.lr is not None else lr_for(a.model)
    cfg = {"pde": a.pde, "model": a.model, "pde_key": pde_key, "model_key": model_key, "N": a.N, "seed": a.seed, "sigma": a.sigma, "n_opt": a.n_opt, "R": a.R,
           "B": a.B, "lr": lr, "ic_kind": ic_kind, "w_phys": a.w_phys, "w_phys_ic": a.w_phys_ic,
           "ckpt_every": a.ckpt_every, "log_every": a.log_every, "grad_clip": a.grad_clip,
           "time_limit_s": a.time_limit_h * 3600 if a.time_limit_h else None,
           "n_test": a.n_test, "n_max": a.n_max, "pde_desc": pde.describe(),
           "host": socket.gethostname(), "device": str(dev),
           "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
           "torch": torch.__version__, "smoke": a.smoke}
    log(f"[run] {json.dumps({k: cfg[k] for k in ['pde', 'model', 'seed', 'sigma', 'lr', 'ic_kind']})}"
        f" params={count_params(model)} dt={pde.dt:.4e}")

    # ---------------- train ----------------
    ckpt = os.path.join(run_dir, "ckpt.pt")
    if a.model == "icprcnn":
        tr = train_icprcnn(model, pde, cfg, dev, ckpt, log)
    elif a.model == "pinn_mlp":
        tr = train_pinn_mlp(model, pde, cfg, dev, ckpt, log)
    else:
        tr = train_stepper(model, pde, cfg, dev, ckpt, log)
    if tr["status"] == "time_limit_checkpointed":
        json.dump({"config": cfg, "status": tr["status"]}, open(os.path.join(run_dir, "partial.json"), "w"))
        return 3

    # ---------------- evaluate ----------------
    t_eval = time.time()
    u0 = test_ics(a.pde, n_ics=a.n_test, N=pde.N, ic_kind=ic_kind, cache_dir=a.data)
    horizons = [h for h in HORIZONS if h <= a.n_max] or [a.n_max]
    ref_path = os.path.join(a.data, f"refs_{a.pde}_{ic_kind}_N{pde.N}_n{a.n_test}.pt")
    refs = torch.load(ref_path, weights_only=False) if os.path.exists(ref_path) else None
    capture = [n for n in horizons if refs and n in refs["ref"]]
    cfl_train = pde.cfl_violations
    pde.cfl_violations = 0
    errs, captured = rollout_errors(model, pde, u0, a.n_max, dev, capture_at=capture)
    metrics = {
        "config": cfg, "status": tr["status"], "n_params": count_params(model),
        "train_seconds": tr["train_seconds"], "noise_check_rel_std": tr.get("noise_check_rel_std"),
        "train_history": tr["history"][-20:],
        "cfl_violations_train_steps": cfl_train, "cfl_violations_eval_steps": pde.cfl_violations,
        "rel": summarize(errs["rel"], horizons), "rms": summarize(errs["rms"], horizons, fail_thr=np.inf),
        "rel_u0": summarize(errs["rel_u0"], horizons, fail_thr=np.inf),
    }
    if refs is not None and capture:
        metrics["reference"] = {"kind": refs["kind"], "info": refs.get("info"),
                                "errors": reference_errors(captured, refs["ref"], refs["fd"])}
    if isinstance(model, NCA):
        if model.channels > 1:
            ez, _ = rollout_errors(model, pde, u0, min(a.n_max, 1000), dev, latent_mode="zero")
            metrics["rel_latent_zero"] = summarize(ez["rel"], [h for h in horizons if h <= 1000])
        if not a.no_gate_analysis:
            metrics["gates"] = gate_analysis(model, pde, u0, dev, n_ics=min(50, a.n_test),
                                             snap_steps=(0, min(250, a.n_max // 2), min(500, a.n_max)),
                                             removal_horizons=tuple(h for h in (100, 1000) if h <= a.n_max) or (a.n_max,))
    metrics["eval_seconds"] = time.time() - t_eval
    np.savez_compressed(os.path.join(run_dir, "errors.npz"), **errs)
    with open(mpath + ".tmp", "w") as f:
        json.dump(metrics, f, indent=1)
    os.replace(mpath + ".tmp", mpath)
    r = metrics["rel"]
    log("[done] rel err " + "  ".join(f"n={k}: {v['mean']:.3f} (med {v['median']:.3f}, fail {v['n_fail']})"
                                      for k, v in r.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
