"""
One trainer for every stepper (NCA, its ablations, PDE-Net, FNO, local CNN, PI-CNN), so the
closed-loop protocol is literally identical across models (R1.1, R4.3):

  for s in 1..N_opt:
      sample B ICs (training stream, seeded by the run seed)
      z <- init_state(u0);  u <- u0
      for k in 0..R-1:
          z' <- model(z)                     # input is the model's own detached state
          u  <- Phi_FD(u)                    # clean reference, never noised
          target <- u + sigma*std(u)*eps     # noise on the TARGET only (paper Sec. 4.1)
          loss_k = MSE(observe(z'), target) [+ w_phys * MSE(observe(z'), Phi_FD(observe(z)))  (PI-CNN)]
          backward(loss_k / R)               # = one-step truncated BPTT (K=1), accumulates grads
          z <- detach(z')
      + lambda * ||g||_1 (models with learned gates); Adam step

Backward per rollout step gives exactly the same gradient as summing then backward (the terms
are independent after detach) but keeps memory flat, so FNO fits comfortably.
"""
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from .models import L1_GATES, count_params
from .pdes import make_ic


def _rng_states(gens):
    return {k: g.get_state() for k, g in gens.items()}


def _set_rng_states(gens, states):
    for k, s in states.items():
        gens[k].set_state(s)


def noisy_target(u, sigma, gen):
    if sigma <= 0:
        return u
    eps = torch.randn(u.shape, generator=gen).to(u.device, u.dtype)
    return u + sigma * u.std(dim=(2, 3), keepdim=True) * eps


def save_ckpt(path, model, opt, step, gens, history, extra=None):
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict() if opt else None, "step": step,
                "rng": _rng_states(gens), "history": history, "extra": extra or {}}, tmp)
    os.replace(tmp, path)  # atomic: a job killed mid-save never corrupts the checkpoint


def try_resume(path, model, opt, gens):
    if not os.path.exists(path):
        return 0, []
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    if opt is not None and ck["opt"] is not None:
        opt.load_state_dict(ck["opt"])
    _set_rng_states(gens, ck["rng"])
    return ck["step"], ck["history"]


def train_stepper(model, pde, cfg, device, ckpt_path, log=print):
    """cfg keys: n_opt, R, B, lr, sigma, seed, ic_kind, w_phys, ckpt_every, log_every, grad_clip,
    time_limit_s (stop cleanly and leave a checkpoint before the Slurm limit)."""
    gens = {"ic": torch.Generator().manual_seed(1000 + cfg["seed"]),
            "latent": torch.Generator().manual_seed(2000 + cfg["seed"]),
            "noise": torch.Generator().manual_seed(3000 + cfg["seed"])}
    torch.manual_seed(cfg["seed"])

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=cfg["lr"]) if params and cfg["lr"] > 0 else None
    if opt is None:
        return {"status": "no_training", "train_seconds": 0.0, "history": []}

    start, history = try_resume(ckpt_path, model, opt, gens)
    if start == 0 and hasattr(model, "calibrate_feat_norm"):
        cal = make_ic(cfg["ic_kind"], 64, pde.N, torch.Generator().manual_seed(4000 + cfg["seed"]))
        model.calibrate_feat_norm(cal.to(device), gens["latent"])

    has_gate = hasattr(model, "gate") and isinstance(getattr(model, "gate"), torch.nn.Parameter)
    w_phys = cfg.get("w_phys", 0.0) if cfg["model"] == "picnn" else 0.0
    R, B, sigma = cfg["R"], cfg["B"], cfg["sigma"]
    noise_check = None
    t0 = time.time()
    prev_elapsed = history[-1]["elapsed_s"] if history else 0.0
    status = "done"

    model.train()
    for s in range(start, cfg["n_opt"]):
        u0 = make_ic(cfg["ic_kind"], B, pde.N, gens["ic"]).to(device)
        z = model.init_state(u0, gens["latent"]).to(device)
        u = u0
        opt.zero_grad(set_to_none=True)
        loss_sum, n_logged = 0.0, 0
        for k in range(R):
            z_next = model(z)
            with torch.no_grad():
                u = pde.step(u)
                tgt = noisy_target(u, sigma, gens["noise"])
                if noise_check is None:
                    # Fingerprint proving the noise level reaches the loss (guards against the
                    # Table 5 failure mode where 5% and 10% runs were identical).
                    noise_check = float(((tgt - u).std(dim=(2, 3)) / (u.std(dim=(2, 3)) + 1e-12)).mean())
            pred = model.observe(z_next)
            lk = F.mse_loss(pred, tgt)
            if w_phys > 0:
                with torch.no_grad():
                    phys_tgt = pde.step(model.observe(z))
                lk = lk + w_phys * F.mse_loss(pred, phys_tgt)
            (lk / R).backward()
            if k % 50 == 0 or k == R - 1:  # sample the loss for logging (avoids a sync every step)
                loss_sum += lk.item()
                n_logged += 1
            z = z_next.detach()
        reg = 0.0
        if has_gate:
            l1 = L1_GATES * model.gate.abs().sum()
            l1.backward()
            reg = l1.item()
        bad = any((p.grad is not None and not torch.isfinite(p.grad).all()) for p in params)
        if bad or not torch.isfinite(z).all():
            status = "diverged_in_training"
            log(f"[train] non-finite state/gradient at Adam step {s}; stopping")
            break
        if cfg.get("grad_clip"):
            torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
        opt.step()

        elapsed = prev_elapsed + time.time() - t0
        if s % cfg["log_every"] == 0 or s == cfg["n_opt"] - 1:
            rec = {"step": s, "loss_sampled": loss_sum / max(1, n_logged), "l1": reg,
                   "elapsed_s": elapsed}
            history.append(rec)
            log(f"[train] step {s} loss~{rec['loss_sampled']:.3e} l1 {reg:.2e} t {elapsed:.0f}s")
        if (s + 1) % cfg["ckpt_every"] == 0:
            history.append({"step": s, "elapsed_s": elapsed, "ckpt": True})
            save_ckpt(ckpt_path, model, opt, s + 1, gens, history)
        if cfg.get("time_limit_s") and time.time() - t0 > cfg["time_limit_s"]:
            history.append({"step": s, "elapsed_s": elapsed, "ckpt": True})
            save_ckpt(ckpt_path, model, opt, s + 1, gens, history)
            status = "time_limit_checkpointed"
            log("[train] time limit reached; checkpoint saved, resubmit to continue")
            break

    train_seconds = prev_elapsed + time.time() - t0
    if status == "done":
        save_ckpt(ckpt_path, model, opt, cfg["n_opt"], gens, history)
    return {"status": status, "train_seconds": train_seconds, "history": history,
            "noise_check_rel_std": noise_check, "n_params": count_params(model)}


def train_icprcnn(model, pde, cfg, device, ckpt_path, log=print):
    """IC-conditioned physics-regularised CNN (manuscript "PINN"), same protocol as the authors'
    train_pinn_cnn: per Adam step one query horizon n (40%: one of the evaluation horizons,
    otherwise uniform in 1..t_max), and
        loss = w_data*MSE(f(u0,n), u_n [+noise]) + w_ic*MSE(f(u0,0), u0)
             + w_phys*MSE((f(u0,n+1) - f(u0,n))/dt, RHS(f(u0,n))) / mean(RHS^2)
    with w_data = w_ic = 10, w_phys = 0.1 and grad-norm clipping 1.0 as in the original code."""
    import random as _random
    gens = {"ic": torch.Generator().manual_seed(1000 + cfg["seed"]),
            "noise": torch.Generator().manual_seed(3000 + cfg["seed"])}
    py = _random.Random(5000 + cfg["seed"])
    torch.manual_seed(cfg["seed"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    start, history = try_resume(ckpt_path, model, opt, gens)
    if history and "py_rng" in history[-1]:
        py.setstate(eval(history[-1]["py_rng"]))  # tuple repr written below
    B, t_max = cfg["B"], int(model.t_max)
    t_list = cfg.get("icpr_t_list", [100, 200, 600, 800, 1000])
    w_data, w_ic, w_phys = cfg.get("w_data", 10.0), cfg.get("w_ic", 10.0), cfg.get("w_phys_ic", 0.1)
    t0 = time.time()
    prev_elapsed = history[-1]["elapsed_s"] if history else 0.0
    status, noise_check = "done", None
    for s in range(start, cfg["n_opt"]):
        u0 = make_ic(cfg["ic_kind"], B, pde.N, gens["ic"]).to(device)
        n = py.choice(t_list) if py.random() < 0.4 else py.randint(1, t_max)
        with torch.no_grad():
            u = u0
            for _ in range(n):
                u = pde.step(u)
            tgt = noisy_target(u, cfg["sigma"], gens["noise"])
            if noise_check is None:
                noise_check = float(((tgt - u).std(dim=(2, 3)) / (u.std(dim=(2, 3)) + 1e-12)).mean())
        pred = model(u0, n)
        data_loss = F.mse_loss(pred, tgt)
        ic_loss = F.mse_loss(model(u0, 0), u0)
        pred_p = model(u0, min(n + 1, t_max))
        rhs = pde.rhs(pred)
        phys_loss = F.mse_loss((pred_p - pred) / pde.dt, rhs) / (rhs.pow(2).mean() + 1e-8)
        loss = w_data * data_loss + w_ic * ic_loss + w_phys * phys_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(loss):
            status = "diverged_in_training"
            break
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip") or 1.0)
        opt.step()
        elapsed = prev_elapsed + time.time() - t0
        if s % cfg["log_every"] == 0 or s == cfg["n_opt"] - 1:
            history.append({"step": s, "loss": loss.item(), "data": data_loss.item(), "phys": phys_loss.item(),
                            "elapsed_s": elapsed})
            log(f"[train] step {s} loss {loss.item():.3e} (data {data_loss.item():.2e} phys {phys_loss.item():.2e}) "
                f"n={n} t {elapsed:.0f}s")
        stop = cfg.get("time_limit_s") and time.time() - t0 > cfg["time_limit_s"]
        if (s + 1) % cfg["ckpt_every"] == 0 or stop:
            history.append({"step": s, "elapsed_s": elapsed, "py_rng": repr(py.getstate())})
            save_ckpt(ckpt_path, model, opt, s + 1, gens, history)
        if stop:
            status = "time_limit_checkpointed"
            break
    train_seconds = prev_elapsed + time.time() - t0
    if status == "done":
        save_ckpt(ckpt_path, model, opt, cfg["n_opt"], gens, history)
    return {"status": status, "train_seconds": train_seconds,
            "history": [h for h in history if "py_rng" not in h],
            "noise_check_rel_std": noise_check, "n_params": count_params(model)}


# --------------------------------------------------------------------------------------
# Original continuous PINN (authors' train_pinn, MLP branch)
# --------------------------------------------------------------------------------------

def _grad(y, x):
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y), create_graph=True, retain_graph=True)[0]


def continuous_residual(pde, u, x, y, t):
    """Residual of the continuous PDE (should be ~0), derivatives by autograd."""
    u_x, u_y, u_t = _grad(u, x), _grad(u, y), _grad(u, t)
    lap = _grad(u_x, x) + _grad(u_y, y)
    P = pde.params
    if pde.name == "heat":
        return u_t - P["alpha"] * lap
    if pde.name == "advection":
        return u_t + P["c"] * u_x
    if pde.name == "advection2d":
        return u_t + P["cx"] * u_x + P["cy"] * u_y
    if pde.name == "burgers":
        return u_t + u * u_x - P["nu"] * lap
    if pde.name == "burgers2d":
        return u_t + u * (u_x + u_y) - P["nu"] * lap
    if pde.name == "allen_cahn":
        return u_t - P["eps"] * lap - P["scale"] * (u - u ** 3)
    if pde.name == "fisher":
        return u_t - P["D"] * lap - P["r"] * u * (1 - u)
    raise ValueError(pde.name)


def train_pinn_mlp(model, pde, cfg, device, ckpt_path, log=print):
    """Same protocol as the authors' train_pinn (MLP): per Adam step
      IC loss    on all B*N^2 grid points at t = 0
      physics    autograd residual at n_col random (x, y, u0) points, t ~ U[0, t_end]
      data       FD solution at one horizon n (40%: an evaluation horizon, else U{1..t_max}),
                 n_col random grid points
      loss = 0.1*phys + 10*ic + 10*data, grad clip 1.0, t_max = 1000 steps."""
    import random as _random
    model.set_pde(pde)
    gens = {"ic": torch.Generator().manual_seed(1000 + cfg["seed"]),
            "noise": torch.Generator().manual_seed(3000 + cfg["seed"]),
            "pts": torch.Generator().manual_seed(6000 + cfg["seed"])}
    py = _random.Random(5000 + cfg["seed"])
    torch.manual_seed(cfg["seed"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    start, history = try_resume(ckpt_path, model, opt, gens)
    if history and "py_rng" in history[-1]:
        py.setstate(eval(history[-1]["py_rng"]))
    B, N, L, dt = cfg["B"], pde.N, pde.L, pde.dt
    t_max = cfg.get("pinn_t_max", 1000)
    t_list = cfg.get("icpr_t_list", [100, 200, 600, 800, 1000])
    n_col = cfg.get("pinn_n_col", 1024)
    w_phys, w_ic, w_data = cfg.get("pinn_phys_w", 0.1), cfg.get("pinn_ic_w", 10.0), cfg.get("pinn_data_w", 10.0)
    xx, yy = model.grid(N, device, torch.float32)
    t0 = time.time()
    prev_elapsed = history[-1]["elapsed_s"] if history else 0.0
    status, noise_check = "done", None

    def ri(hi, n):
        return torch.randint(0, hi, (n,), generator=gens["pts"]).to(device)

    for s in range(start, cfg["n_opt"]):
        u0 = make_ic(cfg["ic_kind"], B, N, gens["ic"]).to(device)
        # IC loss on the full grid
        x_ic = xx.reshape(1, -1).expand(B, -1).reshape(-1)
        y_ic = yy.reshape(1, -1).expand(B, -1).reshape(-1)
        ic_loss = F.mse_loss(model.forward_points(x_ic, y_ic, torch.zeros_like(x_ic), u0.reshape(-1)), u0.reshape(-1))
        # physics loss at random collocation points
        bi, ii, jj = ri(B, n_col), ri(N, n_col), ri(N, n_col)
        x_p = ((jj.float() + 0.5) * (L / N)).requires_grad_(True)
        y_p = ((ii.float() + 0.5) * (L / N)).requires_grad_(True)
        t_p = (torch.rand(n_col, generator=gens["pts"]).to(device) * t_max * dt).requires_grad_(True)
        u_p = model.forward_points(x_p, y_p, t_p, u0[bi, 0, ii, jj])
        phys_loss = continuous_residual(pde, u_p, x_p, y_p, t_p).pow(2).mean()
        # data loss at one horizon
        n = py.choice(t_list) if py.random() < 0.4 else py.randint(1, t_max)
        with torch.no_grad():
            u = u0
            for _ in range(n):
                u = pde.step(u)
            tgt = noisy_target(u, cfg["sigma"], gens["noise"])
            if noise_check is None:
                noise_check = float(((tgt - u).std(dim=(2, 3)) / (u.std(dim=(2, 3)) + 1e-12)).mean())
        nd = min(n_col, N * N)
        bi, ii, jj = ri(B, nd), ri(N, nd), ri(N, nd)
        x_d, y_d = (jj.float() + 0.5) * (L / N), (ii.float() + 0.5) * (L / N)
        pred_d = model.forward_points(x_d, y_d, torch.full_like(x_d, n * dt), u0[bi, 0, ii, jj])
        data_loss = F.mse_loss(pred_d, tgt[bi, 0, ii, jj])
        loss = w_phys * phys_loss + w_ic * ic_loss + w_data * data_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(loss):
            status = "diverged_in_training"
            break
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip") or 1.0)
        opt.step()
        elapsed = prev_elapsed + time.time() - t0
        if s % cfg["log_every"] == 0 or s == cfg["n_opt"] - 1:
            history.append({"step": s, "loss": loss.item(), "phys": phys_loss.item(), "ic": ic_loss.item(),
                            "data": data_loss.item(), "elapsed_s": elapsed})
            log(f"[train] step {s} loss {loss.item():.3e} (phys {phys_loss.item():.2e} ic {ic_loss.item():.2e} "
                f"data {data_loss.item():.2e}) n={n} t {elapsed:.0f}s")
        stop = cfg.get("time_limit_s") and time.time() - t0 > cfg["time_limit_s"]
        if (s + 1) % cfg["ckpt_every"] == 0 or stop:
            history.append({"step": s, "elapsed_s": elapsed, "py_rng": repr(py.getstate())})
            save_ckpt(ckpt_path, model, opt, s + 1, gens, history)
        if stop:
            status = "time_limit_checkpointed"
            break
    train_seconds = prev_elapsed + time.time() - t0
    if status == "done":
        save_ckpt(ckpt_path, model, opt, cfg["n_opt"], gens, history)
    return {"status": status, "train_seconds": train_seconds,
            "history": [h for h in history if "py_rng" not in h],
            "noise_check_rel_std": noise_check, "n_params": count_params(model)}
