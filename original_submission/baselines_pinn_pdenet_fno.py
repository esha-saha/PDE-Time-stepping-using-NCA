"""
Baseline PDE emulators with the same setup as neural_cafe.py / run_nca_multi_pde.py:

  IC=4 smooth fields, N=64, rollout=500, eval T ∈ {100,200,600,800,1000}

Models:
  1. PINN   – continuous MLP u_θ(x,y,t,u₀) with autograd PDE residual + IC + data loss
  2. PDE-Net – learnable conv filters + nonlinear Δt map (one-step BPTT)
  3. FNO    – Fourier Neural Operator time-stepper (one-step BPTT)
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.ticker import FormatStrFormatter

from pde_shared import (
    PDE_CHOICES,
    T_LIST_DEFAULT,
    add_observation_noise,
    burgers_flux,
    configure_advection,
    get_dt,
    grad_x_upwind,
    laplace,
    pde_step,
    rollout_oracle,
    seed_ic,
    set_seed,
    step_to_t_norm,
)

from model_scaling import build_fno, build_pinn, scaled_config

MODEL_CHOICES = ["pinn", "pde_net", "fno"]


# -----------------------------
# PINN — continuous MLP u_θ(x,y,t,u₀) + autograd physics
# -----------------------------
class PINN(nn.Module):
    """MLP on (x, y, t, u₀) with tanh activations.

    u₀ is the initial condition at (x,y), so the network can represent
    different random ICs. Physics uses autograd ∂/∂x, ∂/∂y, ∂/∂t.
    """

    def __init__(self, hidden: int = 64, n_layers: int = 5):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = 4
        layers.append(nn.Linear(in_dim, hidden))
        layers.append(nn.Tanh())
        for _ in range(n_layers - 1):
            layers.append(nn.Linear(hidden, hidden))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward_points(self, x, y, t, u0):
        """x,y,t,u0: (N,) tensors → (N,) predictions."""
        inp = torch.stack([x, y, t, u0], dim=-1)
        return self.net(inp).squeeze(-1)

    def forward_grid(self, u0: torch.Tensor, t_phys: float, L: float) -> torch.Tensor:
        """u0: (B,1,N,N) → pred (B,1,N,N) at physical time t_phys."""
        b, _, n, _ = u0.shape
        xx, yy, _ = _grid_coords(n, L, u0.device, u0.dtype)
        n_pts = n * n
        x_flat = xx.reshape(1, n_pts).expand(b, n_pts).reshape(-1)
        y_flat = yy.reshape(1, n_pts).expand(b, n_pts).reshape(-1)
        u0_flat = u0.reshape(b, n_pts).reshape(-1)
        t_flat = torch.full((b * n_pts,), float(t_phys), device=u0.device, dtype=u0.dtype)
        pred = self.forward_points(x_flat, y_flat, t_flat, u0_flat)
        return pred.reshape(b, 1, n, n)


# -----------------------------
# PINN — IC-conditioned grid CNN (main-table architecture)
# u(t) = u0 + τ CNN(u0, τ), τ=(t_norm+1)/2 ∈ [0,1]  (hard IC at τ=0)
# Physics: FD residual u_t ≈ PDE rhs, relative MSE (matches original CNN runs).
# -----------------------------
class PINNCNN(nn.Module):
    """Grid CNN used in the main PINN baseline (~208k params at hidden=64)."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2, hidden, 5, padding=2, padding_mode="circular"),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 5, padding=2, padding_mode="circular"),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 5, padding=2, padding_mode="circular"),
            nn.GELU(),
            nn.Conv2d(hidden, 1, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, u0: torch.Tensor, t_norm):
        if not torch.is_tensor(t_norm):
            t_norm = torch.tensor(t_norm, device=u0.device, dtype=u0.dtype)
        else:
            t_norm = t_norm.to(device=u0.device, dtype=u0.dtype)
        tau = 0.5 * (t_norm + 1.0)
        if tau.ndim == 0:
            tau_map = tau.view(1, 1, 1, 1).expand(u0.size(0), 1, u0.size(2), u0.size(3))
        else:
            tau_map = tau.view(-1, 1, 1, 1).expand(u0.size(0), 1, u0.size(2), u0.size(3))
        return u0 + tau_map * self.net(torch.cat([u0, tau_map], dim=1))


def _pde_rhs(u, pde: str, dx: float):
    """Spatial PDE right-hand side so that u_t = rhs (FD, periodic)."""
    if pde == "heat":
        return laplace(u, dx)
    if pde == "advection":
        return -grad_x_upwind(u, dx, c=1.0)
    if pde == "burgers":
        return -burgers_flux(u, dx) + 0.1 * laplace(u, dx)
    if pde == "allen_cahn":
        return 1e-3 * laplace(u, dx) + 5.0 * u - 5.0 * u**3
    if pde == "fisher":
        return laplace(u, dx) + u * (1.0 - u)
    raise ValueError(pde)


def _grid_coords(n: int, L: float, device, dtype):
    dx = L / n
    lin = torch.arange(n, device=device, dtype=dtype) * dx + 0.5 * dx
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    return xx, yy, dx


def _grad(y, x):
    return torch.autograd.grad(
        y, x, grad_outputs=torch.ones_like(y), create_graph=True, retain_graph=True
    )[0]


def _pde_residual_autograd(u, x, y, t, pde: str):
    """Continuous PDE residual (should be ≈ 0). u depends on x,y,t."""
    u_x = _grad(u, x)
    u_y = _grad(u, y)
    u_t = _grad(u, t)
    u_xx = _grad(u_x, x)
    u_yy = _grad(u_y, y)
    lap = u_xx + u_yy

    if pde == "heat":
        return u_t - lap
    if pde == "advection":
        return u_t + u_x
    if pde == "burgers":
        return u_t + u * u_x - 0.1 * lap
    if pde == "allen_cahn":
        return u_t - 1e-3 * lap - 5.0 * u + 5.0 * u**3
    if pde == "fisher":
        return u_t - lap - u * (1.0 - u)
    raise ValueError(pde)


def _sample_collocation(u0, n_col, L, device):
    """Sample (batch_idx, x, y, u0_val) collocation tuples on the grid."""
    b, _, n, _ = u0.shape
    bi = torch.randint(0, b, (n_col,), device=device)
    ii = torch.randint(0, n, (n_col,), device=device)
    jj = torch.randint(0, n, (n_col,), device=device)
    dx = L / n
    x = (jj.float() + 0.5) * dx
    y = (ii.float() + 0.5) * dx
    u0v = u0[bi, 0, ii, jj]
    return bi, x, y, u0v, dx


def _eval_t_list(args) -> list[int]:
    return list(getattr(args, "t_list", None) or T_LIST_DEFAULT)


def _t_max_step(args) -> int:
    t_list = _eval_t_list(args)
    return max(args.rollout, max(t_list))


def train_pinn_cnn(model, args, pde: str, device: str):
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    dx = args.L / args.N
    dt_ref = get_dt(pde, dx)
    t_max = _t_max_step(args)
    t_list = _eval_t_list(args)

    for step in range(args.steps):
        u0 = seed_ic(args.batch, args.N, args.ic, device)
        if random.random() < 0.4:
            n_steps = random.choice(t_list)
        else:
            n_steps = random.randint(1, t_max)
        t_norm = torch.tensor(step_to_t_norm(n_steps, t_max), device=device, dtype=u0.dtype)
        pred = model(u0, t_norm)

        with torch.no_grad():
            u_ref = rollout_oracle(u0, pde, dx, n_steps)
            noise = float(getattr(args, "noise", 0.0) or 0.0)
            if noise > 0.0:
                u_ref = add_observation_noise(u_ref, noise)
        data_loss = F.mse_loss(pred, u_ref)

        # Hard IC: τ=0 → pred=u0; keep an explicit term in case of numerical drift.
        ic_loss = F.mse_loss(model(u0, torch.tensor(-1.0, device=device, dtype=u0.dtype)), u0)

        dtn = 2.0 / float(t_max)
        t_norm_p = torch.clamp(t_norm + dtn, max=1.0)
        pred_p = model(u0, t_norm_p)
        u_t = (pred_p - pred) / dt_ref
        rhs = _pde_rhs(pred, pde, dx)
        phys_loss = F.mse_loss(u_t, rhs) / (rhs.pow(2).mean() + 1e-8)

        loss = (
            args.pinn_phys_w * phys_loss
            + args.pinn_ic_w * ic_loss
            + args.pinn_data_w * data_loss
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()

        if step % args.log_every == 0:
            print(
                f"[PINN-CNN/{pde}] Step {step}, Loss {loss.item():.6f} "
                f"(phys={phys_loss.item():.4f} ic={ic_loss.item():.4f} data={data_loss.item():.4f}) "
                f"n={n_steps}/{t_max}",
                flush=True,
            )
    return model


def train_pinn(model, args, pde: str, device: str):
    if getattr(args, "pinn_arch", "mlp") == "cnn" or isinstance(model, PINNCNN):
        return train_pinn_cnn(model, args, pde, device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    dx = args.L / args.N
    dt_ref = get_dt(pde, dx)
    t_max = _t_max_step(args)
    t_list = _eval_t_list(args)
    t_end = t_max * dt_ref

    for step in range(args.steps):
        u0 = seed_ic(args.batch, args.N, args.ic, device)

        # --- IC loss: u(x,y,0) = u₀ ---
        xx, yy, _ = _grid_coords(args.N, args.L, device, u0.dtype)
        n_pts = args.N * args.N
        x_ic = xx.reshape(1, n_pts).expand(args.batch, n_pts).reshape(-1).clone().requires_grad_(True)
        y_ic = yy.reshape(1, n_pts).expand(args.batch, n_pts).reshape(-1).clone().requires_grad_(True)
        t_ic = torch.zeros(args.batch * n_pts, device=device, dtype=u0.dtype, requires_grad=True)
        u0_ic = u0.reshape(args.batch * n_pts).clone()
        u_pred_ic = model.forward_points(x_ic, y_ic, t_ic, u0_ic)
        ic_loss = F.mse_loss(u_pred_ic, u0_ic.detach())

        # --- Physics loss: autograd PDE residual at random (x,y,t,u₀) ---
        n_phys = args.pinn_n_col
        _, x_p, y_p, u0_p, _ = _sample_collocation(u0, n_phys, args.L, device)
        t_p = torch.rand(n_phys, device=device, dtype=u0.dtype) * t_end
        x_p = x_p.clone().requires_grad_(True)
        y_p = y_p.clone().requires_grad_(True)
        t_p = t_p.clone().requires_grad_(True)
        u0_p = u0_p.detach()
        u_ph = model.forward_points(x_p, y_p, t_p, u0_p)
        res = _pde_residual_autograd(u_ph, x_p, y_p, t_p, pde)
        phys_loss = (res**2).mean()

        # --- Data loss: oracle snapshots at random horizons ---
        if random.random() < 0.4:
            n_steps = random.choice(t_list)
        else:
            n_steps = random.randint(1, t_max)
        with torch.no_grad():
            u_ref = rollout_oracle(u0, pde, dx, n_steps)
            noise = float(getattr(args, "noise", 0.0) or 0.0)
            if noise > 0.0:
                u_ref = add_observation_noise(u_ref, noise)
        t_data = n_steps * dt_ref
        n_data = min(n_phys, args.N * args.N)
        ii = torch.randint(0, args.N, (n_data,), device=device)
        jj = torch.randint(0, args.N, (n_data,), device=device)
        bi = torch.randint(0, args.batch, (n_data,), device=device)
        u_tgt = u_ref[bi, 0, ii, jj]
        dx_ = args.L / args.N
        x_d = (jj.float() + 0.5) * dx_
        y_d = (ii.float() + 0.5) * dx_
        u0_d = u0[bi, 0, ii, jj]
        t_d = torch.full((n_data,), t_data, device=device, dtype=u0.dtype)
        u_pred_d = model.forward_points(x_d, y_d, t_d, u0_d)
        data_loss = F.mse_loss(u_pred_d, u_tgt)

        loss = (
            args.pinn_phys_w * phys_loss
            + args.pinn_ic_w * ic_loss
            + args.pinn_data_w * data_loss
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()

        if step % args.log_every == 0:
            print(
                f"[PINN/{pde}] Step {step}, Loss {loss.item():.6f} "
                f"(phys={phys_loss.item():.4f} ic={ic_loss.item():.4f} data={data_loss.item():.4f}) "
                f"n={n_steps}/{t_max}",
                flush=True,
            )
    return model


@torch.no_grad()
def evaluate_pinn(model, args, pde, device, t_list, n_seeds, eval_seed):
    set_seed(eval_seed)
    dx = args.L / args.N

    u0 = seed_ic(n_seeds, args.N, args.ic, device)
    u = u0.clone()
    t_max_eval = max(t_list)
    error_matrix = np.zeros((n_seeds, t_max_eval), dtype=np.float32)
    snapshots, t_phys_at = {}, {}
    t_set = set(t_list)
    t_phys = 0.0

    for t in range(t_max_eval):
        dt = get_dt(pde, dx, u)
        t_phys += dt
        u = pde_step(u, pde, dx)
        if isinstance(model, PINNCNN):
            t_max = _t_max_step(args)
            t_norm = torch.tensor(step_to_t_norm(t + 1, t_max), device=device, dtype=u0.dtype)
            pred = model(u0, t_norm)
        else:
            pred = model.forward_grid(u0, t_phys, args.L)
        if not torch.isfinite(pred).all() or not torch.isfinite(u).all():
            error_matrix[:, t:] = np.nan
            break
        diff_norm = torch.norm((pred - u).flatten(1), dim=1)
        u_norm = torch.norm(u.flatten(1), dim=1) + 1e-8
        error_matrix[:, t] = (diff_norm / u_norm).cpu().numpy()
        if (t + 1) in t_set:
            snapshots[t + 1] = (u.clone(), pred.clone())
            t_phys_at[t + 1] = t_phys
    return error_matrix, snapshots, t_phys_at


# -----------------------------
# PDE-Net / FNO steppers
# -----------------------------
class PDENet(nn.Module):
    def __init__(self, n_filters: int = 8, hidden: int = 64):
        super().__init__()
        self.filters = nn.Conv2d(1, n_filters, kernel_size=5, padding=0, bias=False)
        self.mlp = nn.Sequential(
            nn.Conv2d(1 + n_filters, hidden, 1),
            nn.ReLU(),
            nn.Conv2d(hidden, hidden, 1),
            nn.ReLU(),
            nn.Conv2d(hidden, 1, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, u):
        feats = self.filters(F.pad(u, (2, 2, 2, 2), mode="circular"))
        return u + self.mlp(torch.cat([u, feats], dim=1))


class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        scale = 1 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(scale * torch.rand(in_channels, out_channels, modes1, modes2, 2))
        self.weights2 = nn.Parameter(scale * torch.rand(in_channels, out_channels, modes1, modes2, 2))

    def compl_mul2d(self, input, weights):
        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def forward(self, x):
        b, _, h, w = x.shape
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(b, self.out_channels, h, w // 2 + 1, dtype=torch.cfloat, device=x.device)
        w1 = torch.view_as_complex(self.weights1)
        w2 = torch.view_as_complex(self.weights2)
        out_ft[:, :, : self.modes1, : self.modes2] = self.compl_mul2d(
            x_ft[:, :, : self.modes1, : self.modes2], w1
        )
        out_ft[:, :, -self.modes1 :, : self.modes2] = self.compl_mul2d(
            x_ft[:, :, -self.modes1 :, : self.modes2], w2
        )
        return torch.fft.irfft2(out_ft, s=(h, w))


class FNO2d(nn.Module):
    def __init__(self, modes=12, width=32, n_layers=4):
        super().__init__()
        self.lift = nn.Conv2d(1, width, 1)
        self.specs = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(n_layers)])
        self.ws = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(n_layers)])
        self.proj = nn.Sequential(nn.Conv2d(width, width, 1), nn.GELU(), nn.Conv2d(width, 1, 1))
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, u):
        x = self.lift(u)
        for spec, w in zip(self.specs, self.ws):
            x = F.gelu(spec(x) + w(x))
        return u + self.proj(x)


def train_stepper(model, args, pde: str, device: str, name: str):
    """Match neural_cafe.py: accumulate loss over rollout, detach every step."""
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    dx = args.L / args.N
    noise = float(getattr(args, "noise", 0.0) or 0.0)

    for step in range(args.steps):
        u = seed_ic(args.batch, args.N, args.ic, device)
        pred = u.clone()
        loss = 0.0
        for _ in range(args.rollout):
            pred = model(pred)
            u = pde_step(u, pde, dx)
            u_tgt = add_observation_noise(u, noise) if noise > 0.0 else u
            loss = loss + F.mse_loss(pred, u_tgt)
            pred = pred.detach()
        loss = loss / args.rollout
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        if step % args.log_every == 0:
            print(f"[{name}/{pde}] Step {step}, Loss {loss.item():.6f}", flush=True)
    return model


@torch.no_grad()
def evaluate_stepper(model, args, pde, device, t_list, n_seeds, eval_seed):
    set_seed(eval_seed)
    dx = args.L / args.N
    t_max = max(t_list)
    u = seed_ic(n_seeds, args.N, args.ic, device)
    pred = u.clone()
    error_matrix = np.zeros((n_seeds, t_max), dtype=np.float32)
    snapshots, t_phys_at = {}, {}
    t_set = set(t_list)
    t_phys = 0.0

    for t in range(t_max):
        dt = get_dt(pde, dx, u)
        t_phys += dt
        u = pde_step(u, pde, dx)
        pred = model(pred)
        diff_norm = torch.norm((pred - u).flatten(1), dim=1)
        u_norm = torch.norm(u.flatten(1), dim=1) + 1e-8
        error_matrix[:, t] = (diff_norm / u_norm).cpu().numpy()
        if (t + 1) in t_set:
            snapshots[t + 1] = (u.clone(), pred.clone())
            t_phys_at[t + 1] = t_phys
    return error_matrix, snapshots, t_phys_at


def save_plots(tag, out_dir, error_matrix, snapshots, t_list, t_phys_at):
    t_max = error_matrix.shape[1]
    best_seed = int(np.argmin(error_matrix[:, t_max - 1]))
    fig, axs = plt.subplots(3, len(t_list), figsize=(5 * len(t_list), 12))
    for col, T in enumerate(t_list):
        u, pred = snapshots[T]
        u_s, pred_s = u[best_seed, 0].cpu(), pred[best_seed, 0].cpu()
        err_s = (u_s - pred_s).abs()
        t_phys = t_phys_at[T]
        for row, img, title, cmap in [
            (0, u_s, f"T={T} (t={t_phys:.4f})\nGround Truth", "viridis"),
            (1, pred_s, "Model Prediction", "viridis"),
            (2, err_s, "Absolute Error", "inferno"),
        ]:
            im = axs[row, col].imshow(img, cmap=cmap)
            axs[row, col].set_title(title, fontsize=18, fontweight="bold")
            axs[row, col].axis("off")
            cbar = fig.colorbar(im, ax=axs[row, col])
            ticks = np.linspace(im.get_clim()[0], im.get_clim()[1], 5)
            cbar.set_ticks(ticks)
            cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            cbar.ax.tick_params(labelsize=12)
    plt.tight_layout()
    fig.savefig(out_dir / f"{tag}_snapshots.png", dpi=120)
    plt.close(fig)

    mean_curve = error_matrix.mean(axis=0)
    std_curve = error_matrix.std(axis=0)
    plt.figure(figsize=(8, 5))
    plt.plot(mean_curve, linewidth=2, label="Mean Error")
    plt.fill_between(np.arange(t_max), mean_curve - std_curve, mean_curve + std_curve, alpha=0.3)
    plt.xlabel("Step", fontsize=18, fontweight="bold")
    plt.ylabel("Relative L2 Error", fontsize=18, fontweight="bold")
    plt.title(f"Mean ± Std Error ({error_matrix.shape[0]} Seeds)", fontsize=20, fontweight="bold")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"{tag}_error_curve.png", dpi=120)
    plt.close()


def write_tables(rows, out_dir: Path, stem: str, t_list: list[int] | None = None):
    t_list = t_list or list(T_LIST_DEFAULT)
    fieldnames = (
        ["model", "pde", "n_params", "N", "rollout"]
        + [f"T{t}_mean" for t in t_list]
        + [f"T{t}_std" for t in t_list]
    )
    csv_path = out_dir / f"{stem}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    header = "| Model | PDE | " + " | ".join(f"T={t}" for t in t_list) + " |"
    sep = "|---|---|" + "|".join(["---"] * len(t_list)) + "|"
    lines = ["# Baseline relative L2 errors (mean ± std)", "", header, sep]
    for row in rows:
        cells = [f"{row[f'T{t}_mean']:.4f} ± {row[f'T{t}_std']:.4f}" for t in t_list]
        lines.append(f"| {row['model']} | {row['pde']} | " + " | ".join(cells) + " |")
    (out_dir / f"{stem}.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {csv_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=MODEL_CHOICES, choices=MODEL_CHOICES)
    p.add_argument("--pdes", nargs="+", default=PDE_CHOICES, choices=PDE_CHOICES)
    p.add_argument("--N", type=int, default=64)
    p.add_argument("--L", type=float, default=2.0)
    p.add_argument("--ic", type=int, default=4)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--rollout", type=int, default=500)
    p.add_argument(
        "--t_list",
        type=int,
        nargs="+",
        default=None,
        help="Eval horizons (default: 100 200 600 800 1000)",
    )
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--log_every", type=int, default=1000)
    p.add_argument("--n_seeds", type=int, default=200)
    p.add_argument("--eval_seed", type=int, default=12345)
    p.add_argument(
        "--noise",
        type=float,
        default=0.0,
        help="Relative Gaussian noise on training oracle targets (e.g. 0.02 = 2%%). Eval stays clean.",
    )
    p.add_argument("--adv_cfl", type=float, default=0.5,
                   help="Advection CFL number: dt = adv_cfl * dx")
    p.add_argument("--adv_scheme", type=str, default="upwind",
                   choices=["upwind", "centered"],
                   help="Advection spatial scheme")
    p.add_argument("--pinn_ic_w", type=float, default=10.0)
    p.add_argument("--pinn_data_w", type=float, default=10.0)
    p.add_argument("--pinn_phys_w", type=float, default=0.1)
    p.add_argument("--pinn_n_col", type=int, default=1024)
    p.add_argument(
        "--pinn_arch",
        type=str,
        default="mlp",
        choices=["mlp", "cnn"],
        help="mlp = continuous autograd PINN; cnn = IC-conditioned grid CNN (main table)",
    )
    p.add_argument("--fno_modes", type=int, default=0, help="0 = N-dependent scaled default")
    p.add_argument("--fno_width", type=int, default=0, help="0 = N-dependent scaled default")
    p.add_argument("--pinn_hidden", type=int, default=0, help="0 = N-dependent scaled default")
    p.add_argument(
        "--out_dir",
        type=str,
        default="/home/esaha/links/scratch/neural_cafe_results/baselines",
    )
    return p.parse_args()


def build_model(name: str, args):
    cfg = scaled_config(args.N)
    if name == "pinn":
        arch = getattr(args, "pinn_arch", "mlp")
        if arch == "cnn":
            hidden = args.pinn_hidden if getattr(args, "pinn_hidden", 0) not in (0, None) else 64
            return PINNCNN(hidden=hidden)
        if getattr(args, "pinn_hidden", 0) in (0, None):
            return build_pinn(cfg)
        return PINN(hidden=args.pinn_hidden)
    if name == "pde_net":
        return PDENet(n_filters=8, hidden=64)
    if name == "fno":
        if getattr(args, "fno_modes", 0) in (0, None) and getattr(args, "fno_width", 0) in (0, None):
            return build_fno(cfg, args.N)
        from model_scaling import fno_modes_cap
        modes = fno_modes_cap(args.N, args.fno_modes or cfg.fno_modes)
        width = args.fno_width or cfg.fno_width
        layers = getattr(args, "fno_layers", 0) or cfg.fno_layers
        return FNO2d(modes=modes, width=width, n_layers=layers)
    raise ValueError(name)


def main():
    args = parse_args()
    if args.t_list is None:
        args.t_list = list(T_LIST_DEFAULT)
    configure_advection(cfl=args.adv_cfl, scheme=args.adv_scheme)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = scaled_config(args.N)
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    t_list = list(args.t_list)

    print(
        f"device={device} models={args.models} pdes={args.pdes} "
        f"N={args.N} ic={args.ic} steps={args.steps} rollout={args.rollout} "
        f"t_list={t_list} noise={args.noise} pinn_arch={args.pinn_arch} "
        f"adv_cfl={args.adv_cfl} adv_scheme={args.adv_scheme} "
        f"(scaled: NCA~{cfg.nca_channels}ch FNO w={cfg.fno_width} m={cfg.fno_modes} PINN h={cfg.pinn_hidden})",
        flush=True,
    )
    rows = []

    for model_name in args.models:
        for pde in args.pdes:
            set_seed(50)
            model = build_model(model_name, args).to(device)
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"\n===== Training {model_name} on {pde} ({n_params:,} params) =====", flush=True)

            if model_name == "pinn":
                args_pinn = argparse.Namespace(**vars(args))
                args_pinn.lr = max(args.lr, cfg.pinn_lr)
                model = train_pinn(model, args_pinn, pde, device)
                error_matrix, snapshots, t_phys_at = evaluate_pinn(
                    model, args, pde, device, t_list, args.n_seeds, args.eval_seed
                )
            else:
                args_local = argparse.Namespace(**vars(args))
                if model_name == "fno":
                    args_local.lr = min(args.lr, cfg.fno_lr)
                model = train_stepper(model, args_local, pde, device, model_name.upper())
                error_matrix, snapshots, t_phys_at = evaluate_stepper(
                    model, args, pde, device, t_list, args.n_seeds, args.eval_seed
                )

            tag = f"{model_name}_{pde}"
            noise = float(getattr(args, "noise", 0.0) or 0.0)
            if noise > 0.0:
                tag = f"{tag}_noise{int(round(noise * 100)):02d}"
            torch.save(model.state_dict(), ckpt_dir / f"{tag}_final.pt")
            save_plots(tag, out_dir, error_matrix, snapshots, t_list, t_phys_at)

            row = {
                "model": "PDE-Net" if model_name == "pde_net" else model_name.upper(),
                "pde": pde,
                "noise": noise,
                "n_params": n_params,
                "N": args.N,
                "rollout": args.rollout,
            }
            print(f"\n[{tag}] relative L2:", flush=True)
            for T in t_list:
                col = error_matrix[:, T - 1]
                row[f"T{T}_mean"] = float(col.mean())
                row[f"T{T}_std"] = float(col.std())
                print(f"Average Relative L2 Error for T = {T} is: {col.mean():.6f}", flush=True)
            rows.append(row)
            write_tables([row], out_dir, f"{tag}_results", t_list)
            write_tables(rows, out_dir, "baseline_multi_pde_results", t_list)

    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
