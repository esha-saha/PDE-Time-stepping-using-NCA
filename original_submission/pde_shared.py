"""Shared PDE oracle, IC seeding, and utilities for NCA + baseline scripts."""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn.functional as F

PDE_CHOICES = ["heat", "advection", "burgers", "allen_cahn", "fisher"]
T_LIST_DEFAULT = [100, 200, 600, 800, 1000]

# Advection oracle knobs (old successful runs used small CFL + centered).
_ADV = {"cfl": 0.5, "scheme": "upwind"}


def configure_advection(cfl: float = 0.5, scheme: str = "upwind") -> None:
    if scheme not in ("upwind", "centered"):
        raise ValueError(f"unknown advection scheme: {scheme}")
    _ADV["cfl"] = float(cfl)
    _ADV["scheme"] = scheme


def set_seed(seed_val: int = 50) -> None:
    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_val)


def add_observation_noise(u: torch.Tensor, noise: float) -> torch.Tensor:
    """Additive Gaussian noise scaled by field std: u + noise * std(u) * ε.

    ``noise`` is a relative fraction (e.g. 0.02 = 2%). Returns ``u`` unchanged
    when ``noise <= 0``. Used only on training oracle targets; evaluation stays clean.
    """
    if noise is None or float(noise) <= 0.0:
        return u
    # Per-sample std over spatial dims (and channel if present)
    dims = tuple(range(1, u.ndim))
    scale = u.std(dim=dims, keepdim=True).clamp_min(1e-8)
    return u + float(noise) * scale * torch.randn_like(u)


def get_dt(pde: str, dx: float, u=None) -> float:
    if pde == "heat":
        return 0.2 * dx**2
    if pde == "advection":
        return _ADV["cfl"] * dx
    if pde == "burgers":
        nu = 0.1
        umax = u.abs().max().item() if u is not None else 1.0
        return min(0.4 * dx / (umax + 1e-6), 0.2 * dx**2 / nu)
    if pde == "allen_cahn":
        eps = 1e-3
        return min(0.2 * dx**2 / eps, 1e-3)
    if pde == "fisher":
        return min(0.2 * dx**2, 0.5)
    raise ValueError(pde)


def laplace(u, dx):
    return (
        -4 * u
        + torch.roll(u, 1, 2)
        + torch.roll(u, -1, 2)
        + torch.roll(u, 1, 3)
        + torch.roll(u, -1, 3)
    ) / (dx**2)


def grad_x(u, dx):
    """Centered difference (kept for PINN/spectral use elsewhere)."""
    return (torch.roll(u, -1, 2) - torch.roll(u, 1, 2)) / (2 * dx)


def grad_x_upwind(u, dx, c: float = 1.0):
    """First-order upwind spatial derivative for constant-speed advection.

    Centered FTCS advection is unconditionally unstable and overflows float32
    by ~T=500 with dt=0.5*dx. Upwind with CFL<=1 stays bounded.
    """
    if c >= 0:
        return (u - torch.roll(u, 1, dims=2)) / dx
    return (torch.roll(u, -1, dims=2) - u) / dx


def burgers_flux(u, dx):
    ux_backward = (u - torch.roll(u, 1, 3)) / dx
    ux_forward = (torch.roll(u, -1, 3) - u) / dx
    return torch.where(u > 0, u * ux_backward, u * ux_forward)


def pde_step(u, pde: str, dx: float):
    dt = get_dt(pde, dx, u)
    if pde == "heat":
        return u + dt * laplace(u, dx)
    if pde == "advection":
        if _ADV["scheme"] == "centered":
            return u - dt * grad_x(u, dx)
        return u - dt * grad_x_upwind(u, dx, c=1.0)
    if pde == "burgers":
        return u - dt * burgers_flux(u, dx) + 0.1 * dt * laplace(u, dx)
    if pde == "allen_cahn":
        return u + dt * (1e-3 * laplace(u, dx) + 5 * u - 5 * u**3)
    if pde == "fisher":
        return u + dt * (laplace(u, dx) + u * (1 - u))
    raise ValueError(pde)


def rollout_oracle(u0, pde: str, dx: float, n_steps: int):
    """Evolve scalar field u0 for n_steps oracle steps."""
    u = u0.clone()
    for _ in range(n_steps):
        u = pde_step(u, pde, dx)
    return u


def seed_nca(batch, size, channels, ic: int, device: str):
    """Full NCA state (visible + hidden channels). Matches neural_cafe.py."""
    x = torch.zeros(batch, channels, size, size, device=device)
    if ic == 1:
        u = torch.clamp(torch.randn(batch, 1, size, size, device=device), -1, 1)
        x[:, 0:1] = u
    elif ic == 2:
        grid = torch.linspace(-1, 1, size, device=device)
        X, Y = torch.meshgrid(grid, grid, indexing="ij")
        for b in range(batch):
            u = torch.zeros(size, size, device=device)
            for _ in range(random.randint(5, 6)):
                cx = np.random.uniform(-0.9, 0.1)
                cy = np.random.uniform(-0.7, 0.7)
                sigma = np.random.uniform(0.05, 0.15)
                u += torch.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * sigma**2))
            u = (u - u.min()) / (u.max() - u.min() + 1e-6)
            x[b, 0] = u
    elif ic == 3:
        x[:, 0:1] = torch.sign(torch.randn(batch, 1, size, size, device=device))
    else:
        # IC=4: smooth random field (heat_64_IC4-2 / test1.png)
        u = torch.randn(batch, 1, size, size, device=device)
        u = F.avg_pool2d(u, 5, stride=1, padding=2)
        u = u / (u.std(dim=(-1, -2), keepdim=True) + 1e-6)
        x[:, 0:1] = u
    x[:, 1:] = 0.01 * torch.randn_like(x[:, 1:])
    return x


def seed_ic(batch, size, ic: int, device: str, channels: int = 8):
    """Scalar IC u0 — same distribution as NCA channel 0."""
    return seed_nca(batch, size, channels, ic, device)[:, 0:1].clone()


def step_to_t_norm(step: int, t_max_step: int) -> float:
    """Map discrete oracle step index → normalized time in [-1, 1]."""
    return 2.0 * step / t_max_step - 1.0
