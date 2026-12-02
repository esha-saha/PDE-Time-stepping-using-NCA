#!/usr/bin/env python
"""NCA on advection with the LAX-WENDROFF scheme (stable for CFL <= 1), with optional training noise.
(Recreated for round 2; same configuration as the run reported in the manuscript.)

Lax-Wendroff update (c = 1, nu = CFL = dt/dx, x = last dim, periodic):
  u[i] <- u[i] - nu/2 (u[i+1] - u[i-1]) + nu^2/2 (u[i+1] - 2 u[i] + u[i-1])

Configuration (defaults below):
  N=64, L=2.0, 16 channels, hidden width 64, IC4 (5x5 box-averaged Gaussian noise, unit std per
  sample), advection u_t + c u_x = 0 with c=1, Lax-Wendroff scheme, dt = CFL*dx (CFL 0.05),
  fc1 zero-initialised, no alive mask, curriculum rollout 32 + step//25 capped at 200,
  one-step BPTT (detach every step), Adam lr 1e-3, batch 4, l1 gate penalty 1e-4, 5000 steps,
  evaluation on 50 clean test initial conditions at T = 100, 200, 600, 800, 1000
  (use scripts/eval_advection_lw.py for the shared 200 test ICs).

Noise: the training TARGETS are u + sigma * std(u) * eps, eps ~ N(0,1), from a generator seeded by
sigma. The FD state used to advance the reference and all evaluation are clean.

  python scripts/advection_laxwendroff.py --sigma 0 --seed 0 --out results_adv_lw
  python scripts/advection_laxwendroff.py --sigma 0 --seed 1 --out results_adv_lw
  python scripts/advection_laxwendroff.py --sigma 0 --seed 2 --out results_adv_lw
Output files carry the seed in their name (seed 42, the default, keeps the original names).
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--sigma", type=float, default=0.0)
ap.add_argument("--steps", type=int, default=5000)
ap.add_argument("--N", type=int, default=64)
ap.add_argument("--L", type=float, default=2.0)
ap.add_argument("--chan", type=int, default=16)
ap.add_argument("--hidden", type=int, default=64)
ap.add_argument("--cfl", type=float, default=0.05)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--n_test", type=int, default=50)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default="results_adv_lw")
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
N, L, C = a.N, a.L, a.chan
dx = L / N
dt = a.cfl * dx
T_LIST = [100, 200, 600, 800, 1000]


def pde_step(u):
    """Advection u_t + u_x = 0, Lax-Wendroff in x (last dim), periodic."""
    up, um = torch.roll(u, -1, 3), torch.roll(u, 1, 3)
    nu = dt / dx
    return u - 0.5 * nu * (up - um) + 0.5 * nu ** 2 * (up - 2 * u + um)


def ic4(batch, gen):
    xi = torch.randn(batch, 1, N, N, generator=gen)
    u = F.avg_pool2d(xi, 5, stride=1, padding=2)
    u = u / (u.std(dim=(2, 3), keepdim=True) + 1e-6)
    return u.to(dev)


class NCA(nn.Module):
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
        nn.init.zeros_(self.fc1.weight)

    def forward(self, x):
        y = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="circular"), self.kernel, groups=self.ch)
        y = y * self.gate.view(1, -1, 1, 1)
        return x + self.fc1(F.relu(self.fc0(y)))


def state(u):
    x = torch.zeros(u.shape[0], C, N, N, device=dev)
    x[:, :1] = u
    x[:, 1:] = 0.01 * torch.randn_like(x[:, 1:])
    return x


model = NCA(C, a.hidden).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=a.lr)
g_train = torch.Generator().manual_seed(a.seed)
g_noise = torch.Generator(device=dev).manual_seed(1000 + int(round(1000 * a.sigma)))
os.makedirs(a.out, exist_ok=True)
tag = f"lw_cfl{a.cfl:g}_sigma{a.sigma:g}" + ("" if a.seed == 42 else f"_seed{a.seed}")
log = open(os.path.join(a.out, f"log_{tag}.txt"), "w")
cfg = dict(vars(a), dx=dx, dt=dt, scheme="laxwendroff", device=dev)
print(json.dumps(cfg), file=log, flush=True)
print(cfg)

t0 = time.time()
for step in range(a.steps):
    u = ic4(a.batch, g_train)
    x = state(u)
    rollout = min(32 + step // 25, 200)
    loss = 0.0
    for _ in range(rollout):
        x = model(x)
        u = pde_step(u)
        tgt = u
        if a.sigma > 0:
            eps = torch.randn(u.shape, generator=g_noise, device=dev)
            tgt = u + a.sigma * u.std(dim=(2, 3), keepdim=True) * eps
        loss = loss + F.mse_loss(x[:, :1], tgt)
        x = x.detach()
    loss = loss / rollout + 1e-4 * model.gate.abs().sum()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 500 == 0:
        msg = f"Step {step}, Loss {loss.item():.6f} (rollout={rollout}), {time.time() - t0:.0f}s"
        print(msg); print(msg, file=log, flush=True)

# quick check on 50 clean test ICs (fixed seed); the paper numbers come from eval_advection_lw.py
model.eval()
g_test = torch.Generator().manual_seed(20261103)
torch.manual_seed(7)
errs = {T: [] for T in T_LIST}
with torch.no_grad():
    u0 = ic4(a.n_test, g_test)
    u, x = u0.clone(), state(u0)
    for n in range(1, max(T_LIST) + 1):
        u = pde_step(u)
        x = model(x)
        if n in errs:
            d = (x[:, :1] - u).flatten(1).norm(dim=1) / u.flatten(1).norm(dim=1)
            errs[n] = d.cpu().numpy()
res = {T: (float(np.mean(v)), float(np.std(v))) for T, v in errs.items()}
lines = [f"T={T}: {m:.6f} +- {s:.6f}" for T, (m, s) in res.items()]
print("\n".join(lines)); print("\n".join(lines), file=log, flush=True)
with open(os.path.join(a.out, f"results_{tag}.json"), "w") as f:
    json.dump({"config": cfg, "rel_l2": {str(k): v for k, v in res.items()}}, f, indent=1)
torch.save(model.state_dict(), os.path.join(a.out, f"nca_{tag}.pt"))
print(f"done in {time.time() - t0:.0f}s"); print(f"done in {time.time() - t0:.0f}s", file=log)
