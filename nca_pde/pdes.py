"""
Finite-difference reference solvers, initial conditions and exact / converged references.

Conventions (shared by every model, so all tables come from one pipeline):
  * state tensors are [B, 1, H, W]; dim 2 = y (rows), dim 3 = x (columns)
  * periodic domain [0, L)^2 with L = 2, N = 64 -> dx = 1/32, x_i = i*dx
  * "x-derivative" acts along dim 3 (same axis as the NCA Sobel-x stencil)

Every PDE uses a FIXED time step (dt is a property of the PDE and grid, never of the
batch), which removes the batch-dependent |u|_max issue raised by Reviewer 4 (R4.5).
For Burgers we check the advective CFL at every step and count violations instead.
"""
import math
import os
import torch
import torch.nn.functional as F

L_DOMAIN = 2.0

# --------------------------------------------------------------------------------------
# Finite-difference operators (periodic)
# --------------------------------------------------------------------------------------

def lap5(u, dx):
    """5-point Laplacian / dx^2."""
    return (torch.roll(u, 1, 2) + torch.roll(u, -1, 2) + torch.roll(u, 1, 3)
            + torch.roll(u, -1, 3) - 4.0 * u) / dx ** 2


def dminus(u, dx, dim):
    """Backward difference (u_i - u_{i-1}) / dx."""
    return (u - torch.roll(u, 1, dim)) / dx


def dplus(u, dx, dim):
    """Forward difference (u_{i+1} - u_i) / dx."""
    return (torch.roll(u, -1, dim) - u) / dx


def upwind_transport(a, u, dx, dim):
    """First-order upwind approximation of a * du/d(dim) for a sign-changing velocity a.
    a>0 -> backward difference, a<0 -> forward difference."""
    return torch.clamp(a, min=0) * dminus(u, dx, dim) + torch.clamp(a, max=0) * dplus(u, dx, dim)


# --------------------------------------------------------------------------------------
# PDE definitions
# --------------------------------------------------------------------------------------

class PDE:
    """A PDE with a fixed explicit Euler finite-difference step on an N x N periodic grid."""

    name = "base"
    max_deriv_order = 2

    def __init__(self, N=64, L=L_DOMAIN, **params):
        self.N = N
        self.L = L
        self.dx = L / N
        self.params = params
        self.dt = self.compute_dt()
        self._viol = 0  # steps on which a stability bound was broken (device tensor; no sync per step)

    @property
    def cfl_violations(self):
        return int(self._viol)

    @cfl_violations.setter
    def cfl_violations(self, v):
        self._viol = v

    # subclasses implement
    def compute_dt(self):
        raise NotImplementedError

    def rhs(self, u):
        raise NotImplementedError

    def step(self, u):
        return u + self.dt * self.rhs(u)

    def describe(self):
        return {"pde": self.name, "N": self.N, "L": self.L, "dx": self.dx, "dt": self.dt, **self.params}

    def with_grid(self, N):
        """Same PDE on another grid (dt recomputed from that grid's stability limit)."""
        return type(self)(N=N, L=self.L, **self.params)


class Heat(PDE):
    name = "heat"

    def __init__(self, N=64, L=L_DOMAIN, alpha=1.0):
        super().__init__(N, L, alpha=alpha)

    def compute_dt(self):
        return 0.2 * self.dx ** 2 / self.params["alpha"]

    def rhs(self, u):
        return self.params["alpha"] * lap5(u, self.dx)


class Burgers(PDE):
    """u_t + u u_x = nu * Laplacian(u).

    NOTE (R4.5): the authors' code uses the 2D 5-point Laplacian for the viscous term, so Eq. (2)
    of the manuscript should read  u_t + u u_x = nu * nabla^2 u.  u u_x is sign-dependent upwind
    along x (neural_cafe.py burgers_flux), reproduced by `upwind="signed"` (default). The older
    notebook used a backward difference everywhere (`upwind="backward"`).
    dt: with nu = 0.1, dx = 1/32 the diffusive limit 1.95e-3 is binding whenever |u|max < 6.4;
    max|u0| over the IC4 test set is 4.9 and |u| decays, so dt is constant (no batch dependence).
    """
    name = "burgers"

    def __init__(self, N=64, L=L_DOMAIN, nu=0.1, upwind="signed", umax_design=6.0):
        super().__init__(N, L, nu=nu, upwind=upwind, umax_design=umax_design)

    def compute_dt(self):
        dx, nu = self.dx, self.params["nu"]
        # Fixed dt: diffusive limit, also advectively stable for |u| <= umax_design
        return min(0.2 * dx ** 2 / nu, 0.4 * dx / self.params["umax_design"])

    def rhs(self, u):
        dx = self.dx
        if self.params["upwind"] == "signed":
            adv = upwind_transport(u, u, dx, 3)
        else:  # original notebook: backward difference regardless of sign
            adv = u * dminus(u, dx, 3)
        return -adv + self.params["nu"] * lap5(u, dx)

    def step(self, u):
        umax = u.detach().abs().amax()
        self._viol = self._viol + (umax * self.dt / self.dx > 0.4 + 1e-9).int()
        return u + self.dt * self.rhs(u)


class Burgers2D(PDE):
    """Genuinely 2D viscous Burgers (R1.7, R3.5, R4.9): u_t + u (u_x + u_y) = nu * nabla^2 u."""
    name = "burgers2d"

    def __init__(self, N=64, L=L_DOMAIN, nu=0.1, umax_design=6.0):
        super().__init__(N, L, nu=nu, umax_design=umax_design)

    def compute_dt(self):
        dx, nu = self.dx, self.params["nu"]
        return min(0.2 * dx ** 2 / nu, 0.2 * dx / self.params["umax_design"])

    def rhs(self, u):
        dx = self.dx
        adv = upwind_transport(u, u, dx, 3) + upwind_transport(u, u, dx, 2)
        return -adv + self.params["nu"] * lap5(u, dx)

    def step(self, u):
        umax = u.detach().abs().amax()
        self._viol = self._viol + (2 * umax * self.dt / self.dx > 0.4 + 1e-9).int()
        return u + self.dt * self.rhs(u)


class Fisher(PDE):
    """u_t = D nabla^2 u + r u (1 - u). Requires u0 in [0, 1] (R4.9); see make_ic."""
    name = "fisher"

    def __init__(self, N=64, L=L_DOMAIN, D=1.0, r=1.0):
        super().__init__(N, L, D=D, r=r)

    def compute_dt(self):
        return min(0.2 * self.dx ** 2 / self.params["D"], 0.5 / self.params["r"])

    def rhs(self, u):
        return self.params["D"] * lap5(u, self.dx) + self.params["r"] * u * (1 - u)


class AllenCahn(PDE):
    """u_t = eps nabla^2 u + s (u - u^3).

    The authors' code (baselines_pinn_pdenet_fno.py, neural_cafe.py) uses s = 5, i.e.
    u_t = 1e-3 nabla^2 u + 5u - 5u^3. Eq. (4) and Table 2 of the manuscript say u - u^3 and must
    be corrected. Default s = 5 reproduces the submitted experiments.
    """
    name = "allen_cahn"

    def __init__(self, N=64, L=L_DOMAIN, eps=1e-3, scale=5.0):
        super().__init__(N, L, eps=eps, scale=scale)

    def compute_dt(self):
        return min(0.2 * self.dx ** 2 / self.params["eps"], 1e-3)

    def rhs(self, u):
        s = self.params["scale"]
        return self.params["eps"] * lap5(u, self.dx) + s * (u - u ** 3)


class Advection(PDE):
    """u_t + c u_x = 0, first-order upwind, CFL 0.5 (as in the notebooks)."""
    name = "advection"
    max_deriv_order = 1

    def __init__(self, N=64, L=L_DOMAIN, c=1.0):
        super().__init__(N, L, c=c)

    def compute_dt(self):
        return 0.5 * self.dx / abs(self.params["c"])

    def rhs(self, u):
        c = self.params["c"]
        d = dminus(u, self.dx, 3) if c > 0 else dplus(u, self.dx, 3)
        return -c * d


class Advection2D(PDE):
    """Genuinely 2D advection u_t + cx u_x + cy u_y = 0 (oblique transport)."""
    name = "advection2d"
    max_deriv_order = 1

    def __init__(self, N=64, L=L_DOMAIN, cx=1.0, cy=0.5):
        super().__init__(N, L, cx=cx, cy=cy)

    def compute_dt(self):
        return 0.5 * self.dx / (abs(self.params["cx"]) + abs(self.params["cy"]))

    def rhs(self, u):
        cx, cy = self.params["cx"], self.params["cy"]
        ux = dminus(u, self.dx, 3) if cx > 0 else dplus(u, self.dx, 3)
        uy = dminus(u, self.dx, 2) if cy > 0 else dplus(u, self.dx, 2)
        return -(cx * ux + cy * uy)


PDE_REGISTRY = {
    "heat": Heat,
    "burgers": Burgers,
    "burgers2d": Burgers2D,
    "fisher": Fisher,
    "allen_cahn": AllenCahn,
    "advection": Advection,
    "advection2d": Advection2D,
}


def make_pde(name, N=64, ac_scale=5.0, burgers_upwind="signed"):
    if name == "allen_cahn":
        return AllenCahn(N=N, scale=ac_scale)
    if name == "burgers":
        return Burgers(N=N, upwind=burgers_upwind)
    return PDE_REGISTRY[name](N=N)


# --------------------------------------------------------------------------------------
# Initial conditions
# --------------------------------------------------------------------------------------

# Default IC family per PDE. Fisher-KPP needs u0 in [0,1] (R4.9).
DEFAULT_IC = {
    "heat": "ic4",
    "burgers": "ic4",
    "burgers2d": "ic4",
    "fisher": "ic4_unit",
    "allen_cahn": "ic4",
    "advection": "ic4",
    "advection2d": "ic4",
}


def ic4(batch, N, generator, device="cpu"):
    """Paper IC (identical to the authors' seed_ic, ic=4): 5x5 box-average of N(0,1) noise with
    zero padding (avg_pool2d(5, stride 1, padding 2)), divided by its std (per sample).
    Range on 200 samples is about [-4.9, 4.6]."""
    xi = torch.randn(batch, 1, N, N, generator=generator)
    u = F.avg_pool2d(xi, 5, stride=1, padding=2)
    u = u / (u.std(dim=(2, 3), keepdim=True) + 1e-6)
    return u.to(device)


def make_ic(kind, batch, N, generator, device="cpu"):
    if kind == "ic4":
        return ic4(batch, N, generator, device)
    if kind == "ic4_unit":
        # Same smooth field, mapped per sample into [0.05, 0.95] by min-max rescaling.
        # Keeps Fisher-KPP inside its invariant interval [0, 1].
        u = ic4(batch, N, generator, device)
        lo = u.amin(dim=(2, 3), keepdim=True)
        hi = u.amax(dim=(2, 3), keepdim=True)
        return 0.05 + 0.9 * (u - lo) / (hi - lo + 1e-12)
    raise ValueError(kind)


def test_ics(pde_name, n_ics=200, N=64, ic_kind=None, seed=20261027, cache_dir=None):
    """The FIXED held-out test set used by every model and every table (R1.2, R3.3, R4.6).
    Generated from a dedicated seed that no training run uses, cached to disk."""
    ic_kind = ic_kind or DEFAULT_IC[pde_name]
    path = None
    if cache_dir is not None:
        import os
        os.makedirs(cache_dir, exist_ok=True)
        path = os.path.join(cache_dir, f"test_ics_{ic_kind}_N{N}_n{n_ics}_s{seed}.pt")
        if os.path.exists(path):
            return torch.load(path)
    g = torch.Generator().manual_seed(seed)
    u0 = make_ic(ic_kind, n_ics, N, g)
    if path is not None:  # atomic write: many runs may create the cache at the same time
        tmp = f"{path}.{os.getpid()}.tmp"
        torch.save(u0, tmp)
        os.replace(tmp, path)
    return u0


# --------------------------------------------------------------------------------------
# Rollouts and references
# --------------------------------------------------------------------------------------

@torch.no_grad()
def fd_rollout(pde, u0, n_steps, save_every=1):
    """Reference trajectory [n_saved+1, B, 1, N, N] including u0, saved every `save_every` steps."""
    u = u0.clone()
    out = [u.clone()]
    for n in range(1, n_steps + 1):
        u = pde.step(u)
        if n % save_every == 0:
            out.append(u.clone())
    return torch.stack(out)


def _wavenumbers(N, L, device):
    k = 2 * math.pi * torch.fft.fftfreq(N, d=L / N).to(device)
    ky, kx = torch.meshgrid(k, k, indexing="ij")
    return kx, ky


@torch.no_grad()
def exact_solution(pde, u0, t):
    """Exact solution of the continuous PDE for the linear problems (R4.2), with u0 taken as
    the trigonometric interpolant of the grid data. Returns None for nonlinear PDEs."""
    N, L = u0.shape[-1], pde.L
    kx, ky = _wavenumbers(N, L, u0.device)
    uh = torch.fft.fft2(u0.double())
    if pde.name == "heat":
        fac = torch.exp(-pde.params["alpha"] * (kx ** 2 + ky ** 2) * t)
    elif pde.name == "advection":
        fac = torch.exp(-1j * kx * pde.params["c"] * t)
    elif pde.name == "advection2d":
        fac = torch.exp(-1j * (kx * pde.params["cx"] + ky * pde.params["cy"]) * t)
    else:
        return None
    return torch.fft.ifft2(uh * fac).real.to(u0.dtype)


@torch.no_grad()
def fourier_upsample(u, factor):
    """Spectral (trigonometric) interpolation of periodic data onto a factor-times finer grid."""
    B, C, N, _ = u.shape
    M = N * factor
    uh = torch.fft.fftshift(torch.fft.fft2(u.double()), dim=(-2, -1))
    pad = (M - N) // 2
    big = torch.zeros(B, C, M, M, dtype=uh.dtype, device=uh.device)
    big[..., pad:pad + N, pad:pad + N] = uh
    out = torch.fft.ifft2(torch.fft.ifftshift(big, dim=(-2, -1))).real * factor ** 2
    return out.to(u.dtype)


@torch.no_grad()
def fine_grid_reference(pde, u0, horizons, factor=4, chunk=50):
    """Converged reference for nonlinear PDEs (R3.5, R4.2): same scheme on an N*factor grid
    (with its own, smaller stable dt), sampled at the coarse grid points at the physical
    times t = n * dt_coarse for n in `horizons`. Returns {n: [B,1,N,N]}."""
    fine = pde.with_grid(pde.N * factor)
    # refine time as well as space (explicit Euler is first order in time): dt_f <= dt / factor^2
    fine.dt = min(fine.dt, pde.dt / factor ** 2)
    t_targets = {n: n * pde.dt for n in horizons}
    out = {}
    for s in range(0, u0.shape[0], chunk):
        uf = fourier_upsample(u0[s:s + chunk], factor)
        t = 0.0
        for n in sorted(t_targets):
            target = t_targets[n]
            while t + fine.dt <= target + 1e-12:
                uf = fine.step(uf)
                t += fine.dt
            rem = target - t
            u_at = uf + rem * fine.rhs(uf) if rem > 1e-14 else uf  # partial Euler step to hit t exactly
            out.setdefault(n, []).append(u_at[:, :, ::factor, ::factor].clone())
    return {n: torch.cat(v) for n, v in out.items()}, fine.describe()
