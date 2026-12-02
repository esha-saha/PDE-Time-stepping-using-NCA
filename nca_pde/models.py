"""
All learned time-steppers share one interface so that one trainer and one evaluator serve
every model (R1.1, R3.2, R4.3: identical closed-loop protocol for all steppers):

    z   = model.init_state(u0, generator)   # attach latent channels if any
    z'  = model(z)                          # one step
    u   = model.observe(z)                  # physical field [B,1,N,N]

The IC-conditioned baseline (formerly "PINN") is not a stepper; it maps (u0, n) -> u(n).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

STENCIL_NAMES = ["I", "dx", "dy", "lap"]


def count_params(module):
    """Trainable parameters; complex parameters count as 2 reals."""
    n = 0
    for p in module.parameters():
        if p.requires_grad:
            n += p.numel() * (2 if p.is_complex() else 1)
    return n


def circ_pad(x, p):
    return F.pad(x, (p, p, p, p), mode="circular")


# --------------------------------------------------------------------------------------
# NCA
# --------------------------------------------------------------------------------------

def base_stencils():
    sobel_x = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=torch.float32) / 8.0
    return {
        "I": torch.tensor([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=torch.float32),
        "dx": sobel_x,
        "dy": sobel_x.t().contiguous(),
        "lap": torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32),
    }


class NCA(nn.Module):
    """Gated fixed-stencil NCA (paper Sec. 3, Algorithm 1) with switches for the ablations.

    channels       C (paper: 8). C=1 -> no latent channels (R3.1 ablation)
    hidden         MLP width (paper: 128)
    stencils       subset of ["I","dx","dy","lap"]; dropping one = operator-removal retraining (R1.5, R4.4)
    gates          "learned" (paper) | "fixed" (all ones, not trained; R3.1 "no gates")
    learn_stencils False (paper) | True: 3x3 depthwise kernels initialised at the stencils and trained
    feat_norm      "none" (paper) | "fixed": each stencil output divided by a FIXED constant
                   (its RMS on training ICs), so all features have comparable scale (R4.4)
    """

    kind = "stepper"

    def __init__(self, channels=8, hidden=128, stencils=tuple(STENCIL_NAMES), gates="learned",
                 learn_stencils=False, feat_norm="none", latent_init="rand"):
        super().__init__()
        self.channels = channels
        self.stencil_names = list(stencils)
        self.S = len(self.stencil_names)
        self.latent_init = latent_init
        self.feat_norm_mode = feat_norm
        base = base_stencils()
        k = torch.stack([base[s] for s in self.stencil_names])                     # [S,3,3]
        k = k.unsqueeze(1).repeat(channels, 1, 1, 1)                              # [C*S,1,3,3]
        if learn_stencils:
            self.kernel = nn.Parameter(k)
        else:
            self.register_buffer("kernel", k)
        g = torch.ones(channels * self.S)
        if gates == "learned":
            self.gate = nn.Parameter(g)
        else:
            self.register_buffer("gate", g)
        self.gates_mode = gates
        # eval-time operator removal (R1.5/R4.4): zero a stencil's features without retraining
        self.register_buffer("gate_mask", torch.ones(channels * self.S))
        self.register_buffer("feat_scale", torch.ones(channels * self.S))
        self.fc0 = nn.Conv2d(channels * self.S, hidden, 1)
        self.fc1 = nn.Conv2d(hidden, channels, 1, bias=False)
        nn.init.zeros_(self.fc1.weight)

    # ---- state handling ----
    def init_state(self, u0, generator=None):
        B, _, H, W = u0.shape
        if self.channels == 1:
            return u0.clone()
        if self.latent_init == "zero":
            h = torch.zeros(B, self.channels - 1, H, W)
        else:
            h = 0.01 * torch.randn(B, self.channels - 1, H, W, generator=generator)
        return torch.cat([u0, h.to(u0.device, u0.dtype)], dim=1)

    @staticmethod
    def observe(z):
        return z[:, 0:1]

    # ---- forward ----
    def features(self, z):
        y = F.conv2d(circ_pad(z, 1), self.kernel, groups=self.channels)
        return y * self.feat_scale.view(1, -1, 1, 1)

    def forward(self, z):
        y = self.features(z) * (self.gate * self.gate_mask).view(1, -1, 1, 1)
        return z + self.fc1(F.relu(self.fc0(y)))

    @torch.no_grad()
    def calibrate_feat_norm(self, u0_samples, generator=None):
        """Set fixed per-stencil normalisation from training-distribution ICs (feat_norm='fixed')."""
        if self.feat_norm_mode != "fixed":
            return
        self.feat_scale.fill_(1.0)
        y = self.features(self.init_state(u0_samples, generator))               # [B, C*S, N, N]
        rms = y[:, :self.S].pow(2).mean(dim=(0, 2, 3)).sqrt()                   # channel 0, per stencil
        self.feat_scale.copy_((1.0 / (rms + 1e-8)).repeat(self.channels))

    def gate_table(self):
        """[C, S] gates and the scale-invariant importances used in the revised Sec. 4.2."""
        C, S = self.channels, self.S
        g = (self.gate * self.gate_mask).detach().view(C, S)
        w0 = self.fc0.weight.detach().view(self.fc0.out_channels, C * S)       # [hidden, C*S]
        coln = w0.norm(dim=0).view(C, S)
        return g, coln


# --------------------------------------------------------------------------------------
# PDE-Net, FNO and the IC-conditioned CNN: architectures copied from the authors'
# baselines_pinn_pdenet_fno.py so that numbers stay comparable with the submitted Table 4.
# --------------------------------------------------------------------------------------

PDENET_ORDERS = [(0, 1), (1, 0), (0, 2), (1, 1), (2, 0), (0, 3), (3, 0), (1, 2)]  # (y-order, x-order)


def _moment_matrix(k=5):
    """M with m = M @ vec(q):  m_ab = sum_ij q_ij * i^a j^b / (a! b!),  offsets i,j in -2..2."""
    r = torch.arange(k, dtype=torch.float64) - (k - 1) / 2
    V = torch.stack([r ** a / math.factorial(a) for a in range(k)])
    return torch.kron(V, V)


class PDENet(nn.Module):
    """Original baseline: u_{n+1} = u_n + MLP([u_n, q_1*u_n, ..., q_8*u_n]), 8 learnable 5x5 filters,
    1x1 MLP 9->64->64->1 (zero-initialised output) = 5,065 params. No moment constraints
    (answer to R4.3). moment_constrained=True adds the Long et al. (2018) variant: filter q_f is
    parametrised by its moment matrix, with all moments of total order <= that of its target
    derivative fixed (the target moment to 1, the others to 0) and the higher moments learnable."""
    kind = "stepper"

    def __init__(self, n_filters=8, hidden=64, moment_constrained=False, ksize=5):
        super().__init__()
        self.moment_constrained = moment_constrained
        self.ksize = ksize
        if moment_constrained:
            nf = len(PDENET_ORDERS)
            self.register_buffer("Minv", torch.linalg.inv(_moment_matrix(ksize)).float())
            m0 = torch.zeros(nf, ksize, ksize)
            fixed = torch.zeros(nf, ksize, ksize)
            for f, (a, b) in enumerate(PDENET_ORDERS):
                for i in range(ksize):
                    for j in range(ksize):
                        if i + j <= a + b:
                            fixed[f, i, j] = 1.0
                m0[f, a, b] = 1.0
            self.register_buffer("m_fixed_val", m0)
            self.register_buffer("m_fixed_mask", fixed)
            self.m_free = nn.Parameter(torch.zeros(nf, ksize, ksize))
            n_filters = nf
        else:
            self.filters = nn.Conv2d(1, n_filters, kernel_size=ksize, padding=0, bias=False)
        self.mlp = nn.Sequential(nn.Conv2d(1 + n_filters, hidden, 1), nn.ReLU(),
                                 nn.Conv2d(hidden, hidden, 1), nn.ReLU(), nn.Conv2d(hidden, 1, 1))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def get_filters(self):
        if not self.moment_constrained:
            return self.filters.weight
        nf, k = self.m_free.shape[0], self.ksize
        m = self.m_fixed_mask * self.m_fixed_val + (1 - self.m_fixed_mask) * self.m_free
        return (self.Minv @ m.view(nf, -1).T).T.reshape(nf, 1, k, k)

    def init_state(self, u0, generator=None):
        return u0.clone()

    @staticmethod
    def observe(z):
        return z

    def forward(self, u):
        feats = F.conv2d(circ_pad(u, self.ksize // 2), self.get_filters())
        return u + self.mlp(torch.cat([u, feats], dim=1))


class SpectralConv2d(nn.Module):
    """As in the authors' code: complex weights stored as real [...,2] tensors (2.36M real params total)."""

    def __init__(self, cin, cout, m1, m2):
        super().__init__()
        self.cout, self.m1, self.m2 = cout, m1, m2
        scale = 1.0 / (cin * cout)
        self.weights1 = nn.Parameter(scale * torch.rand(cin, cout, m1, m2, 2))
        self.weights2 = nn.Parameter(scale * torch.rand(cin, cout, m1, m2, 2))

    def forward(self, x):
        b, _, h, w = x.shape
        xf = torch.fft.rfft2(x)
        out = torch.zeros(b, self.cout, h, w // 2 + 1, dtype=torch.cfloat, device=x.device)
        w1, w2 = torch.view_as_complex(self.weights1), torch.view_as_complex(self.weights2)
        out[:, :, :self.m1, :self.m2] = torch.einsum("bixy,ioxy->boxy", xf[:, :, :self.m1, :self.m2], w1)
        out[:, :, -self.m1:, :self.m2] = torch.einsum("bixy,ioxy->boxy", xf[:, :, -self.m1:, :self.m2], w2)
        return torch.fft.irfft2(out, s=(h, w))


class FNO2d(nn.Module):
    """Authors' FNO stepper: lift 1->32, 4 x (spectral 12 modes + 1x1), projection 32->32->1
    zero-initialised, residual u + proj(x)."""
    kind = "stepper"

    def __init__(self, modes=12, width=32, n_layers=4):
        super().__init__()
        self.lift = nn.Conv2d(1, width, 1)
        self.specs = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(n_layers)])
        self.ws = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(n_layers)])
        self.proj = nn.Sequential(nn.Conv2d(width, width, 1), nn.GELU(), nn.Conv2d(width, 1, 1))
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def init_state(self, u0, generator=None):
        return u0.clone()

    @staticmethod
    def observe(z):
        return z

    def forward(self, u):
        x = self.lift(u)
        for spec, w in zip(self.specs, self.ws):
            x = F.gelu(spec(x) + w(x))
        return u + self.proj(x)


# --------------------------------------------------------------------------------------
# Local residual CNN (R4.3): parameter-matched (~5.1k) and receptive-field-matched (3x3) to the NCA
# --------------------------------------------------------------------------------------

class LocalResCNN(nn.Module):
    kind = "stepper"

    def __init__(self, hidden=66):
        super().__init__()
        self.c0 = nn.Conv2d(1, hidden, 3)
        self.c1 = nn.Conv2d(hidden, hidden, 1)
        self.c2 = nn.Conv2d(hidden, 1, 1)
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def init_state(self, u0, generator=None):
        return u0.clone()

    @staticmethod
    def observe(z):
        return z

    def forward(self, u):
        h = F.relu(self.c0(circ_pad(u, 1)))
        return u + self.c2(F.relu(self.c1(h)))


# --------------------------------------------------------------------------------------
# The two physics-informed baselines share the authors' PINN-CNN backbone (~208k params)
# --------------------------------------------------------------------------------------

def pinn_backbone(cin, hidden=64):
    net = nn.Sequential(
        nn.Conv2d(cin, hidden, 5, padding=2, padding_mode="circular"), nn.GELU(),
        nn.Conv2d(hidden, hidden, 5, padding=2, padding_mode="circular"), nn.GELU(),
        nn.Conv2d(hidden, hidden, 5, padding=2, padding_mode="circular"), nn.GELU(),
        nn.Conv2d(hidden, 1, 1))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


class ICConditionedCNN(nn.Module):
    """The manuscript's "PINN" (authors' PINNCNN), renamed IC-PR-CNN (R1.1, R3.2, R4.3).
    u(n) = u0 + tau * CNN([u0, tau]),  tau = n / t_max  (hard initial condition at tau = 0).
    NOTE: in the original code t_max = max(rollout, max eval horizon) = 1000, i.e. this model was
    trained on query horizons up to n = 1000 while the steppers only saw n <= 500."""
    kind = "query"

    def __init__(self, hidden=64, t_max=1000):
        super().__init__()
        self.t_max = float(t_max)
        self.net = pinn_backbone(2, hidden)

    def forward(self, u0, n):
        if not torch.is_tensor(n):
            n = torch.full((u0.shape[0],), float(n), device=u0.device)
        tau = (n.to(u0.dtype) / self.t_max).view(-1, 1, 1, 1).expand(u0.shape[0], 1, *u0.shape[2:])
        return u0 + tau * self.net(torch.cat([u0, tau], dim=1))


class PICNNStepper(nn.Module):
    """NEW time-marching physics-informed baseline (R1.1, R4.3): the same backbone used as a one-step
    map, trained with the NCA's closed-loop protocol and loss
        data + w_phys * ||u_hat^{n+1} - Phi_FD(u_hat^n)||^2   (discrete PDE residual of its own step)."""
    kind = "stepper"

    def __init__(self, hidden=64):
        super().__init__()
        self.net = pinn_backbone(1, hidden)

    def init_state(self, u0, generator=None):
        return u0.clone()

    @staticmethod
    def observe(z):
        return z

    def forward(self, u):
        return u + self.net(u)


class PINNMLP(nn.Module):
    """The ORIGINAL continuous PINN from the authors' baselines_pinn_pdenet_fno.py (class PINN):
    a tanh MLP u_theta(x, y, t, u0(x,y)) with xavier init, trained with an autograd PDE residual
    + IC loss + data loss (train_pinn_mlp). Included because the CNN "PINN" reported in the
    manuscript is not a conventional PINN (R1.1, R3.2, R4.3).
    Query interface: forward(u0, n) evaluates the MLP on the whole grid at t = n * dt."""
    kind = "query"

    def __init__(self, hidden=64, n_layers=5, L=2.0, dt=1e-3):
        super().__init__()
        layers = [nn.Linear(4, hidden), nn.Tanh()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.Tanh()]
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        self.L = L
        self.register_buffer("dt", torch.tensor(float(dt)))

    def set_pde(self, pde):
        self.L = pde.L
        self.dt.fill_(pde.dt)

    def forward_points(self, x, y, t, u0):
        return self.net(torch.stack([x, y, t, u0], dim=-1)).squeeze(-1)

    def grid(self, n, device, dtype):
        dx = self.L / n
        lin = torch.arange(n, device=device, dtype=dtype) * dx + 0.5 * dx   # cell centres, as in the original
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")                      # x varies along dim 3
        return xx, yy

    def forward(self, u0, n):
        b, _, N, _ = u0.shape
        xx, yy = self.grid(N, u0.device, u0.dtype)
        t = float(n) * float(self.dt) if not torch.is_tensor(n) else float(n.flatten()[0]) * float(self.dt)
        x = xx.reshape(1, -1).expand(b, -1).reshape(-1)
        y = yy.reshape(1, -1).expand(b, -1).reshape(-1)
        tt = torch.full_like(x, t)
        return self.forward_points(x, y, tt, u0.reshape(-1)).reshape(b, 1, N, N)


class Persistence(nn.Module):
    """u_hat(n) = u0. Makes the error levels interpretable (R3.3)."""
    kind = "stepper"

    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def init_state(self, u0, generator=None):
        return u0.clone()

    @staticmethod
    def observe(z):
        return z

    def forward(self, u):
        return u


# --------------------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------------------

# NCA ablation variants (R3.1 component ablation, R1.5/R4.4 operator removal)
NCA_VARIANTS = {
    "nca": {},
    "nca_nogate": {"gates": "fixed"},
    "nca_learnstencil": {"learn_stencils": True},
    "nca_c1": {"channels": 1},
    "nca_featnorm": {"feat_norm": "fixed"},
    "nca_no_I": {"stencils": ("dx", "dy", "lap")},
    "nca_no_dx": {"stencils": ("I", "dy", "lap")},
    "nca_no_dy": {"stencils": ("I", "dx", "lap")},
    "nca_no_lap": {"stencils": ("I", "dx", "dy")},
    "nca_c64": {"channels": 64},            # par-matched NCA of the old Table 7 (~61.9k)
}

# per-model defaults from Table 3 of the manuscript
# NOTE: in the authors' baseline script FNO used lr = min(args.lr, cfg.fno_lr) <= 1e-4 and the PINN
# used max(args.lr, cfg.pinn_lr); Table 3 states FNO 5e-4 and PINN 1e-3. Check model_scaling.py and
# set these to what the submitted runs actually used.
DEFAULT_LR = {"nca": 1e-4, "pdenet": 1e-4, "pdenet_moment": 1e-4, "fno": 1e-4, "rescnn": 1e-4,
              "picnn": 1e-4, "icprcnn": 1e-3, "pinn_mlp": 1e-3, "persistence": 0.0}

# extra loss term (l1 on gates) only exists for models with learned gates
L1_GATES = 1e-4


def build_model(name, **overrides):
    if name.startswith("nca"):
        kw = dict(NCA_VARIANTS[name])
        kw.update(overrides)
        return NCA(**kw)
    if name == "pdenet":
        return PDENet(moment_constrained=False)
    if name == "pdenet_moment":
        return PDENet(moment_constrained=True)
    if name == "fno":
        return FNO2d()
    if name == "rescnn":
        return LocalResCNN()
    if name == "picnn":
        return PICNNStepper()
    if name == "icprcnn":
        return ICConditionedCNN()
    if name == "pinn_mlp":
        return PINNMLP()
    if name == "persistence":
        return Persistence()
    raise ValueError(name)


def lr_for(name):
    return DEFAULT_LR["nca"] if name.startswith("nca") else DEFAULT_LR[name]
