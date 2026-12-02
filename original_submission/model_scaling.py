"""
Grid-size-dependent model capacity and fair training settings.

Goal: NCA, FNO, and PINN have comparable parameter counts (~40--85k for
N in {32, 64, 128}) and matched training budgets (steps / rollout / LR).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ScaledConfig:
  N: int
  nca_channels: int
  nca_hidden: int
  fno_modes: int
  fno_width: int
  fno_layers: int
  pinn_hidden: int
  pde_net_filters: int = 64
  pde_net_hidden: int = 208
  nca_lr: float = 1e-4
  fno_lr: float = 5e-4
  pinn_lr: float = 1e-3
  pde_net_lr: float = 1e-4
  steps: int = 10000
  rollout_nca: int = 500
  rollout_fno: int = 500
  rollout_pinn: int = 1000
  rollout_pde_net: int = 500


# Hand-tuned so param counts agree within ~1.3x at each N (see model_scaling self-test).
# PDE-Net fair sizes: n_filters/hidden ≈ 59k params (matches NCA/FNO/PINN band).
_SCALED: dict[int, ScaledConfig] = {
  32: ScaledConfig(
    N=32,
    nca_channels=64,
    nca_hidden=128,
    fno_modes=8,
    fno_width=7,
    fno_layers=4,
    pinn_hidden=32,
    pde_net_filters=48,
    pde_net_hidden=192,
  ),
  64: ScaledConfig(
    N=64,
    nca_channels=64,
    nca_hidden=192,
    fno_modes=8,
    fno_width=8,
    fno_layers=4,
    pinn_hidden=32,
    pde_net_filters=64,
    pde_net_hidden=208,
  ),
  128: ScaledConfig(
    N=128,
    nca_channels=64,
    nca_hidden=256,
    fno_modes=10,
    fno_width=7,
    fno_layers=4,
    pinn_hidden=40,
    pde_net_filters=64,
    pde_net_hidden=256,
  ),
}


def scaled_config(N: int) -> ScaledConfig:
  """Return capacity-matched settings for grid size N."""
  if N in _SCALED:
    return _SCALED[N]
  # Interpolate between nearest tabulated N
  keys = sorted(_SCALED)
  if N < keys[0]:
    return _SCALED[keys[0]]
  if N > keys[-1]:
    return _SCALED[keys[-1]]
  for lo, hi in zip(keys, keys[1:]):
    if lo <= N <= hi:
      # Use closer bucket
      return _SCALED[lo if (N - lo) <= (hi - N) else hi]
  return _SCALED[64]


def fno_modes_cap(N: int, modes: int) -> int:
  return max(1, min(modes, N // 2 - 1))


def channel_ablation_pair(N: int) -> tuple[int, int]:
  """Low / high channel count for NCA ablation at this N."""
  cfg = scaled_config(N)
  low = max(16, (cfg.nca_channels * 3) // 4)
  return low, cfg.nca_channels


def count_params(model) -> int:
  return sum(p.numel() for p in model.parameters() if p.requires_grad)


def apply_ablation_training(args, model: str) -> ScaledConfig:
  """Set LR, rollout, and capacity defaults from grid size N."""
  cfg = scaled_config(args.N)
  if getattr(args, "steps", 0) in (0, None):
    args.steps = cfg.steps
  rollout = getattr(args, "rollout", 0)
  if rollout in (0, None):
    if model == "pinn":
      args.rollout = cfg.rollout_pinn
    elif model == "fno":
      args.rollout = cfg.rollout_fno
    elif model in ("pde_net", "pdenet"):
      args.rollout = cfg.rollout_pde_net
    else:
      args.rollout = cfg.rollout_nca
  lr = getattr(args, "lr", 0.0)
  if lr in (0, None, 0.0):
    if model == "pinn":
      args.lr = cfg.pinn_lr
    elif model == "fno":
      args.lr = cfg.fno_lr
    elif model in ("pde_net", "pdenet"):
      args.lr = cfg.pde_net_lr
    else:
      args.lr = cfg.nca_lr
  if model == "nca":
    if getattr(args, "channels", 0) in (0, None):
      args.channels = cfg.nca_channels
    if getattr(args, "hidden", 0) in (0, None):
      args.hidden = cfg.nca_hidden
  if model in ("pde_net", "pdenet"):
    if getattr(args, "pde_net_filters", 0) in (0, None):
      args.pde_net_filters = cfg.pde_net_filters
    if getattr(args, "pde_net_hidden", 0) in (0, None):
      args.pde_net_hidden = cfg.pde_net_hidden
  return cfg


def apply_nca_scaling(args) -> ScaledConfig:
  """Scale NCA channels/hidden for run_nca_multi_pde when not set explicitly."""
  cfg = scaled_config(args.N)
  if getattr(args, "channels", 0) in (0, None):
    args.channels = cfg.nca_channels
  if getattr(args, "hidden", 0) in (0, None):
    args.hidden = cfg.nca_hidden
  return cfg


def build_fno(cfg: ScaledConfig, N: int):
  from baselines_pinn_pdenet_fno import FNO2d

  modes = fno_modes_cap(N, cfg.fno_modes)
  return FNO2d(modes=modes, width=cfg.fno_width, n_layers=cfg.fno_layers)


def build_pinn(cfg: ScaledConfig):
  from baselines_pinn_pdenet_fno import PINN

  return PINN(hidden=cfg.pinn_hidden)


def build_pde_net(cfg: ScaledConfig, n_filters: int = 0, hidden: int = 0):
  from baselines_pinn_pdenet_fno import PDENet

  nf = n_filters if n_filters else cfg.pde_net_filters
  h = hidden if hidden else cfg.pde_net_hidden
  return PDENet(n_filters=nf, hidden=h)


def param_summary(N: int) -> dict[str, int]:
  """Return parameter counts for the model families at grid N."""
  from run_ablations import NCA

  cfg = scaled_config(N)
  return {
    "NCA": count_params(NCA(cfg.nca_channels, hidden=cfg.nca_hidden, kernel_size=3)),
    "FNO": count_params(build_fno(cfg, N)),
    "PINN": count_params(build_pinn(cfg)),
    "PDE-Net": count_params(build_pde_net(cfg)),
  }


if __name__ == "__main__":
  for N in (32, 64, 128):
    cfg = scaled_config(N)
    ps = param_summary(N)
    print(
      f"N={N}: NCA ch={cfg.nca_channels} h={cfg.nca_hidden} ({ps['NCA']:,}) | "
      f"FNO m={fno_modes_cap(N, cfg.fno_modes)} w={cfg.fno_width} ({ps['FNO']:,}) | "
      f"PINN h={cfg.pinn_hidden} ({ps['PINN']:,}) | "
      f"PDE-Net nf={cfg.pde_net_filters} h={cfg.pde_net_hidden} ({ps['PDE-Net']:,})"
    )
