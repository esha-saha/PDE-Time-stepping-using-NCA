"""
Evaluation on the FIXED test-IC set, closed loop, out to n_max steps (default 2000 = 4x the
training rollout). Every model and every table uses this function (R1.2, R3.3, R4.6).

Per run we store per-IC, per-step arrays so that medians, quantiles, failure counts and paired
comparisons can be computed afterwards without re-running anything (R1.3, R3.6, R4.7).
"""
import numpy as np
import torch

HORIZONS = [100, 200, 500, 600, 800, 1000, 1500, 2000]
FAIL_REL = 1.0          # a rollout "fails" at n if rel error > 1 or the state is non-finite


def _norm(x):
    return x.flatten(1).norm(dim=1)


@torch.no_grad()
def rollout_errors(model, pde, u0_all, n_max, device, latent_seed=7, latent_mode=None, chunk=50,
                   capture_at=()):
    """Returns per-step, per-IC error arrays [n_max, n_ics] and model fields at `capture_at` steps."""
    model.eval()
    n_ics = u0_all.shape[0]
    rel = np.full((n_max, n_ics), np.nan, dtype=np.float32)
    rms = np.full((n_max, n_ics), np.nan, dtype=np.float32)
    rel_u0 = np.full((n_max, n_ics), np.nan, dtype=np.float32)
    captured = {n: [] for n in capture_at}
    old_mode = getattr(model, "latent_init", None)
    if latent_mode is not None and old_mode is not None:
        model.latent_init = latent_mode
    gen = torch.Generator().manual_seed(latent_seed)   # same latent noise for IC i in every run
    for s in range(0, n_ics, chunk):
        u0 = u0_all[s:s + chunk].to(device)
        sl = slice(s, s + u0.shape[0])
        n0 = _norm(u0)
        u = u0
        if getattr(model, "kind", "stepper") == "query":
            for n in range(1, n_max + 1):
                u = pde.step(u)
                pred = model(u0, n)
                e = _norm(pred - u)
                rel[n - 1, sl] = (e / (_norm(u) + 1e-12)).cpu().numpy()
                rms[n - 1, sl] = (e / u[0].numel() ** 0.5).cpu().numpy()
                rel_u0[n - 1, sl] = (e / (n0 + 1e-12)).cpu().numpy()
                if n in captured:
                    captured[n].append(pred.cpu())
        else:
            z = model.init_state(u0, gen).to(device)
            for n in range(1, n_max + 1):
                u = pde.step(u)
                z = model(z)
                pred = model.observe(z)
                e = _norm(pred - u)
                bad = ~torch.isfinite(e)
                e = torch.where(bad, torch.full_like(e, float("inf")), e)
                rel[n - 1, sl] = (e / (_norm(u) + 1e-12)).cpu().numpy()
                rms[n - 1, sl] = (e / u[0].numel() ** 0.5).cpu().numpy()
                rel_u0[n - 1, sl] = (e / (n0 + 1e-12)).cpu().numpy()
                if n in captured:
                    captured[n].append(pred.cpu())
                # keep a diverged trajectory from poisoning the batch with NaNs
                z = torch.nan_to_num(z, nan=0.0, posinf=1e6, neginf=-1e6)
    if latent_mode is not None and old_mode is not None:
        model.latent_init = old_mode
    captured = {n: torch.cat(v) for n, v in captured.items()}
    return {"rel": rel, "rms": rms, "rel_u0": rel_u0}, captured


def summarize(arr_by_step, horizons, fail_thr=FAIL_REL):
    """Distribution summary over ICs at each horizon."""
    out = {}
    for n in horizons:
        if n > arr_by_step.shape[0]:
            continue
        v = arr_by_step[n - 1].astype(np.float64)
        fin = np.isfinite(v)
        vf = v[fin]
        out[str(n)] = {
            "mean": float(vf.mean()) if vf.size else float("nan"),
            "std": float(vf.std(ddof=1)) if vf.size > 1 else float("nan"),
            "median": float(np.median(vf)) if vf.size else float("nan"),
            "q05": float(np.quantile(vf, 0.05)) if vf.size else float("nan"),
            "q25": float(np.quantile(vf, 0.25)) if vf.size else float("nan"),
            "q75": float(np.quantile(vf, 0.75)) if vf.size else float("nan"),
            "q95": float(np.quantile(vf, 0.95)) if vf.size else float("nan"),
            "n_nonfinite": int((~fin).sum()),
            "n_fail": int((~fin).sum() + (vf > fail_thr).sum()),
            "n": int(v.size),
        }
    return out


@torch.no_grad()
def reference_errors(captured, refs, fd_at):
    """Errors against exact / converged references at the captured horizons (R3.5, R4.2).
    refs, fd_at: {n: [n_ics,1,N,N]}. Returns per-horizon mean/median of
    model-vs-FD, model-vs-ref and FD-vs-ref relative errors."""
    out = {}
    for n, pred in captured.items():
        if n not in refs:
            continue
        ref, fd = refs[n].float(), fd_at[n].float()
        r = lambda a, b: (_norm(a - b) / (_norm(b) + 1e-12)).numpy()
        m_fd, m_ref, fd_ref = r(pred, fd), r(pred, ref), r(fd, ref)
        out[str(n)] = {k: {"mean": float(np.nanmean(v)), "median": float(np.nanmedian(v))}
                       for k, v in {"model_vs_fd": m_fd, "model_vs_ref": m_ref, "fd_vs_ref": fd_ref}.items()}
    return out


# --------------------------------------------------------------------------------------
# Gate analysis (R1.5, R3.4, R4.4)
# --------------------------------------------------------------------------------------

@torch.no_grad()
def gate_analysis(model, pde, u0_all, device, n_ics=50, snap_steps=(0, 250, 500), removal_horizons=(100, 1000)):
    """Scale-invariant operator importance + eval-time operator removal.

    s_raw[c,j]  = |g_cj| * ||W0[:, (c,j)]||_2           invariant to g <-> W0 rescaling
    s_feat[c,j] = s_raw[c,j] * RMS(K_j * z_c)          also invariant to rescaling the stencil itself
    Reported per stencil for the physical channel (c=0) and summed over all channels, as raw
    values and as shares that sum to 1 across stencils. Gate-only numbers are kept for reference.
    """
    model.eval()
    C, S = model.channels, model.S
    g, coln = model.gate_table()
    g, coln = g.cpu(), coln.cpu()
    gen = torch.Generator().manual_seed(7)
    u0 = u0_all[:n_ics].to(device)
    z = model.init_state(u0, gen).to(device)
    rms_acc, cnt = torch.zeros(C * S), 0
    for n in range(max(snap_steps) + 1):
        if n in snap_steps:
            y = model.features(z)
            rms_acc += y.pow(2).mean(dim=(0, 2, 3)).sqrt().cpu()
            cnt += 1
        z = model(z)
    rms = (rms_acc / cnt).view(C, S)
    s_raw = g.abs() * coln
    s_feat = s_raw * rms
    names = model.stencil_names

    def per_stencil(mat):
        ch0 = mat[0]
        tot = mat.sum(0)
        return {"ch0": dict(zip(names, ch0.tolist())), "sum": dict(zip(names, tot.tolist())),
                "ch0_share": dict(zip(names, (ch0 / ch0.sum().clamp_min(1e-30)).tolist())),
                "sum_share": dict(zip(names, (tot / tot.sum().clamp_min(1e-30)).tolist()))}

    out = {"gate_abs_mean_over_channels": dict(zip(names, g.abs().mean(0).tolist())),
           "gate_ch0": dict(zip(names, g[0].tolist())),
           "s_raw": per_stencil(s_raw), "s_feat": per_stencil(s_feat)}

    # eval-time removal: zero one stencil in every channel, no retraining
    n_max = max(removal_horizons)
    base, _ = rollout_errors(model, pde, u0_all[:n_ics], n_max, device)
    removal = {"none": {str(h): float(np.nanmean(base["rel"][h - 1])) for h in removal_horizons}}
    for j, name in enumerate(names):
        mask = torch.ones(C, S, device=device)
        mask[:, j] = 0
        model.gate_mask.copy_(mask.view(-1))
        errs, _ = rollout_errors(model, pde, u0_all[:n_ics], n_max, device)
        removal[name] = {str(h): float(np.nanmean(np.where(np.isfinite(errs["rel"][h - 1]), errs["rel"][h - 1], np.nan)))
                         for h in removal_horizons}
        removal[name]["n_nonfinite_" + str(n_max)] = int((~np.isfinite(errs["rel"][n_max - 1])).sum())
    model.gate_mask.fill_(1.0)
    out["eval_time_removal_rel_err"] = removal
    return out
