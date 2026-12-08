#!/usr/bin/env python3
"""Optional scale-invariant Pyro probabilistic grounder for Eidos v0.3.

Speaks JSONL v1 over stdin/stdout (single-request or `--worker` persistent mode).
Uses empirical-scale standardization + Pyro SVI (AutoNormal + Trace_ELBO) so
priors automatically adapt across arbitrary physical/biological target scales
(from O(1) synchronization order parameters to O(10^3) copy numbers or counts),
plus Nested Monte Carlo Expected Information Gain (EIG) over candidate designs.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any

import numpy as np
import pyro
import pyro.distributions as dist
import torch
from pyro.infer import SVI, Predictive, Trace_ELBO
from pyro.infer.autoguide import AutoNormal
from pyro.optim import ClippedAdam


def _seed_all(seed: int) -> None:
    pyro.set_rng_seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)


def _extract_xy(observations: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xs: list[float] = []
    ys: list[float] = []
    groups: list[int] = []
    for obs in observations:
        x_val = obs.get("x")
        if isinstance(x_val, list):
            x_val = float(x_val[0]) if x_val else 0.0
        xs.append(float(x_val))
        ys.append(float(obs["y"]))
        groups.append(int(obs.get("group", 0)))
    return (
        torch.tensor(xs, dtype=torch.float64),
        torch.tensor(ys, dtype=torch.float64),
        torch.tensor(groups, dtype=torch.long),
    )


def _compute_scales(
    family: str,
    x: torch.Tensor,
    y: torch.Tensor,
) -> tuple[float, float, float, float]:
    """Return (x_shift, x_scale, y_shift, y_scale) for scale-invariant priors."""
    if family == "sequence_motif_logistic":
        x_shift = float(x.mean().item()) if x.numel() > 0 else 0.0
        x_scale = float(x.std(unbiased=False).item()) if x.numel() > 1 else 1.0
        return x_shift, max(x_scale, 1.0), 0.0, 1.0

    if family in ("asymptotic_growth", "michaelis_menten"):
        # Preserve non-negativity of x and positive multiplicative scale of y
        x_max = float(x.abs().max().item()) if x.numel() > 0 else 1.0
        y_max = float(y.abs().max().item()) if y.numel() > 0 else 1.0
        return 0.0, max(x_max / 4.0, 1.0), 0.0, max(y_max / 2.5, 1.0)

    # Linear / hierarchical linear: full z-score standardization
    x_shift = float(x.mean().item()) if x.numel() > 0 else 0.0
    x_scale = float(x.std(unbiased=False).item()) if x.numel() > 1 else 1.0
    y_shift = float(y.mean().item()) if y.numel() > 0 else 0.0
    y_scale = float(y.std(unbiased=False).item()) if y.numel() > 1 else max(float(y.abs().max().item()) if y.numel() > 0 else 1.0, 1.0)
    return x_shift, max(x_scale, 1e-3), y_shift, max(y_scale, 1e-3)


def _build_model(family: str, n_groups: int = 1):
    """Return a Pyro model(x_norm, group, y_norm=None) operating in standardized units."""

    if family == "linear":
        def model(x: torch.Tensor, group: torch.Tensor, y: torch.Tensor | None = None):
            slope = pyro.sample("slope", dist.Normal(torch.tensor(0.0, dtype=torch.float64), torch.tensor(2.5, dtype=torch.float64)))
            intercept = pyro.sample("intercept", dist.Normal(torch.tensor(0.0, dtype=torch.float64), torch.tensor(2.5, dtype=torch.float64)))
            sigma = pyro.sample("sigma", dist.HalfNormal(torch.tensor(1.0, dtype=torch.float64)))
            mean = intercept + slope * x
            with pyro.plate("data", x.shape[0]):
                pyro.sample("obs", dist.Normal(mean, sigma.clamp_min(1e-3)), obs=y)
            return mean

        return model

    if family == "asymptotic_growth":
        def model(x: torch.Tensor, group: torch.Tensor, y: torch.Tensor | None = None):
            alpha = pyro.sample("alpha", dist.Normal(torch.tensor(2.5, dtype=torch.float64), torch.tensor(1.5, dtype=torch.float64)))
            beta = pyro.sample("beta", dist.HalfNormal(torch.tensor(2.0, dtype=torch.float64)))
            gamma = pyro.sample("gamma", dist.Beta(torch.tensor(2.0, dtype=torch.float64), torch.tensor(2.0, dtype=torch.float64)))
            sigma = pyro.sample("sigma", dist.HalfNormal(torch.tensor(0.6, dtype=torch.float64)))
            x_pos = x.clamp_min(0.0)
            mean = alpha - beta * torch.pow(gamma.clamp(1e-4, 1.0 - 1e-4), x_pos)
            with pyro.plate("data", x.shape[0]):
                pyro.sample("obs", dist.Normal(mean, sigma.clamp_min(1e-3)), obs=y)
            return mean

        return model

    if family == "michaelis_menten":
        def model(x: torch.Tensor, group: torch.Tensor, y: torch.Tensor | None = None):
            vmax = pyro.sample("vmax", dist.HalfNormal(torch.tensor(3.5, dtype=torch.float64)))
            km = pyro.sample("km", dist.HalfNormal(torch.tensor(2.5, dtype=torch.float64)))
            sigma = pyro.sample("sigma", dist.HalfNormal(torch.tensor(0.6, dtype=torch.float64)))
            x_pos = x.clamp_min(0.0)
            mean = (vmax * x_pos) / (km.clamp_min(1e-4) + x_pos)
            with pyro.plate("data", x.shape[0]):
                pyro.sample("obs", dist.Normal(mean, sigma.clamp_min(1e-3)), obs=y)
            return mean

        return model

    if family == "hierarchical_linear":
        k = max(1, n_groups)

        def model(x: torch.Tensor, group: torch.Tensor, y: torch.Tensor | None = None):
            mu_b = pyro.sample("mu_slope", dist.Normal(torch.tensor(0.0, dtype=torch.float64), torch.tensor(2.0, dtype=torch.float64)))
            tau_b = pyro.sample("tau_slope", dist.HalfNormal(torch.tensor(1.0, dtype=torch.float64)))
            mu_a = pyro.sample("mu_intercept", dist.Normal(torch.tensor(0.0, dtype=torch.float64), torch.tensor(2.0, dtype=torch.float64)))
            tau_a = pyro.sample("tau_intercept", dist.HalfNormal(torch.tensor(1.0, dtype=torch.float64)))
            sigma = pyro.sample("sigma", dist.HalfNormal(torch.tensor(1.0, dtype=torch.float64)))
            with pyro.plate("groups", k):
                slope_g = pyro.sample("slope_g", dist.Normal(mu_b, tau_b.clamp_min(1e-3)))
                intercept_g = pyro.sample("intercept_g", dist.Normal(mu_a, tau_a.clamp_min(1e-3)))
            g_idx = group.clamp(0, k - 1)
            mean = intercept_g[g_idx] + slope_g[g_idx] * x
            with pyro.plate("data", x.shape[0]):
                pyro.sample("obs", dist.Normal(mean, sigma.clamp_min(1e-3)), obs=y)
            return mean

        return model

    if family == "sequence_motif_logistic":
        def model(x: torch.Tensor, group: torch.Tensor, y: torch.Tensor | None = None):
            beta0 = pyro.sample("beta0", dist.Normal(torch.tensor(0.0, dtype=torch.float64), torch.tensor(3.0, dtype=torch.float64)))
            beta1 = pyro.sample("beta1", dist.Normal(torch.tensor(0.0, dtype=torch.float64), torch.tensor(3.0, dtype=torch.float64)))
            logits = beta0 + beta1 * x
            with pyro.plate("data", x.shape[0]):
                pyro.sample("obs", dist.Bernoulli(logits=logits), obs=y)
            return torch.sigmoid(logits)

        return model

    raise ValueError(
        f"Unsupported Pyro model family {family!r}; expected one of "
        "['linear', 'asymptotic_growth', 'michaelis_menten', 'hierarchical_linear', 'sequence_motif_logistic']"
    )


def _eval_mean_and_sigma(
    family: str,
    samples: dict[str, torch.Tensor],
    x_q: torch.Tensor,
    g_q: torch.Tensor,
    scales: tuple[float, float, float, float],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Evaluate posterior predictions in native physical units."""
    x_shift, x_scale, y_shift, y_scale = scales
    xn = (x_q - x_shift) / x_scale

    if family == "linear":
        mean_n = samples["intercept"].unsqueeze(-1) + samples["slope"].unsqueeze(-1) * xn.unsqueeze(0)
        return y_shift + y_scale * mean_n, (y_scale * samples["sigma"].clamp_min(1e-3)).unsqueeze(-1)
    if family == "asymptotic_growth":
        gamma = samples["gamma"].clamp(1e-4, 1.0 - 1e-4).unsqueeze(-1)
        x_pos = xn.clamp_min(0.0).unsqueeze(0)
        mean_n = samples["alpha"].unsqueeze(-1) - samples["beta"].unsqueeze(-1) * torch.pow(gamma, x_pos)
        return y_shift + y_scale * mean_n, (y_scale * samples["sigma"].clamp_min(1e-3)).unsqueeze(-1)
    if family == "michaelis_menten":
        x_pos = xn.clamp_min(0.0).unsqueeze(0)
        mean_n = (samples["vmax"].unsqueeze(-1) * x_pos) / (samples["km"].clamp_min(1e-4).unsqueeze(-1) + x_pos)
        return y_shift + y_scale * mean_n, (y_scale * samples["sigma"].clamp_min(1e-3)).unsqueeze(-1)
    if family == "hierarchical_linear":
        slope_g = samples["slope_g"]
        intercept_g = samples["intercept_g"]
        k = slope_g.shape[-1]
        g_idx = g_q.clamp(0, k - 1)
        mean_n = intercept_g[:, g_idx] + slope_g[:, g_idx] * xn.unsqueeze(0)
        return y_shift + y_scale * mean_n, (y_scale * samples["sigma"].clamp_min(1e-3)).unsqueeze(-1)
    if family == "sequence_motif_logistic":
        logits = samples["beta0"].unsqueeze(-1) + samples["beta1"].unsqueeze(-1) * xn.unsqueeze(0)
        return logits, None
    raise ValueError(f"Unsupported family {family!r}")


def fit_svi(
    family: str,
    observations: list[dict[str, Any]],
    steps: int = 350,
    lr: float = 0.03,
    seed: int = 42,
    num_samples: int = 256,
) -> tuple[dict[str, torch.Tensor], float, dict[str, dict[str, float]], int, tuple[float, float, float, float]]:
    _seed_all(seed)
    pyro.clear_param_store()

    if not observations:
        n_groups = 1
        scales = (0.0, 1.0, 0.0, 1.0)
        model = _build_model(family, n_groups=n_groups)
        dummy_x = torch.zeros(1, dtype=torch.float64)
        dummy_g = torch.zeros(1, dtype=torch.long)
        predictive = Predictive(model, num_samples=num_samples)
        raw = predictive(dummy_x, dummy_g)
        samples = {k: v.squeeze(1) if v.ndim > 1 and k not in ("slope_g", "intercept_g") else v for k, v in raw.items() if k != "obs"}
        summary = {
            k: {"mean": float(v.mean().item()), "std": float(v.std().item())}
            for k, v in samples.items()
        }
        return samples, 0.0, summary, n_groups, scales

    x, y, g = _extract_xy(observations)
    scales = _compute_scales(family, x, y)
    x_shift, x_scale, y_shift, y_scale = scales
    xn = (x - x_shift) / x_scale
    yn = (y - y_shift) / y_scale if family != "sequence_motif_logistic" else y

    n_groups = int(g.max().item()) + 1
    model = _build_model(family, n_groups=n_groups)
    guide = AutoNormal(model)
    svi = SVI(model, guide, ClippedAdam({"lr": lr}), loss=Trace_ELBO())

    last_loss = 0.0
    for _ in range(steps):
        last_loss = float(svi.step(xn, g, yn))

    predictive = Predictive(model, guide=guide, num_samples=num_samples)
    raw = predictive(xn, g)
    samples = {}
    for k, v in raw.items():
        if k == "obs":
            continue
        if v.ndim == 2 and v.shape[1] == 1 and k not in ("slope_g", "intercept_g"):
            samples[k] = v.squeeze(1)
        else:
            samples[k] = v

    summary = {
        k: {"mean": float(v.mean().item()), "std": float(v.std().item())}
        for k, v in samples.items()
    }
    return samples, -last_loss, summary, n_groups, scales


def handle_fit_and_predict(req: dict[str, Any]) -> dict[str, Any]:
    family = str(req.get("family", "linear"))
    observations = list(req.get("observations") or [])
    queries = list(req.get("queries") or [])
    steps = int(req.get("steps", 350))
    seed = int(req.get("seed", 42))
    num_samples = int(req.get("num_samples", 256))

    samples, elbo, param_summary, _, scales = fit_svi(
        family=family,
        observations=observations,
        steps=steps,
        seed=seed,
        num_samples=num_samples,
    )

    in_sample_ll = 0.0
    open_world_surprise = 0.0
    if observations:
        x_obs, y_obs, g_obs = _extract_xy(observations)
        pred_param, sigma = _eval_mean_and_sigma(family, samples, x_obs, g_obs, scales)
        if family == "sequence_motif_logistic":
            ll_mat = dist.Bernoulli(logits=pred_param).log_prob(y_obs.unsqueeze(0))
            in_sample_ll = float(ll_mat.mean(dim=0).sum().item())
            p_hat = torch.sigmoid(pred_param).mean(dim=0)
            open_world_surprise = float(torch.abs(y_obs - p_hat).mean().item())
        else:
            assert sigma is not None
            ll_mat = dist.Normal(pred_param, sigma).log_prob(y_obs.unsqueeze(0))
            in_sample_ll = float(ll_mat.mean(dim=0).sum().item())
            y_hat = pred_param.mean(dim=0)
            y_std = torch.sqrt(pred_param.var(dim=0) + (sigma.squeeze(-1).mean() ** 2)).clamp_min(1e-4)
            z_scores = torch.abs((y_obs - y_hat) / y_std)
            open_world_surprise = float(z_scores.mean().item())

    predictions = []
    if queries:
        x_q = torch.tensor([float(q["x"] if isinstance(q, dict) else q) for q in queries], dtype=torch.float64)
        g_q = torch.tensor([int(q.get("group", 0)) if isinstance(q, dict) else 0 for q in queries], dtype=torch.long)
        pred_param, sigma = _eval_mean_and_sigma(family, samples, x_q, g_q, scales)
        if family == "sequence_motif_logistic":
            probs = torch.sigmoid(pred_param)
            for idx in range(len(queries)):
                col = probs[:, idx]
                predictions.append({
                    "x": float(x_q[idx].item()),
                    "mean": float(col.mean().item()),
                    "std": float(col.std().item()),
                    "ci90_low": float(torch.quantile(col, 0.05).item()),
                    "ci90_high": float(torch.quantile(col, 0.95).item()),
                })
        else:
            assert sigma is not None
            y_draws = pred_param + sigma * torch.randn_like(pred_param)
            for idx in range(len(queries)):
                col = y_draws[:, idx]
                predictions.append({
                    "x": float(x_q[idx].item()),
                    "mean": float(col.mean().item()),
                    "std": float(col.std().item()),
                    "ci90_low": float(torch.quantile(col, 0.05).item()),
                    "ci90_high": float(torch.quantile(col, 0.95).item()),
                })

    return {
        "family": family,
        "elbo": elbo,
        "in_sample_log_likelihood": in_sample_ll,
        "open_world_surprise": open_world_surprise,
        "scales": {
            "x_shift": scales[0],
            "x_scale": scales[1],
            "y_shift": scales[2],
            "y_scale": scales[3],
        },
        "posterior_params": param_summary,
        "predictions": predictions,
    }


def handle_rank_eig(req: dict[str, Any]) -> dict[str, Any]:
    family = str(req.get("family", "linear"))
    observations = list(req.get("observations") or [])
    candidates = list(req.get("candidates") or [])
    steps = int(req.get("steps", 300))
    seed = int(req.get("seed", 42))
    n_samples = int(req.get("num_samples", 192))

    samples, elbo, param_summary, _, scales = fit_svi(
        family=family,
        observations=observations,
        steps=steps,
        seed=seed,
        num_samples=n_samples,
    )

    if not candidates:
        return {"family": family, "elbo": elbo, "ranked": []}

    x_c = torch.tensor([float(c["x"] if isinstance(c, dict) else c) for c in candidates], dtype=torch.float64)
    g_c = torch.tensor([int(c.get("group", 0)) if isinstance(c, dict) else 0 for c in candidates], dtype=torch.long)
    costs = [max(float(c.get("cost", 1.0)) if isinstance(c, dict) else 1.0, 1e-6) for c in candidates]
    labels = [str(c.get("label", f"x={float(c['x'] if isinstance(c, dict) else c):.3g}")) if isinstance(c, dict) else f"x={float(c):.3g}" for c in candidates]

    pred_param, sigma = _eval_mean_and_sigma(family, samples, x_c, g_c, scales)
    s_count = pred_param.shape[0]
    ranked = []

    for idx in range(len(candidates)):
        if family == "sequence_motif_logistic":
            logits = pred_param[:, idx]
            probs = torch.sigmoid(logits)
            p_bar = probs.mean().clamp(1e-6, 1.0 - 1e-6)
            h_marg = -(p_bar * torch.log(p_bar) + (1.0 - p_bar) * torch.log(1.0 - p_bar))
            p_clamped = probs.clamp(1e-6, 1.0 - 1e-6)
            h_cond = -(p_clamped * torch.log(p_clamped) + (1.0 - p_clamped) * torch.log(1.0 - p_clamped)).mean()
            eig_nats = max(0.0, float((h_marg - h_cond).item()))
            pred_mean = float(p_bar.item())
            pred_std = float(probs.std().item())
        else:
            assert sigma is not None
            mu_s = pred_param[:, idx]
            sig_s = sigma[:, 0]
            y_sim = mu_s + sig_s * torch.randn_like(mu_s)
            log_p_diag = dist.Normal(mu_s, sig_s).log_prob(y_sim)
            log_p_mat = dist.Normal(mu_s.unsqueeze(0), sig_s.unsqueeze(0)).log_prob(y_sim.unsqueeze(1))
            log_p_marg = torch.logsumexp(log_p_mat, dim=1) - math.log(s_count)
            eig_nats = max(0.0, float((log_p_diag - log_p_marg).mean().item()))
            pred_mean = float(mu_s.mean().item())
            pred_std = float(torch.sqrt(mu_s.var() + (sig_s.mean() ** 2)).item())

        eig_bits = eig_nats / math.log(2.0)
        score = eig_bits / costs[idx]
        ranked.append({
            "label": labels[idx],
            "x": float(x_c[idx].item()),
            "group": int(g_c[idx].item()),
            "cost": costs[idx],
            "eig_nats": round(eig_nats, 6),
            "eig_bits": round(eig_bits, 6),
            "eig_per_cost": round(score, 6),
            "pred_mean": round(pred_mean, 6),
            "pred_std": round(pred_std, 6),
            "why_it_matters": (
                f"Testing {labels[idx]} resolves the highest parameter uncertainty "
                f"(expected spread ±{pred_std:.3g}, ~{eig_bits:.2f} bits of information per unit cost)."
            ),
        })

    ranked.sort(key=lambda item: item["eig_per_cost"], reverse=True)
    return {
        "family": family,
        "elbo": elbo,
        "posterior_params": param_summary,
        "ranked": ranked,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Eidos optional scale-invariant Pyro grounder (JSONL v1)")
    parser.add_argument("--worker", action="store_true", help="Stay alive for multiple JSONL requests")
    args = parser.parse_args()

    for line in sys.stdin:
        if not line.strip():
            continue
        qid = None
        try:
            req = json.loads(line)
            qid = req.get("id")
            if req.get("version", 1) != 1:
                raise ValueError("unsupported protocol version")
            op = req.get("op", "fit_and_predict")
            if op == "fit_and_predict":
                result = handle_fit_and_predict(req)
            elif op == "rank_eig":
                result = handle_rank_eig(req)
            else:
                raise ValueError(f"unsupported op {op!r}")
            out = {"version": 1, "id": qid, "ok": True, "result": result}
        except Exception as exc:
            out = {"version": 1, "id": qid, "ok": False, "error": str(exc)}
        print(json.dumps(out, allow_nan=False), flush=True)
        if not args.worker:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
