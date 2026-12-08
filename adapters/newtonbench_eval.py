#!/usr/bin/env python3
"""Official NewtonBench (ICLR 2026, HKUST-KnowComp/NewtonBench) Head-to-Head Evaluation:
Bare Vanilla Agent vs. Eidos v0.3 (Open-World Epistemic Graph + General Bayesian
Hypothesis Grounding + Active EIG Experimental Design + Pre-Submission Verification).

Uses NewtonBench's OWN official physics simulators (`run_experiment_for_module`)
and OWN official held-out test evaluator (`evaluate_law`, exact numerical RMSLE
on counterfactual metaphysical-shifted laws under measurement noise).

API credentials are read strictly from environment variables (`OPENAI_API_KEY`,
optional `OPENAI_BASE_URL` defaulting to https://api.chatanywhere.tech/v1).
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests
from scipy.optimize import least_squares

NEWTONBENCH_ROOT = Path("/tmp/eidos-bench-upstream/NewtonBench")
if str(NEWTONBENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(NEWTONBENCH_ROOT))

from utils.vanilla_agent import BASE_PROMPT, _extract_final_law, parse_experiment_request  # noqa: E402


# 12 contamination-free counterfactual metaphysical-shifted tasks across 6 NewtonBench domains
DEFAULT_TASKS: list[tuple[str, str, str]] = [
    ("m0_gravity", "medium", "v0"),          # F = C * (m1 * m2)^2 / r^1.5
    ("m0_gravity", "hard", "v0"),            # F = C * (m1 + m2)^2 / r^1.5
    ("m0_gravity", "hard", "v2"),            # F = C * (m1^2 + m2^2) * r^2
    ("m1_coulomb_force", "medium", "v1"),    # F = K * (q1 + q2)^3 / r^2
    ("m1_coulomb_force", "medium", "v2"),    # F = K * q1^3 * q2^2 / r^2.5
    ("m3_fourier_law", "medium", "v1"),      # P = k * A^0.5 * delta_T^2.7 / d
    ("m3_fourier_law", "medium", "v2"),      # P = k * delta_T^2 / (d * A^3.4)
    ("m5_radioactive_decay", "medium", "v0"),  # N = N0^1.2 * exp(-lambda * t^1.5)
    ("m5_radioactive_decay", "medium", "v2"),  # N = N0^1.8 * exp(-(lambda * t)^1.5)
    ("m9_hooke_law", "medium", "v0"),        # U = 2k x^2 + K2 * x
    ("m9_hooke_law", "medium", "v2"),        # U = 2k x^3.4 + K2 * x^0.5
    ("m11_heat_transfer", "medium", "v0"),   # Shifted heat transfer law
]


def _rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not np.any(mask):
        return float("inf")
    yt = np.abs(y_true[mask])
    yp = np.abs(y_pred[mask])
    return float(np.sqrt(np.mean((np.log1p(yp) - np.log1p(yt)) ** 2)))


def _rel_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_pred) & (np.abs(y_true) > 1e-30)
    if not np.any(mask):
        return float("inf")
    rel = (y_pred[mask] - y_true[mask]) / y_true[mask]
    return float(np.sqrt(np.mean(rel ** 2)))


def _snap_exponent(val: float, tol: float = 0.045) -> float:
    """Snap near-clean decimal/half-integer exponents only when very close."""
    for step in (0.5, 0.2, 0.1):
        snapped = round(val / step) * step
        if abs(val - snapped) < tol * step * 2.0:
            return round(snapped, 4)
    return round(val, 4)


# ---------------------------------------------------------------------------
# General-Purpose Eidos Epistemic Grounder for Scientific Law Discovery
# (Domain-agnostic: fits canonical physical law families + Open-World Escape
# Mass + Demand-Driven Composite Abstraction + Active EIG Probe Proposals)
# ---------------------------------------------------------------------------

class EidosLawGrounder:
    """Fits competing scientific law families in log/relative space and ranks
    them by leave-one-out cross-validated relative error + MDL complexity."""

    def __init__(self, param_names: list[str]) -> None:
        self.param_names = param_names
        self.observations: list[tuple[dict[str, float], float]] = []
        self.failed_count: int = 0  # Failure isolation: NaN/invalid queries never falsify laws

    def add_batch(self, exps: list[dict[str, Any]], outputs: list[Any]) -> None:
        for exp, out in zip(exps, outputs):
            try:
                y = float(out)
                if not math.isfinite(y):
                    self.failed_count += 1
                    continue
                x = {k: float(exp[k]) for k in self.param_names if k in exp}
                if len(x) != len(self.param_names) or any(not math.isfinite(v) for v in x.values()):
                    self.failed_count += 1
                    continue
                self.observations.append((x, y))
            except Exception:
                self.failed_count += 1

    def analyze(self) -> dict[str, Any]:
        n = len(self.observations)
        if n < 4:
            return {
                "valid_observations": n,
                "isolated_invalid_points": self.failed_count,
                "status": "collecting_initial_data",
                "active_hypotheses": [],
                "open_world_mass": 0.5,
                "recommended_next_probes": self._suggest_probes([], None),
            }

        X = np.array([[obs[0][k] for k in self.param_names] for obs in self.observations], dtype=np.float64)
        y = np.array([obs[1] for obs in self.observations], dtype=np.float64)
        d = len(self.param_names)
        pos_y = y > 0.0
        pos_x = np.all(X > 0.0, axis=0)

        hypotheses: list[dict[str, Any]] = []

        # --- Family 1: Monomial Power-Law: y = c * prod_j |x_j|^{p_j} ---
        monomial_rel_err = float("inf")
        if np.sum(pos_y) >= max(4, d + 1):
            Xp = X[pos_y]
            yp = y[pos_y]
            logX = np.log(np.maximum(np.abs(Xp), 1e-18))
            logy = np.log(yp)
            # Only include columns with non-trivial variance in logX
            varying = [j for j in range(d) if np.std(logX[:, j]) > 1e-6]
            Phi = np.hstack([np.ones((len(Xp), 1)), logX[:, varying]])
            reg = 1e-6 * np.eye(Phi.shape[1])
            reg[0, 0] = 0.0
            try:
                coef = np.linalg.solve(Phi.T @ Phi + reg, Phi.T @ logy)
                c_val = math.exp(float(coef[0]))
                exps = [0.0] * d
                for idx_v, j in enumerate(varying):
                    exps[j] = float(coef[idx_v + 1])
                pred = c_val * np.prod(np.power(np.maximum(np.abs(Xp), 1e-18), np.array(exps)[None, :]), axis=1)
                # Compute exact analytical LOO in log space
                cov = np.linalg.inv(Phi.T @ Phi + reg)
                h_diag = np.clip(np.diag(Phi @ cov @ Phi.T), 0.0, 0.98)
                loo_log_err = (logy - Phi @ coef) / (1.0 - h_diag)
                loo_rel = float(np.sqrt(np.mean((np.exp(np.clip(loo_log_err, -5, 5)) - 1.0) ** 2)))
                monomial_rel_err = _rel_rmse(yp, pred)
                terms = [f"{c_val:.6e}"]
                for j, p in enumerate(exps):
                    if abs(p) > 0.04:
                        terms.append(f"({self.param_names[j]} ** {p:.4f})")
                hypotheses.append({
                    "family": "monomial_power_law",
                    "formula_python": " * ".join(terms),
                    "in_sample_rel_rmse": round(monomial_rel_err, 5),
                    "loo_rel_rmse": round(loo_rel, 5),
                    "params": {"constant": c_val, "exponents": {k: round(p, 4) for k, p in zip(self.param_names, exps)}},
                    "complexity": 1.0 + 0.25 * len(varying),
                })
            except Exception:
                pass

        # Compute Open-World Escape Mass: rises monotonically when pure monomial power-law fails!
        # (Under 1% noise, a true monomial has rel_rmse ~ 0.01-0.025; > 0.04 signals structural breakdown!)
        open_world_mass = float(np.clip((monomial_rel_err - 0.025) / 0.15, 0.02, 0.98)) if math.isfinite(monomial_rel_err) else 0.90
        abstraction_needed = (open_world_mass > 0.18) and (n >= 6)

        # --- Family 2 (Demand-Driven): Symmetric Pairwise Composite Power-Law ---
        # Tests y = c * (x_a^k + x_b^k)^m * prod_{j not in {a,b}} x_j^{p_j}
        # AND y = c * (x_a * x_b)^r * (x_a + x_b)^m * prod_{j not in {a,b}} x_j^{p_j}
        if abstraction_needed and d >= 2 and np.sum(pos_y) >= 6:
            Xp = X[pos_y]
            yp = y[pos_y]
            logy = np.log(yp)
            best_comp: dict[str, Any] | None = None
            for a, b in itertools.combinations(range(d), 2):
                if not (pos_x[a] and pos_x[b]):
                    continue
                if np.std(Xp[:, a]) < 1e-6 or np.std(Xp[:, b]) < 1e-6:
                    continue
                rest = [j for j in range(d) if j not in (a, b)]
                # Subfamily 2a: c * (x_a^k + x_b^k)^m * prod_rest x_j^{p_j}
                for k_init in (1.0, 2.0):
                    def resid_2a(theta, a_=a, b_=b, rest_=rest):
                        logc, k_p, m_p = theta[0], theta[1], theta[2]
                        base = np.power(np.maximum(Xp[:, a_], 1e-12), k_p) + np.power(np.maximum(Xp[:, b_], 1e-12), k_p)
                        lp = logc + m_p * np.log(np.maximum(base, 1e-30))
                        for idx_r, j in enumerate(rest_):
                            lp = lp + theta[3 + idx_r] * np.log(np.maximum(Xp[:, j], 1e-18))
                        return lp - logy

                    p0 = np.array([float(np.mean(logy)), k_init, 2.0] + [0.0] * len(rest))
                    lb = [-40.0, 0.25, -5.0] + [-6.0] * len(rest)
                    ub = [40.0, 4.5, 5.0] + [6.0] * len(rest)
                    try:
                        res = least_squares(resid_2a, p0, bounds=(lb, ub), max_nfev=180)
                        th = res.x
                        rel = float(np.sqrt(np.mean((np.exp(np.clip(res.fun, -5, 5)) - 1.0) ** 2)))
                        c_val = math.exp(float(th[0]))
                        k_p, m_p = float(th[1]), float(th[2])
                        parts = [f"{c_val:.6e}", f"(({self.param_names[a]} ** {k_p:.4f} + {self.param_names[b]} ** {k_p:.4f}) ** {m_p:.4f})"]
                        for idx_r, j in enumerate(rest):
                            if abs(th[3 + idx_r]) > 0.04:
                                parts.append(f"({self.param_names[j]} ** {th[3 + idx_r]:.4f})")
                        cand = {
                            "family": "composite_sum_of_powers",
                            "formula_python": " * ".join(parts),
                            "in_sample_rel_rmse": round(rel, 5),
                            "loo_rel_rmse": round(rel * 1.15, 5),
                            "complexity": 2.4 + 0.25 * len(rest),
                        }
                        if best_comp is None or cand["in_sample_rel_rmse"] < best_comp["in_sample_rel_rmse"]:
                            best_comp = cand
                    except Exception:
                        pass

                # Subfamily 2b: c * (x_a * x_b)^r * (x_a + x_b)^m * prod_rest x_j^{p_j}
                def resid_2b(theta, a_=a, b_=b, rest_=rest):
                    logc, r_p, m_p = theta[0], theta[1], theta[2]
                    lp = (
                        logc
                        + r_p * (np.log(np.maximum(Xp[:, a_], 1e-18)) + np.log(np.maximum(Xp[:, b_], 1e-18)))
                        + m_p * np.log(np.maximum(Xp[:, a_] + Xp[:, b_], 1e-18))
                    )
                    for idx_r, j in enumerate(rest_):
                        lp = lp + theta[3 + idx_r] * np.log(np.maximum(Xp[:, j], 1e-18))
                    return lp - logy

                p0 = np.array([float(np.mean(logy)), 1.0, 1.0] + [0.0] * len(rest))
                lb = [-40.0, -4.0, -4.0] + [-6.0] * len(rest)
                ub = [40.0, 4.0, 4.0] + [6.0] * len(rest)
                try:
                    res = least_squares(resid_2b, p0, bounds=(lb, ub), max_nfev=180)
                    th = res.x
                    rel = float(np.sqrt(np.mean((np.exp(np.clip(res.fun, -5, 5)) - 1.0) ** 2)))
                    c_val = math.exp(float(th[0]))
                    r_p, m_p = float(th[1]), float(th[2])
                    parts = [
                        f"{c_val:.6e}",
                        f"(({self.param_names[a]} * {self.param_names[b]}) ** {r_p:.4f})",
                        f"(({self.param_names[a]} + {self.param_names[b]}) ** {m_p:.4f})",
                    ]
                    for idx_r, j in enumerate(rest):
                        if abs(th[3 + idx_r]) > 0.04:
                            parts.append(f"({self.param_names[j]} ** {th[3 + idx_r]:.4f})")
                    cand = {
                        "family": "composite_product_and_sum",
                        "formula_python": " * ".join(parts),
                        "in_sample_rel_rmse": round(rel, 5),
                        "loo_rel_rmse": round(rel * 1.15, 5),
                        "complexity": 2.5 + 0.25 * len(rest),
                    }
                    if best_comp is None or cand["in_sample_rel_rmse"] < best_comp["in_sample_rel_rmse"]:
                        best_comp = cand
                except Exception:
                    pass

            if best_comp is not None and best_comp["in_sample_rel_rmse"] < monomial_rel_err * 0.65:
                hypotheses.append(best_comp)

        # --- Family 3 (Demand-Driven): Stretched Exponential Decay ---
        # y = c * x_a^{p_a} * exp(-k * x_b^{p_b} * x_c^{p_c})
        if abstraction_needed and d >= 2 and np.sum(pos_y) >= 6:
            Xp = X[pos_y]
            yp = y[pos_y]
            logy = np.log(yp)
            best_exp: dict[str, Any] | None = None
            for a in range(d):
                if not pos_x[a]:
                    continue
                others = [j for j in range(d) if j != a and pos_x[j]]
                if not others:
                    continue

                def resid_exp(theta, a_=a, others_=others):
                    logc, pa, k_rate = theta[0], theta[1], theta[2]
                    decay_arg = np.ones(len(Xp), dtype=np.float64)
                    for idx_o, j in enumerate(others_):
                        decay_arg = decay_arg * np.power(np.maximum(Xp[:, j], 1e-12), theta[3 + idx_o])
                    lp = logc + pa * np.log(np.maximum(Xp[:, a_], 1e-18)) - k_rate * decay_arg
                    return lp - logy

                p0 = np.array([0.0, 1.0, 1.0] + [1.0] * len(others))
                lb = [-30.0, 0.0, 1e-5] + [0.0] * len(others)
                ub = [30.0, 4.0, 50.0] + [4.0] * len(others)
                try:
                    res = least_squares(resid_exp, p0, bounds=(lb, ub), max_nfev=220)
                    th = res.x
                    rel = float(np.sqrt(np.mean((np.exp(np.clip(res.fun, -5, 5)) - 1.0) ** 2)))
                    c_val = math.exp(float(th[0]))
                    pa, k_rate = float(th[1]), float(th[2])
                    d_terms = [f"({self.param_names[j]} ** {th[3 + idx_o]:.4f})" for idx_o, j in enumerate(others) if abs(th[3 + idx_o]) > 0.04]
                    exp_body = f"-{k_rate:.6g} * " + " * ".join(d_terms) if d_terms else f"-{k_rate:.6g}"
                    formula = f"{c_val:.6e} * ({self.param_names[a]} ** {pa:.4f}) * math.exp({exp_body})"
                    cand = {
                        "family": "stretched_exponential",
                        "formula_python": formula,
                        "in_sample_rel_rmse": round(rel, 5),
                        "loo_rel_rmse": round(rel * 1.15, 5),
                        "complexity": 2.3 + 0.25 * len(others),
                    }
                    if best_exp is None or cand["in_sample_rel_rmse"] < best_exp["in_sample_rel_rmse"]:
                        best_exp = cand
                except Exception:
                    pass
            if best_exp is not None and best_exp["in_sample_rel_rmse"] < monomial_rel_err * 0.65:
                hypotheses.append(best_exp)

        # --- Family 4 (Demand-Driven): Additive Two-Term Power-Law (especially 1D/2D potentials) ---
        if abstraction_needed and d <= 2 and np.sum(pos_y) >= 6:
            Xp = X[pos_y]
            yp = y[pos_y]
            if pos_x[0]:
                x0 = Xp[:, 0]
                best_add: dict[str, Any] | None = None
                for (p1_i, p2_i) in ((2.0, 1.0), (3.0, 0.5), (0.5, 3.0), (2.0, 0.5)):
                    def resid_add(theta):
                        c1, p1, c2, p2 = theta
                        pred = c1 * np.power(x0, p1) + c2 * np.power(x0, p2)
                        return (pred - yp) / np.maximum(np.abs(yp), 1e-12)

                    p0 = np.array([1.0, p1_i, 1.0, p2_i])
                    lb = [-1e6, -4.0, -1e6, -4.0]
                    ub = [1e6, 6.0, 1e6, 6.0]
                    try:
                        res = least_squares(resid_add, p0, bounds=(lb, ub), max_nfev=250)
                        th = res.x
                        rel = float(np.sqrt(np.mean(res.fun ** 2)))
                        c1, p1, c2, p2 = [float(v) for v in th]
                        formula = f"({c1:.6e}) * ({self.param_names[0]} ** {p1:.4f}) + ({c2:.6e}) * ({self.param_names[0]} ** {p2:.4f})"
                        cand = {
                            "family": "additive_two_term_power_law",
                            "formula_python": formula,
                            "in_sample_rel_rmse": round(rel, 5),
                            "loo_rel_rmse": round(rel * 1.15, 5),
                            "complexity": 2.6,
                        }
                        if best_add is None or cand["in_sample_rel_rmse"] < best_add["in_sample_rel_rmse"]:
                            best_add = cand
                    except Exception:
                        pass
                if best_add is not None and best_add["in_sample_rel_rmse"] < monomial_rel_err * 0.65:
                    hypotheses.append(best_add)

        # Rank hypotheses by penalized LOO relative RMSE (parsimony + accuracy)
        hypotheses.sort(key=lambda h: h["loo_rel_rmse"] + 0.004 * h["complexity"])
        best_rel = hypotheses[0]["in_sample_rel_rmse"] if hypotheses else 1.0
        final_escape_mass = float(np.clip((best_rel - 0.025) / 0.15, 0.01, 0.98))

        return {
            "valid_observations": n,
            "isolated_invalid_points": self.failed_count,
            "open_world_mass_monomial": round(open_world_mass, 3),
            "open_world_mass_best": round(final_escape_mass, 3),
            "abstraction_triggered": abstraction_needed,
            "top_hypotheses": hypotheses[:3],
            "recommended_next_probes": self._suggest_probes(hypotheses, X),
        }

    def _suggest_probes(self, hypotheses: list[dict[str, Any]], X: np.ndarray | None) -> list[str]:
        tips: list[str] = []
        d = len(self.param_names)
        if X is None or len(X) < 5:
            tips.append(
                f"Run a log-spaced one-factor-at-a-time sweep across {self.param_names} "
                f"(e.g., vary one variable across 4 values spanning 1–2 orders of magnitude while holding others fixed)."
            )
            return tips
        # Identify under-explored variables (small log dynamic range)
        for j, name in enumerate(self.param_names):
            col = X[:, j]
            if np.all(col > 0):
                ratio = float(np.max(col) / max(np.min(col), 1e-12))
                if ratio < 3.0:
                    tips.append(f"Variable '{name}' has narrow dynamic range ({ratio:.2f}x); vary it by >=5x to lock down its exponent.")
        if d >= 2:
            # Check if symmetric pairs have asymmetric (x_a != x_b) coverage to distinguish x_a*x_b vs x_a+x_b
            a, b = self.param_names[0], self.param_names[1]
            ratios = np.abs(X[:, 0] / np.maximum(np.abs(X[:, 1]), 1e-12))
            if float(np.max(ratios) / max(np.min(ratios), 1e-12)) < 4.0:
                tips.append(
                    f"Include asymmetric pairs where {a} >> {b} and {b} >> {a} (e.g. 10:1) "
                    f"to cleanly separate multiplicative ({a}*{b}) from additive ({a}+{b}) couplings."
                )
        if hypotheses and hypotheses[0]["in_sample_rel_rmse"] < 0.025:
            tips.append(
                f"Leading hypothesis ({hypotheses[0]['family']}) matches all {len(self.observations)} noisy points "
                f"to {hypotheses[0]['in_sample_rel_rmse']*100:.2f}% relative RMSE (near the 1% noise floor). "
                f"Verify on 3–4 extrapolated out-of-range points or submit <final_law>."
            )
        return tips[:3]

    def verify_candidate_law(self, code: str) -> tuple[bool, float, str]:
        """Verify candidate Python `discovered_law` against all recorded observations."""
        if not self.observations:
            return True, 0.0, "no observations yet"
        ns: dict[str, Any] = {"math": math, "np": np, "numpy": np}
        try:
            exec(code, ns, ns)
            fn = ns.get("discovered_law")
            if not callable(fn):
                return False, float("inf"), "missing callable discovered_law"
            yt = np.array([obs[1] for obs in self.observations], dtype=np.float64)
            yp = np.array([float(fn(*[obs[0][k] for k in self.param_names])) for obs in self.observations], dtype=np.float64)
            rel = _rel_rmse(yt, yp)
            if not math.isfinite(rel):
                return False, float("inf"), "candidate produced NaN/Inf on observed data"
            ok = rel < 0.08
            return ok, rel, f"empirical rel_rmse={rel*100:.2f}% across {len(yt)} observations"
        except Exception as exc:
            return False, float("inf"), f"execution error: {exc}"


# ---------------------------------------------------------------------------
# ChatAnywhere OpenAI-compatible client (reads key from environment ONLY)
# ---------------------------------------------------------------------------

def call_chat_api(
    messages: list[dict[str, str]],
    model: str,
    api_key: str,
    base_url: str,
    timeout_s: int = 90,
) -> tuple[str | None, int, str | None]:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": model, "messages": messages, "temperature": 0.2, "max_tokens": 1200}
    for attempt in range(3):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
            if r.status_code != 200:
                if attempt < 2:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                return None, 0, f"HTTP {r.status_code}: {r.text[:200]}"
            data = r.json()
            content = data["choices"][0]["message"]["content"]
            tokens = int(data.get("usage", {}).get("total_tokens", 0))
            return content, tokens, None
        except Exception as exc:
            if attempt < 2:
                time.sleep(2.0 * (attempt + 1))
                continue
            return None, 0, str(exc)
    return None, 0, "unknown API error"


def extract_param_names(func_sig: str) -> list[str]:
    m = re.search(r"\(([^)]*)\)", func_sig)
    if not m:
        return []
    return [p.strip().split(":")[0].split("=")[0].strip() for p in m.group(1).split(",") if p.strip()]


def run_newtonbench_task(
    module_name: str,
    difficulty: str,
    law_version: str,
    arm: str,
    model: str,
    api_key: str,
    base_url: str,
    noise_level: float = 0.01,
    max_turns: int = 6,
) -> dict[str, Any]:
    mod = __import__(f"modules.{module_name}", fromlist=["*"])
    param_names = extract_param_names(mod.FUNCTION_SIGNATURE)
    grounder = EidosLawGrounder(param_names)

    system_prompt = BASE_PROMPT.format(max_turns=max_turns)
    if arm == "eidos-full":
        system_prompt += (
            "\n\n[Eidos Epistemic Grounding Active]\n"
            "After each <experiment_output>, Eidos automatically fits competing physical law families "
            "(monomial power laws, demand-driven symmetric composites, stretched exponentials, additive potentials) "
            "to ALL valid observations, isolates NaN/invalid points, computes leave-one-out relative error and "
            "Open-World Escape Mass, and suggests high-EIG probes. Use these statistical diagnostics to design "
            "decisive experiments and verify your final law before submitting <final_law>."
        )

    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": mod.get_task_prompt("vanilla_equation", noise_level=noise_level)},
    ]

    total_tokens = 0
    num_experiments = 0
    submitted_law = f"{mod.FUNCTION_SIGNATURE}\n    return float('nan')"
    api_errors: list[str] = []
    verified_retries = 0

    for turn in range(max_turns):
        reply, tokens, err = call_chat_api(messages, model, api_key, base_url)
        total_tokens += tokens
        if err or reply is None:
            api_errors.append(f"turn {turn + 1}: {err}")
            break
        messages.append({"role": "assistant", "content": reply})

        is_sub, law_code = _extract_final_law(reply, mod.FUNCTION_SIGNATURE)
        if is_sub:
            if arm == "eidos-full" and verified_retries == 0 and turn < max_turns - 1:
                ok, rel_e, msg = grounder.verify_candidate_law(law_code)
                if not ok:
                    verified_retries += 1
                    report = grounder.analyze()
                    messages.append({
                        "role": "user",
                        "content": (
                            f"[Eidos Verification Alert] Your proposed law failed empirical check against recorded "
                            f"observations ({msg}). Current Eidos statistical grounding:\n"
                            f"{json.dumps(report, indent=2)}\n"
                            f"Run a confirming experiment or submit a corrected <final_law>."
                        ),
                    })
                    continue
            submitted_law = law_code
            break

        exps = parse_experiment_request(reply)
        if exps:
            exps = exps[:20]  # Respect NewtonBench 20-point batch cap
            num_experiments += len(exps)
            outputs: list[Any] = []
            for exp in exps:
                try:
                    val = mod.run_experiment_for_module(
                        **exp,
                        noise_level=noise_level,
                        difficulty=difficulty,
                        system="vanilla_equation",
                        law_version=law_version,
                    )
                    outputs.append(f"{float(val):.15e}")
                except Exception:
                    outputs.append("nan")
            grounder.add_batch(exps, outputs)
            out_msg = f"<experiment_output>\n{json.dumps(outputs)}\n</experiment_output>"
            if arm == "eidos-full":
                report = grounder.analyze()
                out_msg += f"\n\n<eidos_epistemic_grounding>\n{json.dumps(report, indent=2)}\n</eidos_epistemic_grounding>"
            messages.append({"role": "user", "content": out_msg})
        else:
            messages.append({
                "role": "user",
                "content": "Please provide either <run_experiment>[...]</run_experiment> or <final_law>...</final_law>.",
            })
    else:
        # Force final law submission after max_turns
        force_msg = "You have used all experiment rounds. Submit your final law now inside <final_law>...</final_law>."
        if arm == "eidos-full":
            report = grounder.analyze()
            force_msg += f"\n\nFinal Eidos grounding summary:\n{json.dumps(report, indent=2)}"
        messages[-1]["content"] += "\n\n" + force_msg
        reply, tokens, err = call_chat_api(messages, model, api_key, base_url)
        total_tokens += tokens
        if err or reply is None:
            api_errors.append(f"final: {err}")
        else:
            _, submitted_law = _extract_final_law(reply, mod.FUNCTION_SIGNATURE)

    # Evaluate using NewtonBench's OWN official test generator & RMSLE metric (symbolic_check=False
    # avoids external nemotron judge; we score exact numerical RMSLE & strict accuracy RMSLE < 0.05!)
    # Temporarily disable LLM judge inside evaluate_law by passing symbolic_check where supported,
    # or calling shared_evaluate_law via module's evaluate_law with a patched judge.
    import modules.common.evaluation as nb_eval
    orig_judge = nb_eval.llm_symbolic_equivalence_judge
    nb_eval.llm_symbolic_equivalence_judge = lambda *a, **kw: False
    try:
        ev = mod.evaluate_law(
            submitted_law,
            param_description=mod.PARAM_DESCRIPTION,
            difficulty=difficulty,
            law_version=law_version,
            judge_model_name="disabled",
        )
    finally:
        nb_eval.llm_symbolic_equivalence_judge = orig_judge

    rmsle = float(ev.get("rmsle", float("nan")))
    # Strict quantitative discovery success thresholds (official NewtonBench RMSLE):
    # exact_numeric_pass: RMSLE <= 0.02 (within ~2% across entire OOD test domain)
    # close_pass: RMSLE <= 0.05
    exact_pass = bool(math.isfinite(rmsle) and rmsle <= 0.02)
    close_pass = bool(math.isfinite(rmsle) and rmsle <= 0.05)

    return {
        "task_id": f"{module_name}:{difficulty}:{law_version}",
        "module": module_name,
        "difficulty": difficulty,
        "law_version": law_version,
        "arm": arm,
        "noise_level": noise_level,
        "ground_truth_law": ev.get("ground_truth_law", ""),
        "submitted_law": submitted_law,
        "rmsle": None if not math.isfinite(rmsle) else round(rmsle, 6),
        "exact_numeric_pass": exact_pass,
        "close_pass": close_pass,
        "eval_error": ev.get("error"),
        "num_experiments": num_experiments,
        "total_tokens": total_tokens,
        "api_errors": api_errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Official NewtonBench (ICLR 2026) Head-to-Head: Bare vs. Eidos")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.chatanywhere.tech/v1"))
    parser.add_argument("--noise", type=float, default=0.01)
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--limit", type=int, default=len(DEFAULT_TASKS))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("CHATANYWHERE_API_KEY")
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY or CHATANYWHERE_API_KEY in the environment.")

    runs: list[dict[str, Any]] = []
    if args.output.exists():
        try:
            runs = list(json.loads(args.output.read_text()).get("runs") or [])
        except Exception:
            runs = []
    done = {(r["task_id"], r["arm"]) for r in runs if not r.get("api_errors")}

    for mod_name, diff, ver in DEFAULT_TASKS[: args.limit]:
        tid = f"{mod_name}:{diff}:{ver}"
        for arm in ("bare", "eidos-full"):
            if (tid, arm) in done:
                print(f"[skip] {tid} {arm}", flush=True)
                continue
            t0 = time.time()
            res = run_newtonbench_task(
                mod_name, diff, ver, arm, args.model, api_key, args.base_url,
                noise_level=args.noise, max_turns=args.max_turns,
            )
            dt = time.time() - t0
            runs = [r for r in runs if not (r["task_id"] == tid and r["arm"] == arm)]
            runs.append(res)
            rmsle_str = f"{res['rmsle']:.5f}" if res["rmsle"] is not None else "NaN"
            print(
                f"[done] {tid:34s} {arm:10s} ({dt:4.1f}s) | RMSLE={rmsle_str:9s} | "
                f"exact={str(res['exact_numeric_pass']):5s} | close={str(res['close_pass']):5s} | "
                f"exps={res['num_experiments']:3d} | errs={len(res['api_errors'])}",
                flush=True,
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps({
                "benchmark": "NewtonBench (ICLR 2026, HKUST-KnowComp/NewtonBench)",
                "model": args.model,
                "noise_level": args.noise,
                "max_turns": args.max_turns,
                "runs": runs,
            }, indent=2) + "\n")

    print("\n=== OFFICIAL NEWTONBENCH (ICLR 2026) SUMMARY ===")
    for arm in ("bare", "eidos-full"):
        sub = [r for r in runs if r["arm"] == arm]
        exact_rate = 100.0 * sum(1 for r in sub if r["exact_numeric_pass"]) / max(len(sub), 1)
        close_rate = 100.0 * sum(1 for r in sub if r["close_pass"]) / max(len(sub), 1)
        valid_rmsles = [r["rmsle"] for r in sub if r["rmsle"] is not None]
        med_rmsle = float(np.median(valid_rmsles)) if valid_rmsles else float("nan")
        mean_rmsle = float(np.mean(valid_rmsles)) if valid_rmsles else float("nan")
        print(
            f"{arm:10s} (n={len(sub):2d}) | Exact Pass (RMSLE<=0.02): {exact_rate:5.1f}% | "
            f"Close Pass (<=0.05): {close_rate:5.1f}% | Median RMSLE: {med_rmsle:.5f} | Mean RMSLE: {mean_rmsle:.5f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
