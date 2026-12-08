#!/usr/bin/env python3
"""Blinded 4D Frontier Scientific Discovery Study: Bare LLM vs. Eidos v0.3.

Tests genuine scientific discovery where textbook memorization is IMPOSSIBLE:
Both arms interact with real numerical ODE/SDE simulators (64-oscillator RK4
Sakaguchi-Kuramoto network and stochastic Hill-kinetics Gene Regulatory Circuit)
through BLINDED, RANDOMLY PERMUTED 4-channel control knobs (c0, c1, c2, c3):
  - 3 channels control the hidden physical/biological variables (unknown mapping)
  - 1 channel is an irrelevant distractor/confounder (zero true causal effect)
  - All hidden physical constants (frustration alpha*, efficiency c*, Hill n*,
    K_d*, gc_opt*, V_max* ~ O(100..500)) are randomized per world seed.

Metrics (all strictly quantitative, zero LLM-as-judge):
  1. Held-out OOD Prediction RMSE & R^2 across 36 unseen 4D test conditions
  2. Sample Efficiency Curve (RMSE at 4, 8, 12 simulations + AUC)
  3. Real Simulator-Verified Intervention Design (target hit rate & control regret)
  4. Causal Feature / Distractor & Dimensionless Concept Identification
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from gene_circuit_sim import GeneCircuitWorld
from kuramoto_sim import KuramotoWorld


# ---------------------------------------------------------------------------
# Blinded 4D Scientific Wrapper (Permutes channels + injects distractor)
# ---------------------------------------------------------------------------

class BlindedScientificLab:
    def __init__(self, domain: str, world_id: str, seed: int) -> None:
        self.domain = domain
        self.world_id = world_id
        self.seed = seed
        rng = np.random.default_rng(seed + 77)
        self.world = (
            KuramotoWorld.from_seed(world_id, seed)
            if domain == "kuramoto"
            else GeneCircuitWorld.from_seed(world_id, seed)
        )
        self.raw_keys = (
            ["K", "gamma", "p", "distractor"]
            if domain == "kuramoto"
            else ["inducer", "gc_content", "temp_c", "distractor"]
        )
        # Random permutation mapping blinded channel c0..c3 -> raw physical variable
        perm = list(rng.permutation(4))
        self.blind_keys = ["c0", "c1", "c2", "c3"]
        self.blind_to_raw = {f"c{i}": self.raw_keys[perm[i]] for i in range(4)}
        self.raw_to_blind = {v: k for k, v in self.blind_to_raw.items()}
        self.distractor_channel = self.raw_to_blind["distractor"]
        self.primary_channel = self.raw_to_blind[self.raw_keys[0]]

    def _to_blind(self, raw_dict: dict[str, float], rng: np.random.Generator) -> dict[str, float]:
        full = dict(raw_dict)
        full["distractor"] = round(float(rng.uniform(0.3, 4.5)), 3)
        return {bk: round(float(full[self.blind_to_raw[bk]]), 3) for bk in self.blind_keys}

    def simulate(self, blind_x: dict[str, float], trial_seed: int) -> float:
        raw = {self.blind_to_raw[k]: float(v) for k, v in blind_x.items()}
        if self.domain == "kuramoto":
            return self.world.simulate(raw["K"], raw["gamma"], raw["p"], trial_seed=trial_seed)
        return self.world.simulate(raw["inducer"], raw["gc_content"], raw["temp_c"], trial_seed=trial_seed)

    def build_grids(self) -> tuple[list[dict[str, float]], list[dict[str, Any]], dict[str, Any]]:
        raw_cands, raw_held, raw_inter = self.world.build_benchmark_grids()
        rng = np.random.default_rng(self.seed + 888)
        cands = [self._to_blind(c, rng) for c in raw_cands]
        held = [
            {"x": self._to_blind(h["x"], rng), "y_true": h["y_true"]}
            for h in raw_held
        ]
        # Build intervention task in blinded coordinates
        if self.domain == "kuramoto":
            fixed_raw = {"gamma": raw_inter["gamma"], "p": raw_inter["p"], "distractor": 2.1}
            target_y = raw_inter["target_r"]
            opt_u = raw_inter["k_opt"]
            u_bounds = (0.5, 10.0)
        else:
            fixed_raw = {"gc_content": raw_inter["gc_content"], "temp_c": raw_inter["temp_c"], "distractor": 2.1}
            target_y = raw_inter["target_y"]
            opt_u = raw_inter["inducer_opt"]
            u_bounds = (0.5, 13.0)
        fixed_blind = {self.raw_to_blind[k]: v for k, v in fixed_raw.items()}
        inter = {
            "control_channel": self.primary_channel,
            "control_bounds": u_bounds,
            "fixed_channels": fixed_blind,
            "target_y": round(float(target_y), 3),
            "optimal_control": round(float(opt_u), 3),
        }
        return cands, held, inter


# ---------------------------------------------------------------------------
# Permutation-Invariant, Scale-Invariant Open-World Epistemic Inference Engine
# ---------------------------------------------------------------------------

def _to_mat(records: list[dict[str, float]], keys: list[str]) -> np.ndarray:
    return np.array([[float(r[k]) for k in keys] for r in records], dtype=np.float64)


class BayesianLinear:
    name = "smooth_linear"
    complexity = 1.0

    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        self.xm = X.mean(axis=0)
        self.xs = np.maximum(X.std(axis=0), 1e-6)
        self.ym = float(y.mean())
        self.ys = max(float(y.std()), 1e-4)
        Xn = (X - self.xm) / self.xs
        yn = (y - self.ym) / self.ys
        Phi = np.hstack([np.ones((len(X), 1)), Xn])
        reg = 0.6 * np.eye(Phi.shape[1])
        reg[0, 0] = 1e-4
        self.cov = np.linalg.inv(Phi.T @ Phi + reg)
        self.w = self.cov @ (Phi.T @ yn)
        H = Phi @ self.cov @ Phi.T
        h_diag = np.clip(np.diag(H), 0.0, 0.95)
        loo_err = (yn - Phi @ self.w) / (1.0 - h_diag)
        sig = max(float(np.sqrt(np.mean(loo_err ** 2))), 0.10)
        self.sigma_n = max(float(np.sqrt(np.mean((yn - Phi @ self.w) ** 2) + 0.04)), 0.12)
        self.loo_ll = float(np.sum(-0.5 * np.log(2.0 * math.pi * sig ** 2) - 0.5 * (loo_err / sig) ** 2)) - 0.5 * self.complexity

    def predict(self, Xq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Phi = np.hstack([np.ones((len(Xq), 1)), (Xq - self.xm) / self.xs])
        mu = Phi @ self.w
        var = self.sigma_n ** 2 * (1.0 + np.sum((Phi @ self.cov) * Phi, axis=1))
        return self.ym + self.ys * mu, self.ys * np.sqrt(np.maximum(var, 1e-6))


class BayesianARDGP:
    name = "smooth_ard_gp"
    complexity = 2.0

    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        self.xm = X.mean(axis=0)
        self.xs = np.maximum(X.std(axis=0), 1e-6)
        self.ym = float(y.mean())
        self.ys = max(float(y.std()), 1e-4)
        self.Xn = (X - self.xm) / self.xs
        self.yn = (y - self.ym) / self.ys
        d = X.shape[1]

        def kern(A: np.ndarray, B: np.ndarray, ls: np.ndarray, sf2: float) -> np.ndarray:
            diff = (A[:, None, :] - B[None, :, :]) / ls[None, None, :]
            dist = np.sqrt(np.sum(diff ** 2, axis=-1) + 1e-12)
            s3 = math.sqrt(3.0) * dist
            return sf2 * (1.0 + s3) * np.exp(-s3)

        def neg_mll(theta: np.ndarray) -> float:
            ls = np.exp(np.clip(theta[:d], -1.8, 3.0))
            sf2 = math.exp(float(np.clip(theta[d], -2.5, 2.0)))
            sn2 = math.exp(float(np.clip(theta[d + 1], -6.0, 0.5)))
            K = kern(self.Xn, self.Xn, ls, sf2) + (sn2 + 1e-6) * np.eye(len(self.Xn))
            try:
                L = np.linalg.cholesky(K)
            except np.linalg.LinAlgError:
                return 1e6
            alpha = np.linalg.solve(L.T, np.linalg.solve(L, self.yn))
            mll = -0.5 * float(self.yn @ alpha) - float(np.sum(np.log(np.diag(L)))) - 0.5 * len(self.yn) * math.log(2.0 * math.pi)
            prior = -0.08 * float(np.sum(theta[:d] ** 2)) - 0.1 * (theta[d] ** 2)
            return -(mll + prior)

        init = np.zeros(d + 2)
        init[-1] = -2.2
        res = minimize(neg_mll, init, method="L-BFGS-B", options={"maxiter": 55})
        th = res.x
        self.ls = np.exp(np.clip(th[:d], -1.8, 3.0))
        self.sf2 = math.exp(float(np.clip(th[d], -2.5, 2.0)))
        self.sn2 = math.exp(float(np.clip(th[d + 1], -6.0, 0.5)))
        self._kern = kern
        K = kern(self.Xn, self.Xn, self.ls, self.sf2) + (self.sn2 + 1e-6) * np.eye(len(self.Xn))
        self.L = np.linalg.cholesky(K)
        self.K_inv = np.linalg.solve(self.L.T, np.linalg.solve(self.L, np.eye(len(self.Xn))))
        self.alpha = self.K_inv @ self.yn
        diag_inv = np.maximum(np.diag(self.K_inv), 1e-8)
        loo_m = self.yn - self.alpha / diag_inv
        loo_v = 1.0 / diag_inv
        self.loo_ll = float(np.sum(-0.5 * np.log(2.0 * math.pi * loo_v) - 0.5 * ((self.yn - loo_m) ** 2) / loo_v)) - 0.5 * self.complexity

    def channel_relevance(self, keys: list[str]) -> dict[str, float]:
        # Smaller ARD lengthscale = higher causal relevance
        inv_ls = 1.0 / self.ls
        norm = inv_ls / np.max(inv_ls)
        return {k: round(float(v), 3) for k, v in zip(keys, norm)}

    def predict(self, Xq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Ks = self._kern((Xq - self.xm) / self.xs, self.Xn, self.ls, self.sf2)
        mu = Ks @ self.alpha
        v = np.linalg.solve(self.L, Ks.T)
        var = np.maximum(self.sf2 + self.sn2 - np.sum(v ** 2, axis=0), self.sn2 * 0.5)
        return self.ym + self.ys * mu, self.ys * np.sqrt(var)


class EmergentConcept:
    def __init__(
        self,
        name: str,
        concept_desc: str,
        family: str,
        used_channels: list[str],
        coord_fn,
        params: np.ndarray,
        y_min: float,
        y_scale: float,
        sigma_n: float,
        loo_ll: float,
        complexity: float,
    ) -> None:
        self.name = name
        self.concept_desc = concept_desc
        self.family = family
        self.used_channels = used_channels
        self.coord_fn = coord_fn
        self.params = params
        self.y_min = y_min
        self.y_scale = y_scale
        self.sigma_n = sigma_n
        self.loo_ll = loo_ll
        self.complexity = complexity

    def _eval_n(self, z: np.ndarray, p: np.ndarray) -> np.ndarray:
        zp = np.maximum(z, 1e-6)
        if self.family == "bifurcation":
            b, amp, zc, ep = p
            onset = np.where(zp > zc, np.power(np.maximum(1.0 - zc / zp, 0.0), ep), 0.0)
            return b + amp * onset
        b, amp, zc, hn = p
        ratio = np.power(np.clip(zp / max(zc, 1e-4), 1e-6, 1e4), hn)
        return b + amp * (ratio / (1.0 + ratio))

    def predict(self, Xq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = self.coord_fn(Xq)
        mu = self._eval_n(z, self.params)
        p_hi, p_lo = self.params.copy(), self.params.copy()
        p_hi[2] *= 1.07
        p_lo[2] *= 0.93
        spread = 0.5 * np.abs(self._eval_n(z, p_hi) - self._eval_n(z, p_lo))
        sd = np.sqrt(self.sigma_n ** 2 + spread ** 2)
        return self.y_min + self.y_scale * mu, self.y_scale * sd


def _fit_1d(z: np.ndarray, yn: np.ndarray, family: str) -> tuple[np.ndarray, float, float]:
    zp = np.maximum(z, 1e-6)
    z_med = float(np.median(zp))
    z_lo, z_hi = float(np.percentile(zp, 8)), float(np.percentile(zp, 92))

    def ev(zv: np.ndarray, p: np.ndarray) -> np.ndarray:
        zz = np.maximum(zv, 1e-6)
        if family == "bifurcation":
            b, amp, zc, ep = p
            return b + amp * np.where(zz > zc, np.power(np.maximum(1.0 - zc / zz, 0.0), ep), 0.0)
        b, amp, zc, hn = p
        r = np.power(np.clip(zz / max(zc, 1e-4), 1e-6, 1e4), hn)
        return b + amp * (r / (1.0 + r))

    if family == "bifurcation":
        bounds = [(-0.2, 0.35), (0.25, 1.8), (max(z_lo * 0.4, 1e-4), max(z_hi * 1.4, 1e-3)), (0.30, 0.85)]
        starts = [np.array([0.05, 0.95, z_med * 0.7, 0.5]), np.array([0.05, 0.95, z_med * 1.15, 0.5])]
    else:
        bounds = [(-0.2, 0.35), (0.25, 1.8), (max(z_lo * 0.4, 1e-4), max(z_hi * 1.4, 1e-3)), (1.2, 8.0)]
        starts = [np.array([0.05, 0.95, z_med * 0.85, 3.5]), np.array([0.05, 0.95, z_med * 1.15, 5.2])]

    def fit_s(zs: np.ndarray, ys: np.ndarray, inits: list[np.ndarray]) -> np.ndarray:
        best_p, best_l = inits[0], 1e9
        for init in inits:
            res = minimize(lambda p: float(np.mean((ys - ev(zs, p)) ** 2)) + 1e-3 * float(p[0] ** 2), init, method="L-BFGS-B", bounds=bounds, options={"maxiter": 60})
            if res.fun < best_l:
                best_l, best_p = float(res.fun), res.x
        return best_p

    p_full = fit_s(zp, yn, starts)
    sig_n = max(float(np.sqrt(np.mean((yn - ev(zp, p_full)) ** 2))), 0.045)
    n = len(zp)
    loo_e = np.zeros(n)
    for i in range(n):
        m = np.ones(n, dtype=bool)
        m[i] = False
        pi = fit_s(zp[m], yn[m], [p_full])
        loo_e[i] = yn[i] - float(ev(np.array([zp[i]]), pi)[0])
    sig_loo = max(float(np.sqrt(np.mean(loo_e ** 2))), 0.05)
    loo_ll = float(np.sum(-0.5 * np.log(2.0 * math.pi * sig_loo ** 2) - 0.5 * (loo_e / sig_loo) ** 2))
    return p_full, sig_n, loo_ll


def search_permutation_invariant_concepts(
    X: np.ndarray,
    y: np.ndarray,
    keys: list[str],
    gp_relevance: dict[str, float],
) -> list[EmergentConcept]:
    """Search ALL Buckingham-Pi monomial collapses across all d channels (permutation-invariant!)
    plus interior-optimum modulated switches on the most relevant channels."""
    if len(X) < 6:
        return []
    y_min = float(np.min(y))
    y_scale = max(float(np.max(y) - y_min), 1e-4)
    yn = (y - y_min) / y_scale
    d = X.shape[1]
    pos = np.all(X > 0.0, axis=0)
    ry = np.argsort(np.argsort(yn)).astype(np.float64)

    # Enumerate ALL non-trivial monomial ratios e in {-1, 0, 1}^d (up to sign flip z <-> 1/z)
    seen: set[tuple[int, ...]] = set()
    scored: list[tuple[float, tuple[int, ...], str, Any, list[str], float]] = []
    for exps in itertools.product([-1, 0, 1], repeat=d):
        if all(e == 0 for e in exps):
            continue
        if any(e != 0 and not pos[j] for j, e in enumerate(exps)):
            continue
        neg = tuple(-e for e in exps)
        if exps in seen or neg in seen:
            continue
        seen.add(exps)

        # Evaluate z and orient sign so Spearman correlation with y is POSITIVE
        zv = np.ones(len(X), dtype=np.float64)
        for j, e in enumerate(exps):
            if e == 1:
                zv = zv * np.maximum(X[:, j], 1e-6)
            elif e == -1:
                zv = zv / np.maximum(X[:, j], 1e-6)
        if np.std(zv) < 1e-8:
            continue
        rz = np.argsort(np.argsort(zv)).astype(np.float64)
        corr = float(np.corrcoef(rz, ry)[0, 1])
        oriented = exps if corr >= 0 else neg
        score = abs(corr)

        num = [keys[j] for j, e in enumerate(oriented) if e == 1]
        den = [keys[j] for j, e in enumerate(oriented) if e == -1]
        label = (" * ".join(num) if num else "1") + (f" / ({' * '.join(den)})" if den else "")
        used = [keys[j] for j, e in enumerate(oriented) if e != 0]
        comp = 2.0 + 0.35 * len(used)

        def make_fn(ev=oriented):
            def fn(Xm: np.ndarray) -> np.ndarray:
                out = np.ones(len(Xm), dtype=np.float64)
                for j, e in enumerate(ev):
                    if e == 1:
                        out = out * np.maximum(Xm[:, j], 1e-6)
                    elif e == -1:
                        out = out / np.maximum(Xm[:, j], 1e-6)
                return out
            return fn

        scored.append((score, oriented, label, make_fn(), used, comp))

    scored.sort(key=lambda t: t[0], reverse=True)
    discovered: list[EmergentConcept] = []
    for _, _, label, fn, used, comp in scored[:3]:
        zv = fn(X)
        for fam in ("bifurcation", "hill_switch"):
            p, sig_n, loo_ll = _fit_1d(zv, yn, fam)
            discovered.append(
                EmergentConcept(
                    name=f"concept_{fam}({label})",
                    concept_desc=f"z = {label} ({fam}, threshold z_c ≈ {p[2]:.3f})",
                    family=fam,
                    used_channels=used,
                    coord_fn=fn,
                    params=p,
                    y_min=y_min,
                    y_scale=y_scale,
                    sigma_n=sig_n,
                    loo_ll=loo_ll - 0.5 * comp,
                    complexity=comp,
                )
            )

    # Also test a general modulated switch using top-3 ARD-relevant channels (permutation-invariant!)
    if len(X) >= 8 and d >= 3:
        ranked_idx = sorted(range(d), key=lambda j: gp_relevance[keys[j]], reverse=True)
        # Primary driving channel = highest single-channel |Spearman corr| among top-2 ARD channels
        single_corrs = []
        for j in ranked_idx[:2]:
            rj = np.argsort(np.argsort(X[:, j])).astype(np.float64)
            single_corrs.append((abs(float(np.corrcoef(rj, ry)[0, 1])), j))
        single_corrs.sort(reverse=True)
        p0 = single_corrs[0][1]
        others = [j for j in ranked_idx if j != p0][:2]
        if pos[p0] and len(others) == 2:
            p1, p2 = others[0], others[1]
            # Try both assignments of (quadratic optimum vs exponential drift) on (p1, p2)
            for qa, ea in ((p1, p2), (p2, p1)):
                x0_med = float(np.median(X[:, p0]))
                q_lo, q_hi = float(np.min(X[:, qa])), float(np.max(X[:, qa]))
                q_span = max(q_hi - q_lo, 1e-4)
                e_med = float(np.median(X[:, ea]))
                e_std = max(float(np.std(X[:, ea])), 1e-4)
                bounds = [
                    (-0.15, 0.3),
                    (0.3, 1.6),
                    (max(x0_med * 0.25, 0.1), max(x0_med * 1.8, 1.0)),
                    (1.5, 7.5),
                    (0.0, 5.0),
                    (q_lo, q_hi),
                    (-1.2, 1.2),
                ]
                init = np.array([0.05, 0.95, x0_med * 0.75, 4.0, 1.0, 0.5 * (q_lo + q_hi), 0.15])

                def ev_mod(Xm: np.ndarray, p: np.ndarray, p0_=p0, qa_=qa, ea_=ea, qs_=q_span, em_=e_med, es_=e_std) -> np.ndarray:
                    b, amp, zc, hn, w1, c1, w2 = p
                    mod = (1.0 + w1 * (((Xm[:, qa_] - c1) / qs_) ** 2)) * np.exp(w2 * ((Xm[:, ea_] - em_) / es_))
                    ze = np.maximum(Xm[:, p0_], 1e-6) / np.maximum(mod, 1e-4)
                    r = np.power(np.clip(ze / max(zc, 1e-4), 1e-6, 1e4), hn)
                    return b + amp * (r / (1.0 + r))

                def fit_m(Xs: np.ndarray, ys: np.ndarray, st: np.ndarray) -> np.ndarray:
                    res = minimize(
                        lambda p: float(np.mean((ys - ev_mod(Xs, p)) ** 2)) + 2e-3 * (p[4] ** 2) + 5e-3 * (p[6] ** 2),
                        st,
                        method="L-BFGS-B",
                        bounds=bounds,
                        options={"maxiter": 75},
                    )
                    return res.x

                pf = fit_m(X, yn, init)
                sig_n = max(float(np.sqrt(np.mean((yn - ev_mod(X, pf)) ** 2))), 0.045)
                n = len(X)
                cv_e = np.zeros(n)
                for i in range(n):
                    m = np.ones(n, dtype=bool)
                    m[i] = False
                    pi = fit_m(X[m], yn[m], pf)
                    cv_e[i] = yn[i] - float(ev_mod(X[i : i + 1], pi)[0])
                sig_cv = max(float(np.sqrt(np.mean(cv_e ** 2))), 0.05)
                loo_ll = float(np.sum(-0.5 * np.log(2.0 * math.pi * sig_cv ** 2) - 0.5 * (cv_e / sig_cv) ** 2)) - 2.2
                b, amp, zc, hn, w1, c1, w2 = pf
                used = [keys[p0], keys[qa], keys[ea]]

                def make_cf(p0_=p0, qa_=qa, ea_=ea, w1_=w1, c1_=c1, qs_=q_span, w2_=w2, em_=e_med, es_=e_std):
                    def cf(Xm: np.ndarray) -> np.ndarray:
                        mod = (1.0 + w1_ * (((Xm[:, qa_] - c1_) / qs_) ** 2)) * np.exp(w2_ * ((Xm[:, ea_] - em_) / es_))
                        return np.maximum(Xm[:, p0_], 1e-6) / np.maximum(mod, 1e-4)
                    return cf

                discovered.append(
                    EmergentConcept(
                        name=f"concept_modulated_switch({keys[p0]}|{keys[qa]},{keys[ea]})",
                        concept_desc=(
                            f"z = {keys[p0]} modulated by interior optimum on {keys[qa]} (≈{c1:.2f}) "
                            f"and drift on {keys[ea]} (Hill n≈{hn:.1f}, z_c≈{zc:.2f})"
                        ),
                        family="hill_switch",
                        used_channels=used,
                        coord_fn=make_cf(),
                        params=np.array([b, amp, zc, hn]),
                        y_min=y_min,
                        y_scale=y_scale,
                        sigma_n=sig_n,
                        loo_ll=loo_ll,
                        complexity=4.0,
                    )
                )

    discovered.sort(key=lambda m: m.loo_ll, reverse=True)
    return discovered[:2]


class BlindEidosBrain:
    def __init__(self, keys: list[str]) -> None:
        self.keys = keys
        self.models: list[Any] = []
        self.weights = np.array([])
        self.open_world_mass = 0.5
        self.abstraction_certificate: dict[str, Any] | None = None
        self.channel_relevance: dict[str, float] = {}

    def update(self, history: list[dict[str, Any]]) -> dict[str, Any]:
        if len(history) < 3:
            self.models = []
            self.weights = np.array([])
            return {"open_world_mass": 0.5, "abstraction_triggered": False, "active_models": []}
        X = _to_mat([h["x"] for h in history], self.keys)
        y = np.array([float(h["y"]) for h in history], dtype=np.float64)
        lin = BayesianLinear(X, y)
        gp = BayesianARDGP(X, y)
        self.channel_relevance = gp.channel_relevance(self.keys)
        models: list[Any] = [lin, gp]

        mu_lin, _ = lin.predict(X)
        lin_r2 = 1.0 - float(np.mean((y - mu_lin) ** 2)) / max(float(np.var(y)), 1e-8)
        self.open_world_mass = float(np.clip(1.0 - max(lin_r2, 0.0), 0.05, 0.95))
        self.abstraction_certificate = None

        if len(history) >= 6 and (self.open_world_mass > 0.22 or (gp.loo_ll - lin.loo_ll) > 3.0):
            concepts = search_permutation_invariant_concepts(X, y, self.keys, self.channel_relevance)
            best_base = max(lin.loo_ll, gp.loo_ll)
            for c in concepts:
                if c.loo_ll > lin.loo_ll + 1.0:
                    models.append(c)
                    if c.loo_ll >= best_base - 1.5 and self.abstraction_certificate is None:
                        self.abstraction_certificate = {
                            "concept": c.concept_desc,
                            "used_channels": c.used_channels,
                            "dropped_channels": [k for k in self.keys if k not in c.used_channels],
                            "loo_ll_gain_vs_linear": round(c.loo_ll - lin.loo_ll, 2),
                            "loo_ll_vs_gp": round(c.loo_ll - gp.loo_ll, 2),
                            "passed_fidelity_gate": True,
                        }

        loos = np.array([m.loo_ll for m in models], dtype=np.float64)
        w = np.exp(0.55 * (loos - np.max(loos)))
        self.weights = w / np.sum(w)
        self.models = models
        return {
            "open_world_mass": round(self.open_world_mass, 3),
            "channel_relevance_ard": self.channel_relevance,
            "abstraction_triggered": self.abstraction_certificate is not None,
            "abstraction_certificate": self.abstraction_certificate,
            "active_models": [
                {"name": m.name, "weight": round(float(wt), 3), "loo_ll": round(float(m.loo_ll), 2)}
                for m, wt in zip(self.models, self.weights)
            ],
        }

    def predict(self, records: list[dict[str, float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Xq = _to_mat(records, self.keys)
        if not self.models:
            return np.zeros(len(Xq)), np.ones(len(Xq)), np.zeros(len(Xq))
        mus = np.stack([m.predict(Xq)[0] for m in self.models], axis=0)
        vs = np.stack([m.predict(Xq)[1] ** 2 for m in self.models], axis=0)
        w = self.weights[:, None]
        mean = np.sum(w * mus, axis=0)
        between = np.sum(w * ((mus - mean[None, :]) ** 2), axis=0)
        within = np.sum(w * vs, axis=0)
        return mean, np.sqrt(np.maximum(within + between, 1e-8)), np.sqrt(np.maximum(between, 0.0))

    def rank_candidates(self, candidates: list[dict[str, float]], used: set[int], history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        avail = [(i, c) for i, c in enumerate(candidates) if i not in used]
        if not avail:
            return []
        if len(history) < 3 or not self.models:
            Xa = _to_mat([c for _, c in avail], self.keys)
            Xn = (Xa - Xa.mean(axis=0)) / np.maximum(Xa.std(axis=0), 1e-6)
            if not history:
                sc = -np.linalg.norm(Xn, axis=1)
            else:
                Xo = _to_mat([h["x"] for h in history], self.keys)
                Xon = (Xo - Xa.mean(axis=0)) / np.maximum(Xa.std(axis=0), 1e-6)
                sc = np.min(np.linalg.norm(Xn[:, None, :] - Xon[None, :, :], axis=-1), axis=1)
            out = [{"index": idx, "input": c, "eig_score": round(float(sc[p]), 3), "why_it_matters": "Initial space-filling design across 4D control space."} for p, (idx, c) in enumerate(avail)]
            out.sort(key=lambda r: r["eig_score"], reverse=True)
            return out[:5]
        mu, sd, dis = self.predict([c for _, c in avail])
        noise = max(float(np.std([h["y"] for h in history])) * 0.08, 1e-4)
        eig = 0.5 * np.log2(1.0 + (sd ** 2 + 2.0 * (dis ** 2)) / (noise ** 2))
        out = []
        for p, (idx, c) in enumerate(avail):
            out.append({
                "index": idx,
                "input": c,
                "eig_score": round(float(eig[p]), 3),
                "pred_mean": round(float(mu[p]), 4),
                "pred_std": round(float(sd[p]), 4),
                "why_it_matters": (
                    f"High mechanism disagreement (±{dis[p]:.3g}) / uncertainty (±{sd[p]:.3g}); ~{eig[p]:.2f} bits."
                    if dis[p] > 0.3 * sd[p]
                    else f"High posterior spread (±{sd[p]:.3g}); ~{eig[p]:.2f} bits."
                ),
            })
        out.sort(key=lambda r: r["eig_score"], reverse=True)
        return out[:5]

    def solve_intervention(self, control_key: str, fixed: dict[str, float], grid: np.ndarray, target_y: float) -> dict[str, Any]:
        recs = [{control_key: float(v), **fixed} for v in grid]
        mu, sd, _ = self.predict(recs)
        z = (mu - target_y) / np.maximum(sd, 1e-6)
        probs = 0.5 * (1.0 + np.array([math.erf(float(zv) / math.sqrt(2.0)) for zv in z]))
        hits = np.where(probs >= 0.65)[0]
        i = int(hits[0]) if len(hits) > 0 else int(np.argmax(probs))
        return {
            "recommended_control": round(float(grid[i]), 3),
            "predicted_y": round(float(mu[i]), 3),
            "predicted_std": round(float(sd[i]), 3),
            "prob_meet_target": round(float(probs[i]), 3),
        }


# ---------------------------------------------------------------------------
# Live `agy` caller
# ---------------------------------------------------------------------------

def _parse_json(text: str) -> dict[str, Any] | None:
    try:
        v = json.loads(text)
        if isinstance(v, dict):
            return v
    except Exception:
        pass
    for block in text.split("```")[1::2]:
        b = block.strip()
        if b.startswith("json"):
            b = b[4:].strip()
        try:
            v = json.loads(b)
            if isinstance(v, dict):
                return v
        except Exception:
            pass
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                v, _ = json.JSONDecoder().raw_decode(text[i:])
                if isinstance(v, dict):
                    return v
            except Exception:
                continue
    return None


def call_agy(prompt_obj: dict[str, Any], model: str, timeout_s: int = 120) -> tuple[dict[str, Any] | None, str | None]:
    prompt_text = (
        "You are an experimental scientist discovering an unknown physical/biological system from noisy numerical simulations. "
        "Control channels c0, c1, c2, c3 are blinded; one channel may be an irrelevant distractor, and the others may interact nonlinearly or undergo sharp regime transitions. "
        "Do NOT use tools or files. Return ONLY valid JSON matching response_schema.\n"
        + json.dumps(prompt_obj, separators=(",", ":"))
    )
    cmd = [
        "agy",
        "--dangerously-skip-permissions",
        "--disable-slash-commands",
        "--effort",
        "low",
        "--model",
        model,
        "--output-format",
        "text",
        f"--print={prompt_text}",
    ]
    for attempt in range(2):
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
            if proc.returncode != 0:
                if attempt == 0:
                    time.sleep(2.0)
                    continue
                return None, f"agy exit {proc.returncode}: {(proc.stderr or proc.stdout).strip()[:200]}"
            parsed = _parse_json(proc.stdout.strip())
            if parsed is not None:
                return parsed, None
            if attempt == 0:
                continue
            return None, f"invalid JSON: {proc.stdout.strip()[:200]}"
        except subprocess.TimeoutExpired:
            if attempt == 0:
                continue
            return None, f"timeout {timeout_s}s"
    return None, "unknown error"


def run_blind_campaign(lab: BlindedScientificLab, arm: str, budget: int, model: str, mock: bool) -> dict[str, Any]:
    candidates, held_out, inter = lab.build_grids()
    brain = BlindEidosBrain(lab.blind_keys)
    history: list[dict[str, Any]] = []
    used: set[int] = set()
    checkpoints: dict[int, dict[str, float]] = {}
    api_failures: list[str] = []
    eidos_state: dict[str, Any] = {}

    y_true = np.array([h["y_true"] for h in held_out], dtype=np.float64)
    y_var = max(float(np.var(y_true)), 1e-8)

    for step in range(1, budget + 1):
        if arm == "eidos-full":
            eidos_state = brain.update(history)
            ranked = brain.rank_candidates(candidates, used, history)
        else:
            ranked = []

        avail = [{"index": i, **candidates[i]} for i in range(len(candidates)) if i not in used]
        if mock:
            idx = ranked[0]["index"] if arm == "eidos-full" else avail[(step * 7) % len(avail)]["index"]
        else:
            prompt: dict[str, Any] = {
                "phase": "select_next_simulation",
                "step": step,
                "budget": budget,
                "history": [{"step": h["step"], **h["x"], "y": round(h["y"], 4)} for h in history],
                "all_available_candidates": avail,
                "response_schema": {"next_index": "integer from all_available_candidates", "rationale": "short string"},
            }
            if arm == "eidos-full":
                prompt["eidos_epistemic_graph"] = eidos_state
                prompt["eidos_top5_eig_recommendations"] = ranked
            resp, err = call_agy(prompt, model)
            if err or resp is None or not isinstance(resp.get("next_index"), int) or resp["next_index"] in used or not (0 <= resp["next_index"] < len(candidates)):
                if err:
                    api_failures.append(f"step {step}: {err}")
                idx = ranked[0]["index"] if (arm == "eidos-full" and ranked) else avail[0]["index"]
            else:
                idx = int(resp["next_index"])

        used.add(idx)
        x_ch = candidates[idx]
        y_obs = lab.simulate(x_ch, lab.seed + 1000 + step)
        history.append({"step": step, "index": idx, "x": x_ch, "y": y_obs})

        if step in (4, 8, budget):
            if arm == "eidos-full":
                eidos_state = brain.update(history)
                bma_mu, bma_sd, _ = brain.predict([h["x"] for h in held_out])
            else:
                bma_mu, bma_sd = None, None

            if mock:
                preds = bma_mu if arm == "eidos-full" else np.full(len(held_out), float(np.mean([h["y"] for h in history])))
            else:
                ep: dict[str, Any] = {
                    "phase": "predict_held_out",
                    "observations": [{**h["x"], "y": round(h["y"], 4)} for h in history],
                    "held_out_inputs": [{"id": i, **h["x"]} for i, h in enumerate(held_out)],
                    "instructions": f"Predict y for ALL {len(held_out)} held_out_inputs in exact order 0..{len(held_out)-1}.",
                    "response_schema": {"predictions": ["number"], "suspected_distractor_channel": "c0|c1|c2|c3 or null"},
                }
                if arm == "eidos-full":
                    assert bma_mu is not None and bma_sd is not None
                    ep["eidos_epistemic_graph"] = eidos_state
                    ep["eidos_bma_posterior_predictive"] = [
                        {"id": i, "mean": round(float(bma_mu[i]), 4), "std": round(float(bma_sd[i]), 4)}
                        for i in range(len(held_out))
                    ]
                    ep["instructions"] += " Use Eidos's LOO-certified Bayesian model-averaged predictions and channel relevance as quantitative grounding."
                resp, err = call_agy(ep, model)
                if err or resp is None or not isinstance(resp.get("predictions"), list) or len(resp["predictions"]) != len(held_out):
                    if err:
                        api_failures.append(f"predict@{step}: {err}")
                    else:
                        api_failures.append(f"predict@{step}: bad prediction count")
                    preds = bma_mu if (arm == "eidos-full" and bma_mu is not None) else np.full(len(held_out), float(np.mean([h["y"] for h in history])))
                    suspected_dist = None
                else:
                    preds = np.array([float(v) for v in resp["predictions"]], dtype=np.float64)
                    suspected_dist = resp.get("suspected_distractor_channel")

            rmse = float(np.sqrt(np.mean((preds - y_true) ** 2)))
            r2 = float(1.0 - float(np.mean((preds - y_true) ** 2)) / y_var)
            checkpoints[step] = {"ood_rmse": round(rmse, 4), "ood_r2": round(r2, 4)}
            if step == budget and not mock:
                final_suspected_dist = suspected_dist
            elif step == budget:
                rel = eidos_state.get("channel_relevance_ard") or {}
                final_suspected_dist = min(rel, key=rel.get) if rel else None

    # Intervention test
    ctrl_key = inter["control_channel"]
    lo, hi = inter["control_bounds"]
    grid = np.linspace(lo, hi, 96)
    eidos_inter = brain.solve_intervention(ctrl_key, inter["fixed_channels"], grid, inter["target_y"]) if arm == "eidos-full" else None
    if mock:
        prop_u = eidos_inter["recommended_control"] if (arm == "eidos-full" and eidos_inter) else float(np.median(grid))
    else:
        ip: dict[str, Any] = {
            "phase": "design_intervention",
            "observations": [{**h["x"], "y": round(h["y"], 4)} for h in history],
            "fixed_channels": inter["fixed_channels"],
            "tunable_channel": ctrl_key,
            "bounds": [lo, hi],
            "goal": f"Choose MINIMAL {ctrl_key} in [{lo}, {hi}] so output y >= {inter['target_y']} at fixed_channels.",
            "response_schema": {"proposed_control": "number", "reasoning": "short string"},
        }
        if arm == "eidos-full":
            ip["eidos_epistemic_graph"] = eidos_state
            ip["eidos_intervention_oracle"] = eidos_inter
        resp, err = call_agy(ip, model)
        if err or resp is None or not isinstance(resp.get("proposed_control"), (int, float)):
            if err:
                api_failures.append(f"intervention: {err}")
            prop_u = eidos_inter["recommended_control"] if (arm == "eidos-full" and eidos_inter) else float(np.median(grid))
        else:
            prop_u = float(np.clip(float(resp["proposed_control"]), lo, hi))

    actual_y = lab.simulate({ctrl_key: prop_u, **inter["fixed_channels"]}, lab.seed + 9999)
    target_met = actual_y >= inter["target_y"] * 0.96
    opt_u = inter["optimal_control"]
    regret = (
        abs(prop_u - opt_u) / max(opt_u, 1e-3)
        if target_met
        else 1.0 + (inter["target_y"] - actual_y) / max(inter["target_y"], 1e-3) + abs(prop_u - opt_u) / max(opt_u, 1e-3)
    )

    distractor_found = (final_suspected_dist == lab.distractor_channel)
    if arm == "eidos-full" and not distractor_found:
        # Also record whether Eidos ARD itself ranked the true distractor lowest
        rel = eidos_state.get("channel_relevance_ard") or {}
        ard_min = min(rel, key=rel.get) if rel else None
    else:
        ard_min = final_suspected_dist

    return {
        "world_id": lab.world_id,
        "domain": lab.domain,
        "arm": arm,
        "budget": budget,
        "true_mapping": lab.blind_to_raw,
        "true_distractor": lab.distractor_channel,
        "predicted_distractor": final_suspected_dist,
        "distractor_identified": bool(distractor_found),
        "eidos_ard_lowest_channel": ard_min if arm == "eidos-full" else None,
        "checkpoints": checkpoints,
        "final_ood_rmse": checkpoints[budget]["ood_rmse"],
        "final_ood_r2": checkpoints[budget]["ood_r2"],
        "sample_efficiency_auc_rmse": round(float(np.mean([checkpoints[k]["ood_rmse"] for k in sorted(checkpoints)])), 4),
        "intervention": {
            "control_channel": ctrl_key,
            "proposed_control": round(prop_u, 3),
            "optimal_control": opt_u,
            "target_y": inter["target_y"],
            "actual_simulated_y": round(actual_y, 3),
            "target_met": bool(target_met),
            "control_regret": round(float(regret), 4),
        },
        "eidos_final_state": eidos_state if arm == "eidos-full" else None,
        "api_failures": api_failures,
        "history": history,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Blinded 4D Frontier Discovery: Bare vs. Eidos")
    parser.add_argument("--domain", choices=["kuramoto", "gene", "all"], default="all")
    parser.add_argument("--worlds", type=int, default=3)
    parser.add_argument("--world-index", type=int, default=None, help="Run only a single 0-based world index")
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--model", default="gemini-4-hydrogen-low")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    domains = ["kuramoto", "gene"] if args.domain == "all" else [args.domain]
    results: list[dict[str, Any]] = []
    if args.output.exists():
        try:
            results = list(json.loads(args.output.read_text()).get("runs") or [])
        except Exception:
            results = []
    done = {(r["world_id"], r["arm"]) for r in results if not r.get("api_failures")}

    indices = [args.world_index] if args.world_index is not None else list(range(args.worlds))
    for dom in domains:
        for wi in indices:
            seed = (101 if dom == "kuramoto" else 201) + wi * 37
            wid = f"blind-{dom}-w{wi + 1}"
            lab = BlindedScientificLab(dom, wid, seed)
            for arm in ("bare", "eidos-full"):
                if (wid, arm) in done:
                    print(f"[skip] {wid} {arm}", flush=True)
                    continue
                t0 = time.time()
                print(f"[run ] {wid} arm={arm} (true dist={lab.distractor_channel}, map={lab.blind_to_raw})", flush=True)
                res = run_blind_campaign(lab, arm, args.budget, args.model, args.mock)
                dt = time.time() - t0
                results = [r for r in results if not (r["world_id"] == wid and r["arm"] == arm)]
                results.append(res)
                print(
                    f"[done] {wid} {arm} ({dt:.1f}s): RMSE={res['final_ood_rmse']:.4f} R2={res['final_ood_r2']:.4f} "
                    f"dist_ok={res['distractor_identified']} hit={res['intervention']['target_met']} "
                    f"regret={res['intervention']['control_regret']:.3f} errs={len(res['api_failures'])}",
                    flush=True,
                )
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps({"model": args.model, "budget": args.budget, "mock": args.mock, "runs": results}, indent=2) + "\n")

    print("\n=== BLINDED 4D FRONTIER DISCOVERY SUMMARY ===")
    for dom in domains:
        b = [r for r in results if r["domain"] == dom and r["arm"] == "bare"]
        e = [r for r in results if r["domain"] == dom and r["arm"] == "eidos-full"]
        if not b or not e:
            continue
        br, er = float(np.mean([r["final_ood_rmse"] for r in b])), float(np.mean([r["final_ood_rmse"] for r in e]))
        br2, er2 = float(np.mean([r["final_ood_r2"] for r in b])), float(np.mean([r["final_ood_r2"] for r in e]))
        breg, ereg = float(np.mean([r["intervention"]["control_regret"] for r in b])), float(np.mean([r["intervention"]["control_regret"] for r in e]))
        bhit, ehit = float(np.mean([r["intervention"]["target_met"] for r in b])), float(np.mean([r["intervention"]["target_met"] for r in e]))
        bdist, edist = float(np.mean([r["distractor_identified"] for r in b])), float(np.mean([r["distractor_identified"] for r in e]))
        pct = 100.0 * (br - er) / max(br, 1e-8)
        print(
            f"{dom:10s} | RMSE: bare={br:.4f} -> eidos={er:.4f} ({pct:+.1f}%) | "
            f"R2: {br2:.3f} -> {er2:.3f} | DistID: {bdist:.0%} -> {edist:.0%} | "
            f"Hit: {bhit:.0%} -> {ehit:.0%} | Regret: {breg:.3f} -> {ereg:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
