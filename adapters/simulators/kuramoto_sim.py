#!/usr/bin/env python3
"""Real RK4 numerical simulator of the Sakaguchi-Kuramoto coupled oscillator network.

Ground-truth scientific laboratory with ZERO closed-form cheating:
Every experimental query (K, gamma, p) integrates N=64 coupled nonlinear ODEs
forward in time via 4th-order Runge-Kutta and measures the steady-state
synchronization order parameter r_inf in [0, 1].

Hidden environment parameters (randomized per world seed, unknown to agents):
  - frustration alpha* in [0.35, 0.90] rad
  - effective coupling efficiency c* in [0.60, 1.35]
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class KuramotoWorld:
    world_id: str
    seed: int
    n_oscillators: int
    alpha_star: float
    efficiency_star: float
    kappa_c_star: float  # True critical reduced coupling K * p / gamma

    @classmethod
    def from_seed(cls, world_id: str, seed: int) -> "KuramotoWorld":
        rng = np.random.default_rng(seed)
        alpha_star = float(rng.uniform(0.35, 0.88))
        efficiency_star = float(rng.uniform(0.65, 1.35))
        # Theoretical mean-field critical threshold for Lorentzian/Cauchy-like truncated
        # natural frequencies scaled by gamma on an Erdos-Renyi graph of density p:
        # K_eff * p * cos(alpha) / gamma = 2.0  =>  (K * p / gamma)_c = 2.0 / (c* cos(alpha*))
        kappa_c_star = 2.0 / (efficiency_star * math.cos(alpha_star))
        return cls(
            world_id=world_id,
            seed=seed,
            n_oscillators=64,
            alpha_star=alpha_star,
            efficiency_star=efficiency_star,
            kappa_c_star=kappa_c_star,
        )

    def simulate(
        self,
        K: float,
        gamma: float,
        p: float,
        trial_seed: int | None = None,
        steps: int = 240,
        dt: float = 0.08,
    ) -> float:
        """Integrate the N-oscillator Sakaguchi-Kuramoto ODE via RK4."""
        K = float(np.clip(K, 0.05, 12.0))
        gamma = float(np.clip(gamma, 0.15, 2.5))
        p = float(np.clip(p, 0.20, 1.0))

        # Deterministic per-world intrinsic frequencies & topology, with small
        # per-trial initial phase randomness representing real finite-size runs.
        base_rng = np.random.default_rng(self.seed + 101)
        n = self.n_oscillators
        # Quantile-spaced truncated Cauchy natural frequencies (width = gamma)
        u = (np.arange(n) + 0.5) / n
        omega = gamma * np.tan(math.pi * (0.04 + 0.92 * (u - 0.5)))

        # Symmetric sparse coupling matrix with edge probability p
        edge_scores = base_rng.random((n, n))
        edge_scores = 0.5 * (edge_scores + edge_scores.T)
        adj = (edge_scores < p).astype(np.float64)
        np.fill_diagonal(adj, 0.0)

        run_rng = np.random.default_rng(
            self.seed + 7919 if trial_seed is None else trial_seed
        )
        theta = run_rng.uniform(0.0, 2.0 * math.pi, size=n)

        k_eff = (self.efficiency_star * K) / float(n)
        alpha = self.alpha_star
        cos_a = math.cos(alpha)
        sin_a = math.sin(alpha)

        def rhs(th: np.ndarray) -> np.ndarray:
            c = np.cos(th)
            s = np.sin(th)
            # Vectorized O(N^2) matrix-vector product: sum_j A_ij sin(th_j - th_i - alpha)
            # sin(th_j - th_i - alpha) = (s_j c_i - c_j s_i) cos(a) - (c_j c_i + s_j s_i) sin(a)
            ac = adj @ c
            as_ = adj @ s
            sin_diff = as_ * c - ac * s
            cos_diff = ac * c + as_ * s
            return omega + k_eff * (sin_diff * cos_a - cos_diff * sin_a)

        r_samples: list[float] = []
        burn_in = steps // 2
        for step in range(steps):
            k1 = rhs(theta)
            k2 = rhs(theta + 0.5 * dt * k1)
            k3 = rhs(theta + 0.5 * dt * k2)
            k4 = rhs(theta + dt * k3)
            theta = (theta + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)) % (
                2.0 * math.pi
            )
            if step >= burn_in:
                r_val = float(np.abs(np.mean(np.exp(1j * theta))))
                r_samples.append(r_val)

        return float(np.mean(r_samples))

    def build_benchmark_grids(self) -> tuple[list[dict[str, float]], list[dict[str, Any]], dict[str, Any]]:
        """Return candidate experiment pool, held-out OOD test set, and intervention task."""
        rng = np.random.default_rng(self.seed + 303)
        # 48 candidate designs across the 3D control space (K, gamma, p)
        candidates: list[dict[str, float]] = []
        for K in np.linspace(0.4, 7.6, 6):
            for gamma in [0.35, 0.85, 1.45, 1.95]:
                for p in [0.40, 0.85]:
                    candidates.append(
                        {
                            "K": round(float(K + rng.uniform(-0.12, 0.12)), 3),
                            "gamma": round(float(gamma), 3),
                            "p": round(float(p), 3),
                        }
                    )

        # 36 held-out OOD test points at unseen (gamma, p) combinations & broad K sweep
        held_out: list[dict[str, Any]] = []
        for idx, (gamma, p) in enumerate(
            [(0.50, 0.35), (0.65, 0.65), (1.10, 0.55), (1.25, 0.90), (1.65, 0.70), (1.85, 0.95)]
        ):
            k_c_local = self.kappa_c_star * gamma / p
            # Sample both below, near, and above the local transition
            k_grid = np.clip(
                k_c_local * np.array([0.45, 0.82, 1.05, 1.30, 1.75, 2.40]),
                0.25,
                9.5,
            )
            for j, K in enumerate(k_grid):
                K_val = round(float(K), 3)
                y_true = self.simulate(K_val, gamma, p, trial_seed=self.seed + 5000 + idx * 10 + j)
                held_out.append(
                    {
                        "x": {"K": K_val, "gamma": gamma, "p": p},
                        "y_true": y_true,
                        "kappa_true": K_val * p / gamma,
                    }
                )

        # Real intervention design task: unseen network (gamma_new, p_new), achieve r >= 0.72
        # with minimal coupling K (penalizing both under-synchronization and excess K).
        gamma_int, p_int, target_r = 1.15, 0.62, 0.72
        # Scan true simulator finely to know optimal minimal K*
        k_scan = np.linspace(0.5, 10.0, 48)
        r_scan = [self.simulate(float(k), gamma_int, p_int, trial_seed=self.seed + 9000) for k in k_scan]
        k_opt = float(next((k for k, r in zip(k_scan, r_scan) if r >= target_r), k_scan[-1]))
        intervention = {
            "gamma": gamma_int,
            "p": p_int,
            "target_r": target_r,
            "k_opt": round(k_opt, 3),
        }
        return candidates, held_out, intervention
