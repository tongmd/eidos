#!/usr/bin/env python3
"""Real stochastic Euler-Maruyama ODE/SDE simulator of a cooperative gene regulatory circuit.

Ground-truth computational biology simulator with ZERO closed-form shortcuts:
Every query (inducer, gc_content, temp_c) integrates the coupled transcription-
translation stochastic differential equations for a cooperative activator circuit
and measures steady-state reporter mRNA copy count y in [10, 650] (real O(100) scale!).

Hidden biological parameters (randomized per world seed, unknown to agents):
  - Hill cooperativity n* in [3.2, 5.8]
  - Half-activation dissociation constant K_d* in [2.2, 5.2] uM
  - Optimal GC content gc_opt* in [0.46, 0.62]
  - Max expression amplitude V_max* in [240, 520] copies/cell
  - Basal promoter leakage b* in [12, 36] copies/cell
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class GeneCircuitWorld:
    world_id: str
    seed: int
    hill_n: float
    kd_star: float
    gc_opt: float
    vmax_star: float
    basal_star: float
    temp_sens: float

    @classmethod
    def from_seed(cls, world_id: str, seed: int) -> "GeneCircuitWorld":
        rng = np.random.default_rng(seed)
        return cls(
            world_id=world_id,
            seed=seed,
            hill_n=float(rng.uniform(3.4, 5.6)),
            kd_star=float(rng.uniform(2.3, 5.0)),
            gc_opt=float(rng.uniform(0.47, 0.61)),
            vmax_star=float(rng.uniform(260.0, 500.0)),
            basal_star=float(rng.uniform(14.0, 34.0)),
            temp_sens=float(rng.uniform(0.025, 0.055)),
        )

    def effective_kd(self, gc_content: float, temp_c: float) -> float:
        """Hidden biophysical modulation of effective dissociation threshold."""
        gc_penalty = 1.0 + 3.2 * ((gc_content - self.gc_opt) ** 2)
        temp_factor = math.exp(self.temp_sens * (temp_c - 37.0))
        return self.kd_star * gc_penalty * temp_factor

    def simulate(
        self,
        inducer: float,
        gc_content: float,
        temp_c: float,
        trial_seed: int | None = None,
        steps: int = 320,
        dt: float = 0.05,
    ) -> float:
        """Integrate 2-variable stochastic transcription/protein feedback circuit."""
        inducer = float(np.clip(inducer, 0.05, 14.0))
        gc_content = float(np.clip(gc_content, 0.25, 0.80))
        temp_c = float(np.clip(temp_c, 28.0, 44.0))

        rng = np.random.default_rng(
            self.seed + 4242 if trial_seed is None else trial_seed
        )
        kd_eff = self.effective_kd(gc_content, temp_c)
        deg_m = 0.55  # mRNA degradation rate
        deg_p = 0.35  # Protein degradation rate

        # Start near low basal state
        m = self.basal_star
        p_prot = self.basal_star * 0.8
        samples: list[float] = []
        burn_in = steps // 2
        sqrt_dt = math.sqrt(dt)

        for step in range(steps):
            # Effective activator combines external inducer + mild positive feedback from protein
            u_eff = inducer * (1.0 + 0.14 * (p_prot / (self.vmax_star + 1e-6)))
            ratio = (u_eff / kd_eff) ** self.hill_n
            hill_act = ratio / (1.0 + ratio)
            prod_m = deg_m * (self.basal_star + self.vmax_star * hill_act)
            # Demographic / intrinsic Poisson-scaled Langevin noise
            noise_m = math.sqrt(max(prod_m + deg_m * m, 1.0)) * 0.35 * rng.standard_normal()
            dm = (prod_m - deg_m * m) * dt + noise_m * sqrt_dt
            dp = (deg_p * m - deg_p * p_prot) * dt
            m = max(1.0, m + dm)
            p_prot = max(1.0, p_prot + dp)
            if step >= burn_in:
                samples.append(m)

        return float(np.mean(samples))

    def build_benchmark_grids(self) -> tuple[list[dict[str, float]], list[dict[str, Any]], dict[str, Any]]:
        """Return candidate pool, 36 held-out OOD test points, and intervention task."""
        rng = np.random.default_rng(self.seed + 606)
        candidates: list[dict[str, float]] = []
        for ind in np.linspace(0.6, 10.5, 6):
            for gc in [0.35, 0.50, 0.65, 0.74]:
                for temp in [32.0, 40.0]:
                    candidates.append(
                        {
                            "inducer": round(float(ind + rng.uniform(-0.15, 0.15)), 3),
                            "gc_content": round(float(gc), 3),
                            "temp_c": round(float(temp), 2),
                        }
                    )

        held_out: list[dict[str, Any]] = []
        for idx, (gc, temp) in enumerate(
            [(0.40, 30.0), (0.48, 35.0), (0.55, 37.0), (0.60, 39.0), (0.68, 34.0), (0.72, 42.0)]
        ):
            kd_loc = self.effective_kd(gc, temp)
            ind_grid = np.clip(
                kd_loc * np.array([0.40, 0.78, 0.98, 1.18, 1.65, 2.30]),
                0.2,
                13.5,
            )
            for j, ind in enumerate(ind_grid):
                ind_val = round(float(ind), 3)
                y_true = self.simulate(ind_val, gc, temp, trial_seed=self.seed + 7000 + idx * 10 + j)
                held_out.append(
                    {
                        "x": {"inducer": ind_val, "gc_content": gc, "temp_c": temp},
                        "y_true": y_true,
                        "kd_eff_true": kd_loc,
                    }
                )

        # Real intervention design: unseen promoter (gc=0.58, temp=38.5), hit >= 70% of dynamic range
        gc_int, temp_int = 0.58, 38.5
        target_y = self.basal_star + 0.70 * self.vmax_star
        ind_scan = np.linspace(0.5, 13.0, 52)
        y_scan = [self.simulate(float(u), gc_int, temp_int, trial_seed=self.seed + 9100) for u in ind_scan]
        u_opt = float(next((u for u, y in zip(ind_scan, y_scan) if y >= target_y), ind_scan[-1]))
        intervention = {
            "gc_content": gc_int,
            "temp_c": temp_int,
            "target_y": round(target_y, 2),
            "inducer_opt": round(u_opt, 3),
        }
        return candidates, held_out, intervention
