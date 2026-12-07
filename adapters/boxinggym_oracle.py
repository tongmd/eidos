#!/usr/bin/env python3
"""Eidos JsonlSubprocessOracle v1 adapter for BoxingGym (kanishkg/boxing-gym)."""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from typing import Any

ENV_REGISTRY: dict[str, tuple[str, str, float]] = {
    "dugongs": ("boxing_gym.envs.dugongs", "Dugongs", 0.25),
    "location_finding": ("boxing_gym.envs.location_finding", "Signal", 0.5),
    "hyperbolic_temporal_discount": (
        "boxing_gym.envs.hyperbolic_temporal_discount",
        "TemporalDiscount",
        0.0,
    ),
    "lotka_volterra": ("boxing_gym.envs.lotka_volterra", "LotkaVolterra", 0.1),
    "peregrines": ("boxing_gym.envs.peregrines", "Peregrines", 0.2),
    "survival_analysis": ("boxing_gym.envs.survival_analysis", "SurvivalAnalysis", 0.0),
    "irt": ("boxing_gym.envs.irt", "IRT", 0.0),
    "death_process": ("boxing_gym.envs.death_process", "DeathProcess", 0.0),
    "emotion": ("boxing_gym.envs.emotion", "Emotion", 0.0),
    "moral_machines": ("boxing_gym.envs.moral_machines", "MoralMachines", 0.0),
}


def load_env(name: str, seed: int | None) -> tuple[Any, float]:
    if name not in ENV_REGISTRY:
        raise ValueError(f"Unknown BoxingGym env {name!r}; expected one of {sorted(ENV_REGISTRY)}")
    module_name, cls_name, default_sigma = ENV_REGISTRY[name]
    try:
        import numpy as np
        if seed is not None:
            np.random.seed(seed)
    except Exception:
        pass
    try:
        mod = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "boxing_gym is not installed. Clone https://github.com/kanishkg/boxing-gym "
            "and run `pip install -e .` in this Python environment."
        ) from exc
    cls = getattr(mod, cls_name, None)
    if cls is None:
        raise RuntimeError(f"Class {cls_name!r} not found in {module_name}")
    env = cls()
    if hasattr(env, "reset"):
        env.reset()
    return env, default_sigma


def coerce_outcome(raw: Any) -> Any:
    if isinstance(raw, (bool, int, float, str)):
        return raw
    if hasattr(raw, "item"):
        return raw.item()
    if isinstance(raw, (list, tuple)):
        return [coerce_outcome(v) for v in raw]
    if isinstance(raw, dict):
        return {str(k): coerce_outcome(v) for k, v in raw.items()}
    return str(raw)


def main() -> int:
    parser = argparse.ArgumentParser(description="Eidos JSONL v1 adapter for BoxingGym")
    parser.add_argument("--env", default="dugongs", choices=sorted(ENV_REGISTRY))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--sigma", type=float, default=None)
    args = parser.parse_args()

    line = sys.stdin.readline()
    if not line.strip():
        return 0
    req = json.loads(line)
    qid = req.get("id")
    version = req.get("version")
    if version != 1:
        print(json.dumps({"version": 1, "id": qid, "error": f"unsupported protocol version {version}"}))
        return 0

    try:
        env, default_sigma = load_env(args.env, args.seed)
        action = req.get("action") or {}
        if "x" in action and len(action) == 1:
            step_arg = action["x"]
        elif len(action) == 1:
            step_arg = next(iter(action.values()))
        else:
            step_arg = action
        raw_out = env.step(step_arg)
        sigma = default_sigma if args.sigma is None else args.sigma
        noise = "Exact" if sigma <= 0 else {"Gaussian": {"sigma": sigma}}
        print(
            json.dumps(
                {
                    "version": 1,
                    "id": qid,
                    "measurement": {"outcome": coerce_outcome(raw_out), "noise_model": noise},
                }
            )
        )
    except Exception as exc:
        print(json.dumps({"version": 1, "id": qid, "error": str(exc)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
