#!/usr/bin/env python3
"""Eidos JsonlSubprocessOracle v1 adapter for BoxingGym (kanishkg/boxing-gym)."""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
import random
import sys
from contextlib import redirect_stdout
from functools import wraps
from typing import Any

ENV_REGISTRY: dict[str, tuple[str, str, float]] = {
    "dugongs": ("boxing_gym.envs.dugongs", "Dugongs", 0.25),
    "location_finding": ("boxing_gym.envs.location_finding", "Signal", 0.5),
    "hyperbolic_temporal_discount": (
        "boxing_gym.envs.hyperbolic_temporal_discount",
        "TemporalDiscount",
        0.0,
    ),
    "lotka_volterra": ("boxing_gym.envs.lotka_volterra", "LotkaVolterra", 0.0),
    "peregrines": ("boxing_gym.envs.peregrines", "Peregrines", 0.2),
    "survival_analysis": ("boxing_gym.envs.survival_analysis", "SurvivalAnalysis", 0.0),
    "irt": ("boxing_gym.envs.irt", "IRT", 0.0),
    "death_process": ("boxing_gym.envs.death_process", "DeathProcess", 0.0),
    "emotion": ("boxing_gym.envs.emotion", "EmotionFromOutcome", 0.0),
    "moral_machines": ("boxing_gym.envs.moral_machines", "MoralMachine", 0.0),
}


def load_env(name: str, seed: int | None) -> tuple[Any, float]:
    if name == "mock":
        return StatefulMock(), 0.0
    if name not in ENV_REGISTRY:
        raise ValueError(f"Unknown BoxingGym env {name!r}; expected one of {sorted(ENV_REGISTRY)}")
    module_name, cls_name, default_sigma = ENV_REGISTRY[name]
    try:
        if seed is not None:
            seed_upstream(seed)
        mod = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"Missing BoxingGym dependency {exc.name!r}. Install upstream BoxingGym "
            "and its requirements in the oracle's Python environment."
        ) from exc
    cls = getattr(mod, cls_name, None)
    if cls is None:
        raise RuntimeError(f"Class {cls_name!r} not found in {module_name}")
    env = cls()
    if hasattr(env, "reset"):
        env.reset()
    return env, default_sigma


def seed_upstream(seed: int) -> None:
    import numpy as np
    import pymc as pm

    random.seed(seed)
    np.random.seed(seed)
    seeds = np.random.default_rng(seed)

    def seeded(draw):
        signature = inspect.signature(draw)

        @wraps(draw)
        def call(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            if bound.arguments.get("random_seed") is None:
                bound.arguments["random_seed"] = int(seeds.integers(0, 2**32 - 1))
            return draw(*bound.args, **bound.kwargs)

        return call

    # BoxingGym omits random_seed on PyMC draws. NumPy's legacy global seed
    # does not seed PyMC's Generator. These wrappers are local to the worker.
    pm.draw = seeded(pm.draw)
    pm.sample_prior_predictive = seeded(pm.sample_prior_predictive)


def step_environment(env: Any, action: dict[str, Any]) -> Any:
    if set(action) == {"query"} and hasattr(env, "run_experiment"):
        outcome, accepted = env.run_experiment(action["query"])
        if not accepted:
            raise ValueError(str(outcome))
        return outcome
    parameters = inspect.signature(env.step).parameters
    if len(parameters) == 1 and len(action) == 1:
        return env.step(next(iter(action.values())))
    return env.step(**action)


def coerce_outcome(raw: Any) -> Any:
    if isinstance(raw, (bool, int, float, str)):
        return raw
    if hasattr(raw, "tolist"):
        return coerce_outcome(raw.tolist())
    if isinstance(raw, (list, tuple)):
        return [coerce_outcome(v) for v in raw]
    if isinstance(raw, dict):
        return {str(k): coerce_outcome(v) for k, v in raw.items()}
    return str(raw)


class StatefulMock:
    """A deterministic episode with an observable turn counter."""
    def __init__(self) -> None:
        self.turn = 0

    def step(self, action: Any) -> float:
        value = float(action)
        result = 2.0 * value + self.turn
        self.turn += 1
        return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Eidos JSONL v1 adapter for BoxingGym")
    parser.add_argument("--env", default="dugongs", choices=[*sorted(ENV_REGISTRY), "mock"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--sigma", type=float, default=None)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    seed = 0 if args.worker and args.seed is None else args.seed
    env = None
    default_sigma = 0.0
    for line in sys.stdin:
        qid = None
        try:
            req = json.loads(line)
            qid = req.get("id")
            if req.get("version") != 1:
                raise ValueError("unsupported protocol version")
            action = req["action"]
            with redirect_stdout(sys.stderr):
                if env is None:
                    env, default_sigma = load_env(args.env, seed)
                outcome = coerce_outcome(step_environment(env, action))
            sigma = default_sigma if args.sigma is None else args.sigma
            if sigma > 0 and type(outcome) in (int, float):
                noise = {"Gaussian": {"sigma": sigma}}
            elif args.sigma is not None and args.sigma > 0:
                raise ValueError("Gaussian noise requires a scalar numeric outcome")
            else:
                noise = "Exact"
            response = {"measurement": {"outcome": outcome, "noise_model": noise}}
            encoded = json.dumps({"version": 1, "id": qid, **response}, allow_nan=False)
        except Exception as exc:
            encoded = json.dumps({"version": 1, "id": qid, "error": str(exc)})
        print(encoded, flush=True)
        if not args.worker:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
