#!/usr/bin/env python3
"""Eidos JsonlSubprocessOracle v1 adapter for AI-Feynman / SRBench / LLM-SRBench equations."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

SAFE_MATH: dict[str, Any] = {
    "abs": abs,
    "min": min,
    "max": max,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "exp": math.exp,
    "log": math.log,
    "sqrt": math.sqrt,
    "pi": math.pi,
    "e": math.e,
}


def load_equation_from_csv(csv_path: Path, equation_id: str) -> str:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            fid = (row.get("Filename") or row.get("id") or row.get("name") or "").strip()
            if fid == equation_id:
                formula = (row.get("Formula") or row.get("formula") or row.get("equation") or "").strip()
                if formula:
                    return formula
    raise ValueError(f"Equation {equation_id!r} not found in {csv_path}")


def eval_formula(expr: str, env: dict[str, float]) -> float:
    code = compile(expr.replace("^", "**"), "<feynman_formula>", "eval")
    allowed = set(SAFE_MATH) | set(env)
    for name in code.co_names:
        if name not in allowed:
            raise ValueError(f"Disallowed symbol {name!r} in equation {expr!r}")
    scope = dict(SAFE_MATH)
    scope.update(env)
    return float(eval(code, {"__builtins__": {}}, scope))


def main() -> int:
    parser = argparse.ArgumentParser(description="Eidos JSONL v1 adapter for AI-Feynman / LLM-SRBench")
    parser.add_argument("--csv", type=Path, help="Path to upstream FeynmanEquations.csv or SRBench metadata CSV")
    parser.add_argument("--equation-id", help="Row Filename/id in --csv (e.g. I.14.3)")
    parser.add_argument("--equation", help="Direct formula string (e.g. 'm * g * h')")
    parser.add_argument("--regime-var", help="Optional phase-shift variable for piecewise SRBench evaluation")
    parser.add_argument("--regime-threshold", type=float, default=None)
    parser.add_argument("--alt-equation", help="Formula active when regime_var >= regime_threshold")
    parser.add_argument("--sigma", type=float, default=0.0, help="Additive Gaussian observation noise")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()

    for line in sys.stdin:
        req = json.loads(line)
        qid = req.get("id")
        if req.get("version") != 1:
            print(json.dumps({"version": 1, "id": qid, "error": "unsupported protocol version"}), flush=True)
            continue

        try:
            if args.equation:
                formula = args.equation
            elif args.csv and args.equation_id:
                formula = load_equation_from_csv(args.csv, args.equation_id)
            else:
                raise ValueError("Provide either --equation or (--csv and --equation-id)")

            action = {str(k): float(v) for k, v in (req.get("action") or {}).items()}
            if (
                args.regime_var
                and args.regime_threshold is not None
                and args.alt_equation
                and action.get(args.regime_var, float("-inf")) >= args.regime_threshold
            ):
                formula = args.alt_equation

            y = eval_formula(formula, action)
            if args.sigma > 0.0:
                rng = random.Random(f"{args.seed}:{qid}:{sorted(action.items())}")
                y += rng.gauss(0.0, args.sigma)
                noise: Any = {"Gaussian": {"sigma": args.sigma}}
            else:
                noise = "Exact"
            print(json.dumps({"version": 1, "id": qid, "measurement": {"outcome": y, "noise_model": noise}}, allow_nan=False), flush=True)
        except Exception as exc:
            print(json.dumps({"version": 1, "id": qid, "error": str(exc)}), flush=True)
        if not args.worker:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
