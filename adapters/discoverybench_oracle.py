#!/usr/bin/env python3
"""Eidos JsonlSubprocessOracle v1 adapter for DiscoveryBench (allenai/discoverybench) CSV tasks."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any


def load_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_float(val: Any) -> float | None:
    try:
        x = float(val)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def filter_rows(rows: list[dict[str, str]], action: dict[str, Any]) -> list[dict[str, str]]:
    col = action.get("filter_col")
    if not col:
        return rows
    op = str(action.get("filter_op", "=="))
    target = action.get("filter_val")
    out = []
    for row in rows:
        raw = row.get(str(col))
        if raw is None:
            continue
        if op == "==":
            if str(raw) == str(target):
                out.append(row)
        elif op in (">", ">=", "<", "<="):
            a, b = parse_float(raw), parse_float(target)
            if a is None or b is None:
                continue
            if (
                (op == ">" and a > b)
                or (op == ">=" and a >= b)
                or (op == "<" and a < b)
                or (op == "<=" and a <= b)
            ):
                out.append(row)
    return out


def compute_stat(rows: list[dict[str, str]], action: dict[str, Any]) -> tuple[float, float]:
    target_col = str(action["target_col"])
    vals = [v for r in rows if (v := parse_float(r.get(target_col))) is not None]
    if not vals:
        raise ValueError(f"No numeric values for column {target_col!r} after filtering")
    metric = str(action.get("metric", "mean"))
    if metric == "mean":
        mean = statistics.fmean(vals)
        se = (statistics.stdev(vals) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
        return mean, se
    if metric == "median":
        return float(statistics.median(vals)), 0.0
    if metric == "count":
        return float(len(vals)), 0.0
    if metric == "corr":
        x_col = str(action["x_col"])
        pairs = [
            (x, y)
            for r in rows
            if (x := parse_float(r.get(x_col))) is not None
            and (y := parse_float(r.get(target_col))) is not None
        ]
        if len(pairs) < 2:
            raise ValueError("Need at least 2 valid pairs for correlation")
        xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
        mx, my = statistics.fmean(xs), statistics.fmean(ys)
        num = sum((x - mx) * (y - my) for x, y in pairs)
        den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
        return (num / den if den > 0 else 0.0), 0.0
    raise ValueError(f"Unsupported metric {metric!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Eidos JSONL v1 adapter for DiscoveryBench CSV datasets")
    parser.add_argument("--csv", type=Path, required=True, help="Path to a DiscoveryBench task CSV file")
    args = parser.parse_args()

    line = sys.stdin.readline()
    if not line.strip():
        return 0
    req = json.loads(line)
    qid = req.get("id")
    if req.get("version") != 1:
        print(json.dumps({"version": 1, "id": qid, "error": "unsupported protocol version"}))
        return 0

    try:
        rows = load_rows(args.csv)
        action = req.get("action") or {}
        subset = filter_rows(rows, action)
        value, se = compute_stat(subset, action)
        noise: Any = {"Gaussian": {"sigma": se}} if se > 0 else "Exact"
        print(json.dumps({"version": 1, "id": qid, "measurement": {"outcome": value, "noise_model": noise}}))
    except Exception as exc:
        print(json.dumps({"version": 1, "id": qid, "error": str(exc)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
