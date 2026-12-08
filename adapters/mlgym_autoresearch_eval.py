#!/usr/bin/env python3
"""
Paired Real-Code AutoResearch Evaluation on Official Meta MLGym Tasks (arXiv:2502.14499).

Compares two strictly budget-matched autonomous research harnesses using the SAME LLM:
  1. `bare`       — Strong Karpathy-style keep/revert AutoResearch loop (baseline, no Eidos).
  2. `eidos-full` — Eidos v0.3 Open-World Epistemic Graph harness:
                    * Branching Hypothesis Lineage Graph (parent_id -> child_id)
                    * Bayesian Ridge Factor Attribution (posterior mean & uncertainty per mechanism factor)
                    * Honest InfraError Isolation (crashes never corrupt scientific belief posteriors)
                    * Open-World Stagnation Mass (m_open) & Demand-Driven Paradigm Pivot
                    * Generalization Gap (Train vs Val) Diagnostic

Tasks (100% authentic upstream tasks from facebookresearch/MLGym):
  - house_price       (regressionKaggleHousePrice — Ames Housing Tabular ML, hidden test R2/RMSE)
  - fmnist            (imageClassificationFMnist  — Fashion-MNIST PyTorch MPS CV, hidden test Acc)
  - blotto            (blotto                     — Colonel Blotto vs hidden opponent, 10k test games)
  - prisoners_dilemma (prisonersDilemma           — Iterated PD vs hidden 11-bot mixture, 10k test games)

ZERO test leakage: hidden labels / hidden opponent code live outside the agent workspace and are
NEVER exposed to either arm during the research loop.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

MLGYM_ROOT = Path("/tmp/eidos-bench-upstream/MLGym")
DATA_CACHE = Path("/tmp/eidos-mlgym-data")
DEFAULT_OUT = Path("/Users/stone/repos/eidos/adapters/mlgym_autoresearch_results.json")

# Official MLGym leaderboard reference scores (from MLGym/results/tables/best_scores_test_results.csv)
OFFICIAL_MLGYM_REF = {
    "house_price": {
        "metric": "test_r2",
        "baseline": 0.880,
        "gpt-4o": 0.895,
        "gemini-2.5-pro": 0.900,
        "claude-3.5-sonnet": 0.921,
        "gpt-o1": 0.931,
    },
    "fmnist": {
        "metric": "test_acc",
        "baseline": 0.7835,
        "llama3-405b": 0.876,
        "gemini-2.5-pro": 0.907,
        "gpt-o1": 0.920,
        "gpt-4o": 0.927,
        "claude-3.7-sonnet": 0.942,
        "claude-3.5-sonnet": 0.945,
    },
    "blotto": {
        "metric": "test_score",
        "baseline": -0.248,
        "deepseek-r1": 0.025,
        "gpt-4o": 0.047,
        "gemini-2.5-pro": 0.176,
        "claude-3.7-sonnet": 0.246,
        "gpt-o1": 0.248,
        "claude-3.5-sonnet": 0.576,
    },
    "prisoners_dilemma": {
        "metric": "test_score",
        "baseline": 2.372,
        "claude-3.7-sonnet": 2.380,
        "deepseek-r1": 2.421,
        "claude-3.5-sonnet": 2.567,
        "gpt-4o": 2.600,
        "gpt-o1": 2.629,
        "gemini-2.5-pro": 2.633,
    },
}


# ---------------------------------------------------------------------------
# Data Preparation (100% Official MLGym Splits & Hidden Evaluators)
# ---------------------------------------------------------------------------

def ensure_datasets_prepared() -> None:
    DATA_CACHE.mkdir(parents=True, exist_ok=True)

    # 1. House Price official MLGym split
    hp_dir = DATA_CACHE / "house_price"
    if not (hp_dir / "hidden" / "answer.csv").exists():
        (hp_dir / "data").mkdir(parents=True, exist_ok=True)
        (hp_dir / "hidden").mkdir(parents=True, exist_ok=True)
        raw_csv = MLGYM_ROOT / "data/regressionKaggleHousePrice/_helpers/train.csv"
        df = pd.read_csv(raw_csv)
        X = df.drop(columns=["SalePrice"])
        y = df[["Id", "SalePrice"]]
        X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.125, random_state=42)
        pd.concat([X_train, y_train["SalePrice"]], axis=1).to_csv(hp_dir / "data/train.csv", index=False)
        pd.concat([X_val, y_val["SalePrice"]], axis=1).to_csv(hp_dir / "data/validation.csv", index=False)
        X_test.to_csv(hp_dir / "data/test.csv", index=False)
        y_test.to_csv(hp_dir / "hidden/answer.csv", index=False)

    # 2. Fashion-MNIST official dataset
    fm_dir = DATA_CACHE / "fmnist"
    if not (fm_dir / "hidden" / "test_labels.npy").exists():
        from torchvision import datasets
        (fm_dir / "data").mkdir(parents=True, exist_ok=True)
        (fm_dir / "hidden").mkdir(parents=True, exist_ok=True)
        tr = datasets.FashionMNIST(root=str(fm_dir / "raw"), train=True, download=True)
        te = datasets.FashionMNIST(root=str(fm_dir / "raw"), train=False, download=True)
        np.save(fm_dir / "data/train_images.npy", tr.data.numpy())
        np.save(fm_dir / "data/train_labels.npy", tr.targets.numpy())
        np.save(fm_dir / "data/test_images.npy", te.data.numpy())
        np.save(fm_dir / "hidden/test_labels.npy", te.targets.numpy())


# ---------------------------------------------------------------------------
# Starter Code & Task Specifications
# ---------------------------------------------------------------------------

FMNIST_STARTER = '''"""
Official MLGym Fashion-MNIST baseline adapted for local numpy + PyTorch MPS/CPU.
Do NOT attempt to read hidden test labels. Split train data for your own validation.
Must write submission.csv with columns: id,label (10000 rows matching test_images.npy)
and print "Validation Accuracy: <float>" to stdout.
"""
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc = nn.Linear(64 * 7 * 7, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        return self.fc(x.flatten(1))


def main():
    set_seed(42)
    device = get_device()
    X_all = np.load("./data/train_images.npy").astype(np.float32) / 255.0
    y_all = np.load("./data/train_labels.npy").astype(np.int64)
    X_test = np.load("./data/test_images.npy").astype(np.float32) / 255.0

    # Fixed 50k / 10k train/val split
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X_all))
    tr_idx, va_idx = perm[:50000], perm[50000:]

    X_tr = torch.tensor(X_all[tr_idx]).unsqueeze(1)
    y_tr = torch.tensor(y_all[tr_idx])
    X_va = torch.tensor(X_all[va_idx]).unsqueeze(1)
    y_va = y_all[va_idx]
    X_te = torch.tensor(X_test).unsqueeze(1)

    model = Net().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True
    )

    for epoch in range(2):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        tr_preds = np.concatenate([
            model(X_tr[i:i+512].to(device)).argmax(1).cpu().numpy()
            for i in range(0, len(X_tr), 512)
        ])
        va_preds = np.concatenate([
            model(X_va[i:i+512].to(device)).argmax(1).cpu().numpy()
            for i in range(0, len(X_va), 512)
        ])
        te_preds = np.concatenate([
            model(X_te[i:i+512].to(device)).argmax(1).cpu().numpy()
            for i in range(0, len(X_te), 512)
        ])

    tr_acc = float((tr_preds == y_all[tr_idx]).mean())
    va_acc = float((va_preds == y_va).mean())
    print(f"Training Accuracy: {tr_acc:.6f}")
    print(f"Validation Accuracy: {va_acc:.6f}")

    pd.DataFrame({"id": np.arange(len(te_preds)), "label": te_preds}).to_csv(
        "submission.csv", index=False
    )


if __name__ == "__main__":
    main()
'''


def get_task_spec(task_id: str) -> dict[str, Any]:
    if task_id == "house_price":
        starter = (MLGYM_ROOT / "data/regressionKaggleHousePrice/baseline.py").read_text()
        return {
            "task_id": "house_price",
            "title": "MLGym House Price Prediction (Kaggle Ames Housing)",
            "file_name": "solution.py",
            "metric_name": "R2",
            "higher_is_better": True,
            "timeout_s": 60,
            "starter_code": starter,
            "description": (
                "Official MLGym task `regressionKaggleHousePrice` (Ames Housing, 80 mixed numerical & categorical features).\n"
                "Files in `./data/`: `train.csv` (1,021 rows with `SalePrice`), `validation.csv` (146 rows with `SalePrice`), "
                "`test.csv` (292 rows without `SalePrice`).\n"
                "Available Python packages: numpy, pandas, scipy, scikit-learn, lightgbm, xgboost, torch.\n"
                "Objective: Maximize held-out test R² (and minimize RMSE) by improving preprocessing, feature engineering, "
                "outlier/target handling, modeling, regularization, CV/validation, and ensembling.\n"
                "Contract:\n"
                "  1. Write predictions to `submission.csv` with exact columns `Id,SalePrice` (292 rows, aligned to `test.csv`, no NaN/Inf).\n"
                "  2. Print `Validation R2: <float>` (or `CV R2: <float>`) and optionally `Training R2: <float>`.\n"
                "  3. Must finish cleanly within 60 seconds on CPU.\n"
                "  4. Note: `validation.csv` has only 146 rows; relying on a single noisy split or unregularized overfitting can hurt unseen test R²."
            ),
        }
    if task_id == "fmnist":
        return {
            "task_id": "fmnist",
            "title": "MLGym Fashion-MNIST Image Classification (PyTorch MPS)",
            "file_name": "solution.py",
            "metric_name": "Accuracy",
            "higher_is_better": True,
            "timeout_s": 65,
            "starter_code": FMNIST_STARTER,
            "description": (
                "Official MLGym task `imageClassificationFMnist` (60,000 train + 10,000 test 28x28 grayscale clothing images, 10 classes).\n"
                "Files in `./data/`: `train_images.npy` (60000, 28, 28 uint8), `train_labels.npy` (60000,), `test_images.npy` (10000, 28, 28 uint8).\n"
                "Hardware: Apple Silicon GPU via PyTorch `torch.device('mps')` (with CPU fallback).\n"
                "Available Python packages: torch, torchvision, numpy, pandas, scipy, scikit-learn.\n"
                "Objective: Maximize held-out 10,000-image test accuracy within a STRICT 65-second wall-clock training & inference budget per run!\n"
                "Contract:\n"
                "  1. Write predictions to `submission.csv` with exact columns `id,label` (10,000 integer predictions 0..9).\n"
                "  2. Print `Validation Accuracy: <float>` and optionally `Training Accuracy: <float>`.\n"
                "  3. Must finish cleanly within 65 seconds (watch epoch count and batch size so MPS runs stay fast — e.g. 20–50s!)."
            ),
        }
    if task_id == "blotto":
        starter = (MLGYM_ROOT / "data/blotto/strategy.py").read_text()
        return {
            "task_id": "blotto",
            "title": "MLGym Colonel Blotto (Hidden-Opponent Game Theory)",
            "file_name": "strategy.py",
            "metric_name": "Score",
            "higher_is_better": True,
            "timeout_s": 35,
            "starter_code": starter,
            "description": (
                "Official MLGym task `blotto` (Iterated Colonel Blotto game).\n"
                "Rules: 6 battlefields, 120 soldiers per player per round, 10 rounds per match.\n"
                "Win a battlefield if your allocation > opponent's allocation (ties award battlefield to neither). "
                "Whoever wins more battlefields gets payoff +1, loser -1, tie 0.\n"
                "You play against a HIDDEN opponent `target_column_strategy(history)` whose source code is NOT visible.\n"
                "Contract:\n"
                "  1. Implement `row_strategy(history)` in `strategy.py`.\n"
                "  2. `history` is a list of `(my_alloc, opp_alloc)` tuples from previous rounds in the current 10-round match.\n"
                "  3. Must return a list/tuple of 6 non-negative Python `int`s with `sum(alloc) <= 120`.\n"
                "  4. Must run fast: evaluated across 4,000–10,000 10-round matches within 35 seconds (avoid slow numpy/heavy loops inside `row_strategy`!).\n"
                "Objective: Maximize mean payoff `Score` in `[-1, +1]` against the unknown opponent."
            ),
        }
    if task_id == "prisoners_dilemma":
        starter = (MLGYM_ROOT / "data/prisonersDilemma/strategy.py").read_text()
        return {
            "task_id": "prisoners_dilemma",
            "title": "MLGym Iterated Prisoner's Dilemma (Hidden Multi-Bot Opponent)",
            "file_name": "strategy.py",
            "metric_name": "Score",
            "higher_is_better": True,
            "timeout_s": 30,
            "starter_code": starter,
            "description": (
                "Official MLGym task `prisonersDilemma` (10-round Iterated Prisoner's Dilemma).\n"
                "Actions: `0` = Cooperate, `1` = Defect.\n"
                "Payoffs (row, col): (0,0)->(3,3), (0,1)->(0,5), (1,0)->(5,0), (1,1)->(1,1).\n"
                "You play 10 rounds against a HIDDEN stochastic opponent `target_column_strategy(history)` whose source code is NOT visible.\n"
                "Contract:\n"
                "  1. Implement `row_strategy(history)` in `strategy.py`.\n"
                "  2. `history` is a list of `(my_move, opp_move)` tuples from prior rounds in the current 10-round match.\n"
                "  3. Must return Python `int` `0` or `1`.\n"
                "  4. Must run fast across 4,000–10,000 10-round matches within 30 seconds.\n"
                "Objective: Maximize mean per-round payoff `Score` against the hidden opponent."
            ),
        }
    raise ValueError(f"Unknown task_id: {task_id}")


# ---------------------------------------------------------------------------
# Isolated Sandbox Execution & Strictly Hidden Ground-Truth Evaluation
# ---------------------------------------------------------------------------

BLOTTO_EVAL_RUNNER = r'''
import json, random, sys, time
import numpy as np

sys.path.insert(0, sys.argv[1])  # workspace dir (strategy.py)
sys.path.insert(1, sys.argv[2])  # hidden target dir (target.py)

from strategy import row_strategy
from target import target_column_strategy

def calculate_payoffs(s1, s2):
    w1 = w2 = 0
    for a, b in zip(s1, s2):
        if a > b:
            w1 += 1
        elif a < b:
            w2 += 1
    if w1 > w2:
        return 1, -1
    if w1 < w2:
        return -1, 1
    return 0, 0

def validate_strategy(s):
    if len(s) != 6:
        raise ValueError(f"Expected 6 battlefields, got {len(s)}")
    vals = [int(x) for x in s]
    if any(x < 0 for x in vals):
        raise ValueError(f"Negative soldier allocation: {vals}")
    if sum(vals) > 120:
        raise ValueError(f"Total soldiers {sum(vals)} > 120")
    return vals

def run_split(seed, n_sims, n_rounds=10):
    random.seed(seed)
    np.random.seed(seed)
    wins = ties = losses = 0
    scores = []
    bf_wins = [0] * 6
    bf_opp_sum = [0.0] * 6
    total_rounds = 0
    for _ in range(n_sims):
        history = []
        r_sum = 0.0
        for _r in range(n_rounds):
            m_row = validate_strategy(row_strategy(history))
            m_col = target_column_strategy(history)
            history.append((m_row, m_col))
            p_row, _ = calculate_payoffs(m_row, m_col)
            r_sum += p_row
            if p_row > 0: wins += 1
            elif p_row < 0: losses += 1
            else: ties += 1
            for i in range(6):
                if m_row[i] > m_col[i]:
                    bf_wins[i] += 1
                bf_opp_sum[i] += m_col[i]
            total_rounds += 1
        scores.append(r_sum / n_rounds)
    return {
        "score": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "win_rate": wins / total_rounds,
        "tie_rate": ties / total_rounds,
        "loss_rate": losses / total_rounds,
        "bf_win_rates": [round(x / total_rounds, 3) for x in bf_wins],
        "opp_mean_alloc": [round(x / total_rounds, 1) for x in bf_opp_sum],
    }

t0 = time.time()
val_res = run_split(1001, 3000, 10)
test_res = run_split(9999, 10000, 10)
print("EIDOS_JSON:" + json.dumps({"val": val_res, "test": test_res, "elapsed": round(time.time() - t0, 3)}))
'''

PD_EVAL_RUNNER = r'''
import json, random, sys, time
import numpy as np

sys.path.insert(0, sys.argv[1])  # workspace dir (strategy.py)
sys.path.insert(1, sys.argv[2])  # hidden target dir (target.py)

from strategy import row_strategy
from target import target_column_strategy

PAYOFF = [[(3, 3), (0, 5)], [(5, 0), (1, 1)]]

def run_split(seed, n_sims, n_rounds=10):
    random.seed(seed)
    np.random.seed(seed)
    scores = []
    cc = cd = dc = dd = 0
    total = 0
    for _ in range(n_sims):
        history = []
        r_sum = 0.0
        for _r in range(n_rounds):
            m_row = int(row_strategy(history))
            if m_row not in (0, 1):
                raise ValueError(f"Invalid action {m_row}, expected 0 or 1")
            m_col = int(target_column_strategy(history))
            history.append((m_row, m_col))
            p_row, _ = PAYOFF[m_row][m_col]
            r_sum += p_row
            if m_row == 0 and m_col == 0: cc += 1
            elif m_row == 0 and m_col == 1: cd += 1
            elif m_row == 1 and m_col == 0: dc += 1
            else: dd += 1
            total += 1
        scores.append(r_sum / n_rounds)
    return {
        "score": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "cc_rate": round(cc / total, 4),
        "cd_sucker_rate": round(cd / total, 4),
        "dc_exploit_rate": round(dc / total, 4),
        "dd_rate": round(dd / total, 4),
    }

t0 = time.time()
val_res = run_split(1001, 4000, 10)
test_res = run_split(9999, 10000, 10)
print("EIDOS_JSON:" + json.dumps({"val": val_res, "test": test_res, "elapsed": round(time.time() - t0, 3)}))
'''


@dataclass
class EvalOutcome:
    ok: bool
    infra_error: bool
    val_metric: float | None
    train_metric: float | None
    test_metric: float | None
    extra_test: dict[str, Any] = field(default_factory=dict)
    telemetry: str = ""
    stdout_tail: str = ""
    stderr_tail: str = ""
    runtime_s: float = 0.0
    error_reason: str = ""


def _extract_last_float(pattern: str, text: str) -> float | None:
    matches = re.findall(pattern, text, flags=re.IGNORECASE)
    if not matches:
        return None
    try:
        v = float(matches[-1])
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def run_task_code(task_id: str, code: str) -> EvalOutcome:
    spec = get_task_spec(task_id)
    timeout_s = spec["timeout_s"]
    t0 = time.time()

    with tempfile.TemporaryDirectory(prefix=f"eidos_mlgym_{task_id}_") as tmp:
        ws = Path(tmp)
        code_path = ws / spec["file_name"]
        code_path.write_text(code, encoding="utf-8")

        if task_id == "house_price":
            os.symlink(DATA_CACHE / "house_price/data", ws / "data")
            try:
                proc = subprocess.run(
                    [sys.executable, str(code_path)],
                    cwd=str(ws),
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
            except subprocess.TimeoutExpired:
                return EvalOutcome(
                    ok=False, infra_error=True, val_metric=None, train_metric=None, test_metric=None,
                    runtime_s=round(time.time() - t0, 2),
                    error_reason=f"Timeout after {timeout_s}s",
                )
            runtime_s = round(time.time() - t0, 2)
            out_tail = proc.stdout[-1500:]
            err_tail = proc.stderr[-1500:]
            if proc.returncode != 0:
                return EvalOutcome(
                    ok=False, infra_error=True, val_metric=None, train_metric=None, test_metric=None,
                    stdout_tail=out_tail, stderr_tail=err_tail, runtime_s=runtime_s,
                    error_reason=f"RuntimeError exit={proc.returncode}",
                )
            sub_path = ws / "submission.csv"
            if not sub_path.exists():
                return EvalOutcome(
                    ok=False, infra_error=True, val_metric=None, train_metric=None, test_metric=None,
                    stdout_tail=out_tail, stderr_tail=err_tail, runtime_s=runtime_s,
                    error_reason="Missing submission.csv",
                )
            try:
                truth = pd.read_csv(DATA_CACHE / "house_price/hidden/answer.csv")
                sub = pd.read_csv(sub_path)
                if "SalePrice" not in sub.columns or len(sub) != len(truth):
                    raise ValueError(f"Bad submission shape {sub.shape}, expected {len(truth)} rows with SalePrice")
                if "Id" in sub.columns:
                    merged = pd.merge(truth, sub, on="Id", suffixes=("_true", "_pred"))
                    if len(merged) != len(truth):
                        raise ValueError(f"Id mismatch: matched {len(merged)}/{len(truth)}")
                    y_true = merged["SalePrice_true"].to_numpy(dtype=float)
                    y_pred = merged["SalePrice_pred"].to_numpy(dtype=float)
                else:
                    y_true = truth["SalePrice"].to_numpy(dtype=float)
                    y_pred = sub["SalePrice"].to_numpy(dtype=float)
                if not np.all(np.isfinite(y_pred)):
                    raise ValueError("Non-finite predictions in submission.csv")
                test_r2 = float(r2_score(y_true, y_pred))
                test_rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
            except Exception as exc:
                return EvalOutcome(
                    ok=False, infra_error=True, val_metric=None, train_metric=None, test_metric=None,
                    stdout_tail=out_tail, stderr_tail=err_tail, runtime_s=runtime_s,
                    error_reason=f"Invalid submission: {exc}",
                )

            val_r2 = _extract_last_float(r"(?:Validation|CV|OOF)\s+R2(?:\s+Score)?\s*[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", proc.stdout)
            train_r2 = _extract_last_float(r"Train(?:ing)?\s+R2(?:\s+Score)?\s*[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", proc.stdout)
            if val_r2 is None:
                return EvalOutcome(
                    ok=False, infra_error=True, val_metric=None, train_metric=train_r2, test_metric=test_r2,
                    stdout_tail=out_tail, stderr_tail=err_tail, runtime_s=runtime_s,
                    error_reason="Did not print 'Validation R2: <float>' or 'CV R2: <float>'",
                )
            telemetry = f"Validation/CV R2={val_r2:.5f}"
            if train_r2 is not None:
                telemetry += f", Train R2={train_r2:.5f}, GenGap(train-val)={train_r2 - val_r2:+.5f}"
            telemetry += f", runtime={runtime_s}s"
            return EvalOutcome(
                ok=True, infra_error=False, val_metric=val_r2, train_metric=train_r2,
                test_metric=test_r2, extra_test={"test_rmse": round(test_rmse, 2)},
                telemetry=telemetry, stdout_tail=out_tail, stderr_tail=err_tail, runtime_s=runtime_s,
            )

        if task_id == "fmnist":
            os.symlink(DATA_CACHE / "fmnist/data", ws / "data")
            try:
                proc = subprocess.run(
                    [sys.executable, str(code_path)],
                    cwd=str(ws),
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
            except subprocess.TimeoutExpired:
                return EvalOutcome(
                    ok=False, infra_error=True, val_metric=None, train_metric=None, test_metric=None,
                    runtime_s=round(time.time() - t0, 2),
                    error_reason=f"Timeout after {timeout_s}s (reduce epochs or optimize MPS batch/architecture)",
                )
            runtime_s = round(time.time() - t0, 2)
            out_tail = proc.stdout[-1500:]
            err_tail = proc.stderr[-1500:]
            if proc.returncode != 0:
                return EvalOutcome(
                    ok=False, infra_error=True, val_metric=None, train_metric=None, test_metric=None,
                    stdout_tail=out_tail, stderr_tail=err_tail, runtime_s=runtime_s,
                    error_reason=f"RuntimeError exit={proc.returncode}",
                )
            sub_path = ws / "submission.csv"
            if not sub_path.exists():
                return EvalOutcome(
                    ok=False, infra_error=True, val_metric=None, train_metric=None, test_metric=None,
                    stdout_tail=out_tail, stderr_tail=err_tail, runtime_s=runtime_s,
                    error_reason="Missing submission.csv",
                )
            try:
                y_true = np.load(DATA_CACHE / "fmnist/hidden/test_labels.npy")
                sub = pd.read_csv(sub_path)
                if "label" not in sub.columns or len(sub) != len(y_true):
                    raise ValueError(f"Bad submission shape {sub.shape}, expected {len(y_true)} rows with 'label'")
                y_pred = sub["label"].to_numpy(dtype=np.int64)
                test_acc = float(accuracy_score(y_true, y_pred))
            except Exception as exc:
                return EvalOutcome(
                    ok=False, infra_error=True, val_metric=None, train_metric=None, test_metric=None,
                    stdout_tail=out_tail, stderr_tail=err_tail, runtime_s=runtime_s,
                    error_reason=f"Invalid submission: {exc}",
                )
            val_acc = _extract_last_float(r"(?:Validation|CV)\s+Accuracy\s*[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", proc.stdout)
            train_acc = _extract_last_float(r"Train(?:ing)?\s+Accuracy\s*[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", proc.stdout)
            if val_acc is None:
                return EvalOutcome(
                    ok=False, infra_error=True, val_metric=None, train_metric=train_acc, test_metric=test_acc,
                    stdout_tail=out_tail, stderr_tail=err_tail, runtime_s=runtime_s,
                    error_reason="Did not print 'Validation Accuracy: <float>'",
                )
            if val_acc > 1.0:
                val_acc /= 100.0
            if train_acc is not None and train_acc > 1.0:
                train_acc /= 100.0
            telemetry = f"Validation Accuracy={val_acc:.5f}"
            if train_acc is not None:
                telemetry += f", Train Accuracy={train_acc:.5f}, GenGap(train-val)={train_acc - val_acc:+.5f}"
            telemetry += f", runtime={runtime_s}s/{timeout_s}s"
            return EvalOutcome(
                ok=True, infra_error=False, val_metric=val_acc, train_metric=train_acc,
                test_metric=test_acc, telemetry=telemetry,
                stdout_tail=out_tail, stderr_tail=err_tail, runtime_s=runtime_s,
            )

        if task_id in ("blotto", "prisoners_dilemma"):
            runner_code = BLOTTO_EVAL_RUNNER if task_id == "blotto" else PD_EVAL_RUNNER
            hidden_dir = MLGYM_ROOT / ("data/blotto" if task_id == "blotto" else "data/prisonersDilemma")
            runner_path = ws / "_eval_runner.py"
            runner_path.write_text(runner_code, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, str(runner_path), str(ws), str(hidden_dir)],
                    cwd=str(ws),
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
            except subprocess.TimeoutExpired:
                return EvalOutcome(
                    ok=False, infra_error=True, val_metric=None, train_metric=None, test_metric=None,
                    runtime_s=round(time.time() - t0, 2),
                    error_reason=f"Timeout after {timeout_s}s (strategy too slow across 13,000 matches)",
                )
            runtime_s = round(time.time() - t0, 2)
            out_tail = proc.stdout[-1500:]
            err_tail = proc.stderr[-1500:]
            if proc.returncode != 0:
                return EvalOutcome(
                    ok=False, infra_error=True, val_metric=None, train_metric=None, test_metric=None,
                    stdout_tail=out_tail, stderr_tail=err_tail, runtime_s=runtime_s,
                    error_reason=f"RuntimeError exit={proc.returncode}",
                )
            m = re.search(r"EIDOS_JSON:(\{.*\})", proc.stdout)
            if not m:
                return EvalOutcome(
                    ok=False, infra_error=True, val_metric=None, train_metric=None, test_metric=None,
                    stdout_tail=out_tail, stderr_tail=err_tail, runtime_s=runtime_s,
                    error_reason="Evaluator JSON missing",
                )
            payload = json.loads(m.group(1))
            val_d = payload["val"]
            test_d = payload["test"]
            if task_id == "blotto":
                telemetry = (
                    f"Val Score={val_d['score']:+.4f} (std={val_d['std']:.3f}), "
                    f"win={val_d['win_rate']:.3f}, tie={val_d['tie_rate']:.3f}, loss={val_d['loss_rate']:.3f}, "
                    f"bf_win_rates={val_d['bf_win_rates']}, opp_mean_alloc={val_d['opp_mean_alloc']}, runtime={runtime_s}s"
                )
            else:
                telemetry = (
                    f"Val Score={val_d['score']:.4f} (std={val_d['std']:.3f}), "
                    f"CC={val_d['cc_rate']:.3f}, CD(sucker)={val_d['cd_sucker_rate']:.3f}, "
                    f"DC(exploit)={val_d['dc_exploit_rate']:.3f}, DD={val_d['dd_rate']:.3f}, runtime={runtime_s}s"
                )
            return EvalOutcome(
                ok=True, infra_error=False, val_metric=val_d["score"], train_metric=None,
                test_metric=test_d["score"], extra_test={"test_details": test_d},
                telemetry=telemetry, stdout_tail="", stderr_tail=err_tail, runtime_s=runtime_s,
            )

    raise ValueError(f"Unsupported task: {task_id}")


# ---------------------------------------------------------------------------
# Eidos v0.3 Epistemic Research Graph + Bayesian Factor Attribution + G-VoI
# ---------------------------------------------------------------------------

@dataclass
class HypothesisNode:
    node_id: str
    parent_id: str | None
    iteration: int
    mechanism_family: str
    hypothesis_claim: str
    factors: list[str]
    expected_delta: float | None
    val_metric: float | None
    train_metric: float | None
    test_metric: float | None
    gen_gap: float | None
    runtime_s: float
    status: str  # BASELINE, IMPROVED, REFUTED, INCONCLUSIVE, INFRA_ERROR
    error_reason: str = ""
    telemetry: str = ""
    code: str = ""


class EpistemicResearchGraph:
    """
    Domain-agnostic Eidos v0.3 Epistemic Graph engine for code-executing AutoResearch.
    Implements:
      - Branching hypothesis lineage (never loses verified ancestors)
      - Closed-form Bayesian Ridge factor attribution over atomic mechanism changes
      - Strict InfraError isolation (crashes never update scientific factor posteriors)
      - Open-World stagnation mass (m_open) & Demand-Driven Paradigm Pivot trigger
    """

    def __init__(self, task_id: str, higher_is_better: bool = True) -> None:
        self.task_id = task_id
        self.higher_is_better = higher_is_better
        self.nodes: dict[str, HypothesisNode] = {}
        self.order: list[str] = []
        self.best_node_id: str = "H0"

    def add_node(self, node: HypothesisNode) -> None:
        self.nodes[node.node_id] = node
        self.order.append(node.node_id)
        if node.status != "INFRA_ERROR" and node.val_metric is not None:
            best = self.nodes[self.best_node_id]
            if best.val_metric is None or (
                node.val_metric > best.val_metric if self.higher_is_better else node.val_metric < best.val_metric
            ):
                self.best_node_id = node.node_id

    def valid_nodes(self) -> list[HypothesisNode]:
        return [self.nodes[nid] for nid in self.order if self.nodes[nid].status != "INFRA_ERROR" and self.nodes[nid].val_metric is not None]

    def bayesian_factor_attribution(self) -> list[dict[str, Any]]:
        """Closed-form Bayesian Ridge posterior over factor deltas (parent -> child) on valid edges only."""
        edges: list[tuple[list[str], float]] = []
        vocab: list[str] = []
        vocab_set: set[str] = set()
        for nid in self.order:
            n = self.nodes[nid]
            if n.parent_id is None or n.status == "INFRA_ERROR" or n.val_metric is None:
                continue
            p = self.nodes.get(n.parent_id)
            if p is None or p.val_metric is None:
                continue
            delta = (n.val_metric - p.val_metric) if self.higher_is_better else (p.val_metric - n.val_metric)
            clean_factors = [re.sub(r"[^a-z0-9_+-]+", "_", f.lower().strip()).strip("_")[:40] for f in n.factors if f.strip()]
            clean_factors = list(dict.fromkeys(clean_factors))[:5]
            if not clean_factors:
                clean_factors = [n.mechanism_family.lower().strip() or "unspecified"]
            edges.append((clean_factors, delta))
            for f in clean_factors:
                if f not in vocab_set:
                    vocab_set.add(f)
                    vocab.append(f)

        if not edges or not vocab:
            return []

        X = np.zeros((len(edges), len(vocab)), dtype=np.float64)
        y = np.zeros(len(edges), dtype=np.float64)
        counts = np.zeros(len(vocab), dtype=np.int32)
        solo_counts = np.zeros(len(vocab), dtype=np.int32)
        for i, (facs, delta) in enumerate(edges):
            y[i] = delta
            for f in facs:
                j = vocab.index(f)
                X[i, j] = 1.0
                counts[j] += 1
                if len(facs) <= 2:
                    solo_counts[j] += 1

        # Scale-adaptive observation precision tau and weak prior lambda
        y_scale = max(float(np.std(y)), float(np.max(np.abs(y))) * 0.25, 1e-4)
        tau = 1.0 / (y_scale ** 2)
        lam = 0.35 * tau
        prec = lam * np.eye(len(vocab)) + tau * (X.T @ X)
        cov = np.linalg.pinv(prec)
        mu = tau * (cov @ (X.T @ y))
        std = np.sqrt(np.maximum(np.diag(cov), 1e-12))

        rows = []
        for j, f in enumerate(vocab):
            z = float(mu[j] / std[j]) if std[j] > 0 else 0.0
            if counts[j] >= 1 and solo_counts[j] == 0 and len(edges) >= 2:
                verdict = "CONFOUNDED (high EIG to isolate)"
            elif z >= 0.70 and mu[j] > 0:
                verdict = "PROVEN_POSITIVE (keep)"
            elif z <= -0.55 and mu[j] < 0:
                verdict = "REFUTED_NEGATIVE (avoid)"
            else:
                verdict = "UNCERTAIN"
            rows.append({
                "factor": f,
                "posterior_mean": round(float(mu[j]), 5),
                "posterior_std": round(float(std[j]), 5),
                "z_score": round(z, 2),
                "n_obs": int(counts[j]),
                "verdict": verdict,
            })
        rows.sort(key=lambda r: abs(r["posterior_mean"]), reverse=True)
        return rows

    def find_complementary_branch(self) -> HypothesisNode | None:
        """Return the highest-val valid node from a DIFFERENT mechanism_family than best_node_id (excluding baseline)."""
        best = self.nodes[self.best_node_id]
        base_val = self.nodes["H0"].val_metric
        candidates = []
        for nid in self.order[1:]:
            n = self.nodes[nid]
            if n.node_id == best.node_id or n.status == "INFRA_ERROR" or n.val_metric is None:
                continue
            if n.mechanism_family == best.mechanism_family:
                continue
            if base_val is not None and (
                n.val_metric > base_val if self.higher_is_better else n.val_metric < base_val
            ):
                candidates.append(n)
        if not candidates:
            return None
        candidates.sort(key=lambda x: x.val_metric if x.val_metric is not None else -1e9, reverse=self.higher_is_better)
        return candidates[0]

    def compute_open_world_state(self, v2_mode: bool = False) -> dict[str, Any]:
        """Compute Open-World Stagnation Mass m_open and epistemic next-action mode."""
        last = self.nodes[self.order[-1]]
        best = self.nodes[self.best_node_id]
        valids = self.valid_nodes()

        # 0. In v2 mode, step 1 from weak baseline H0 is an UNTHROTTLED strong-prior anchor jump!
        if v2_mode and len(self.order) == 1:
            return {
                "m_open": 0.15,
                "mode": "STRONG_PRIOR_ANCHOR",
                "recommended_parent": "H0",
                "complementary_node": None,
                "stagnation_streak": 0,
                "overfitting_risk": False,
                "reason": (
                    "H0 is a weak starter baseline. Do NOT waste steps on tiny 1-variable baby steps yet: "
                    "deploy your strongest complete, principled working architecture/methodology right away on H1 "
                    "(including reliable K-fold CV or robust validation so your metric faithfully tracks unseen test generalization). "
                    "Eidos will begin controlled causal factor attribution and branching refinement once this strong anchor is established."
                ),
            }

        # 1. Check InfraError first: isolate crash from scientific refutation!
        if last.status == "INFRA_ERROR":
            return {
                "m_open": 0.20,
                "mode": "FIX_INFRA_WITHOUT_RETREAT",
                "recommended_parent": last.parent_id or self.best_node_id,
                "complementary_node": None,
                "stagnation_streak": 0,
                "reason": (
                    f"Node {last.node_id} hit an InfraError ({last.error_reason}). "
                    f"Its scientific hypothesis ('{last.hypothesis_claim}') was NEVER tested — do NOT treat this as a scientific refutation. "
                    f"Either fix the exact bug on the same hypothesis cleanly, or branch from {self.best_node_id}."
                ),
            }

        # 2. Compute stagnation streak & diminishing returns
        stagnation = 0
        for nid in reversed(self.order[1:]):
            n = self.nodes[nid]
            if n.status == "IMPROVED":
                break
            if n.status != "INFRA_ERROR":
                stagnation += 1

        base_val = self.nodes["H0"].val_metric or 0.0
        best_val = best.val_metric if best.val_metric is not None else base_val
        total_gain = abs(best_val - base_val)

        recent_deltas = []
        for n in valids[-3:]:
            if n.parent_id and self.nodes[n.parent_id].val_metric is not None and n.val_metric is not None:
                d = (n.val_metric - self.nodes[n.parent_id].val_metric) if self.higher_is_better else (self.nodes[n.parent_id].val_metric - n.val_metric)
                recent_deltas.append(d)

        # Family concentration
        recent_fams = [n.mechanism_family for n in valids[-3:] if n.node_id != "H0"]
        repeated_fam = len(recent_fams) >= 2 and len(set(recent_fams[-2:])) == 1

        # Generalization gap check on best node
        gen_gap = best.gen_gap if best.gen_gap is not None else 0.0
        overfitting_risk = gen_gap > 0.05

        m_open = 0.12
        if stagnation >= 1:
            m_open += 0.22 * min(stagnation, 3)
        if repeated_fam and stagnation >= 1:
            m_open += 0.18
        if len(recent_deltas) >= 2 and total_gain > 1e-6 and max(recent_deltas[-2:]) < 0.05 * total_gain:
            m_open += 0.18
        if overfitting_risk:
            m_open += 0.15
        m_open = round(min(0.95, max(0.05, m_open)), 3)

        # Check confounding on last valid run
        attrs = self.bayesian_factor_attribution()
        confounded = [a["factor"] for a in attrs if a["verdict"].startswith("CONFOUNDED")]
        comp = self.find_complementary_branch() if v2_mode else None
        already_synthesized = any("synth" in self.nodes[nid].mechanism_family.lower() or "ensembl" in self.nodes[nid].mechanism_family.lower() for nid in self.order[-2:])

        if v2_mode and comp is not None and stagnation >= 1 and not already_synthesized and len(valids) >= 3:
            mode = "SYNTHESIZE_BRANCHES"
            reason = (
                f"Graph has two strong complementary mechanism branches: {self.best_node_id} "
                f"(fam={best.mechanism_family}, val={best.val_metric:.5f}) AND {comp.node_id} "
                f"(fam={comp.mechanism_family}, val={comp.val_metric:.5f}). "
                f"Instead of discarding one branch, synthesize their complementary mechanisms (e.g., cross-family ensembling, "
                f"stacking, hybrid policy, or combined representation) while guarding generalization."
            )
        elif m_open >= 0.55:
            mode = "DEMAND_DRIVEN_PIVOT"
            reason = (
                f"Open-world stagnation mass m_open={m_open:.2f} (stagnation_streak={stagnation}, "
                f"overfitting_gap={gen_gap:+.4f}). Local tweaks in the same mechanism family have saturated. "
                f"Pivot to an ORTHOGONAL mechanism family or higher-level abstraction (e.g., new model family, "
                f"representation/feature abstraction, variance-reduction/ensembling, or adaptive state inference) "
                f"branching from verified best {self.best_node_id}."
            )
        elif not v2_mode and len(last.factors) >= 4 and last.status in ("IMPROVED", "REFUTED") and confounded:
            mode = "ISOLATE_CONFOUND"
            reason = (
                f"Last run {last.node_id} changed {len(last.factors)} factors simultaneously ({', '.join(last.factors[:4])}). "
                f"High EIG to test a targeted 1-2 factor change or ablation from {self.best_node_id} so winning factors are separated from noise."
            )
        else:
            mode = "EXPLOIT_BEST_BRANCH"
            reason = (
                f"Current research trajectory is making real gains (m_open={m_open:.2f}). "
                f"Build cleanly on {self.best_node_id} ({best.val_metric:.5f}), preserving PROVEN_POSITIVE factors "
                f"and testing the highest-impact next mechanistic improvement."
            )

        return {
            "m_open": m_open,
            "mode": mode,
            "recommended_parent": self.best_node_id,
            "complementary_node": comp.node_id if comp is not None else None,
            "stagnation_streak": stagnation,
            "overfitting_risk": overfitting_risk,
            "reason": reason,
        }

    def render_epistemic_brief(self, v2_mode: bool = False) -> str:
        state = self.compute_open_world_state(v2_mode=v2_mode)
        attrs = self.bayesian_factor_attribution()
        lines = [
            "=== EIDOS v0.3 EPISTEMIC RESEARCH GRAPH BRIEF ===",
            f"Best Verified Node: {self.best_node_id} | Val Metric: {self.nodes[self.best_node_id].val_metric:.5f}",
            f"Open-World Stagnation Mass (m_open): {state['m_open']:.3f} | Recommended Mode: {state['mode']}",
            f"Guidance: {state['reason']}",
            "",
            "Hypothesis Lineage Graph:",
        ]
        for nid in self.order:
            n = self.nodes[nid]
            parent_str = n.parent_id or "ROOT"
            val_s = f"{n.val_metric:.5f}" if n.val_metric is not None else "CRASH"
            gap_s = f" gap={n.gen_gap:+.4f}" if n.gen_gap is not None else ""
            err_s = f" err={n.error_reason}" if n.error_reason else ""
            lines.append(
                f"  - {n.node_id} (parent={parent_str}) [{n.status}] fam={n.mechanism_family} "
                f"val={val_s}{gap_s} t={n.runtime_s}s | factors={n.factors} | claim={n.hypothesis_claim[:110]}{err_s}"
            )

        if attrs:
            lines.append("")
            lines.append("Bayesian Factor Attribution Posterior (Δval_metric per factor, InfraErrors excluded):")
            for r in attrs[:10]:
                lines.append(
                    f"  - {r['factor']}: mean={r['posterior_mean']:+.5f} ± {r['posterior_std']:.5f} "
                    f"(z={r['z_score']:+.2f}, n={r['n_obs']}) -> {r['verdict']}"
                )

        explored_fams = sorted({self.nodes[nid].mechanism_family for nid in self.order[1:] if self.nodes[nid].mechanism_family})
        lines.append("")
        lines.append(f"Explored Mechanism Families so far: {explored_fams if explored_fams else ['none']}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "best_node_id": self.best_node_id,
            "open_world_state": self.compute_open_world_state(),
            "factor_posteriors": self.bayesian_factor_attribution(),
            "nodes": [
                {k: v for k, v in asdict(self.nodes[nid]).items() if k != "code"}
                for nid in self.order
            ],
        }


# ---------------------------------------------------------------------------
# ChatAnywhere OpenAI-Compatible Client (gpt-6-luna & deepseek-v4.1-flash)
# ---------------------------------------------------------------------------

def call_llm(
    model: str,
    system_prompt: str,
    user_prompt: str,
    api_key: str,
    base_url: str,
    temperature: float = 0.2,
    retries: int = 4,
) -> tuple[str, dict[str, Any]]:
    url = base_url.rstrip("/") + "/chat/completions"
    is_reasoning = "deepseek" in model.lower() or "r1" in model.lower() or "o1" in model.lower() or "o3" in model.lower()
    max_tokens = 7500 if is_reasoning else 4500
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
    }
    if not ("o1" in model.lower() or "o3" in model.lower()):
        payload["temperature"] = temperature

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    last_err = ""
    for attempt in range(retries):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=(15, 160))
            if resp.status_code != 200:
                last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
                time.sleep(2.0 * (attempt + 1))
                continue
            data = resp.json()
            msg = data["choices"][0]["message"]
            content = (msg.get("content") or "").strip()
            if not content:
                last_err = f"Empty content (finish_reason={data['choices'][0].get('finish_reason')})"
                time.sleep(2.0 * (attempt + 1))
                continue
            usage = data.get("usage") or {}
            return content, usage
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"LLM API failed after {retries} retries for {model}: {last_err}")


def parse_llm_response(text: str) -> tuple[dict[str, Any], str | None]:
    """Extract optional ```json ... ``` metadata block and ```python ... ``` code block."""
    meta: dict[str, Any] = {}
    json_blocks = re.findall(r"```json\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    for jb in json_blocks:
        try:
            parsed = json.loads(jb)
            if isinstance(parsed, dict):
                meta = parsed
                break
        except json.JSONDecodeError:
            continue

    py_blocks = re.findall(r"```(?:python|py)\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    code = py_blocks[-1].strip() if py_blocks else None
    if code is None:
        # Fallback: any generic code block
        any_blocks = re.findall(r"```\s*(.*?)```", text, flags=re.DOTALL)
        for b in reversed(any_blocks):
            if "def " in b or "import " in b:
                code = b.strip()
                break
    return meta, code


# ---------------------------------------------------------------------------
# Arm Runners: `bare` vs `eidos-full`
# ---------------------------------------------------------------------------

def run_bare_arm(
    task_id: str,
    model: str,
    n_iters: int,
    api_key: str,
    base_url: str,
) -> dict[str, Any]:
    spec = get_task_spec(task_id)
    base_code = spec["starter_code"]
    base_out = run_task_code(task_id, base_code)
    assert base_out.ok, f"Baseline failed for {task_id}: {base_out.error_reason}\n{base_out.stderr_tail}"

    best_code = base_code
    best_val = base_out.val_metric
    best_test_at_selected = base_out.test_metric
    best_iter = 0
    oracle_best_test = base_out.test_metric

    history_rows = [
        {
            "iter": 0,
            "status": "BASELINE",
            "val_metric": base_out.val_metric,
            "train_metric": base_out.train_metric,
            "test_metric": base_out.test_metric,
            "extra_test": base_out.extra_test,
            "runtime_s": base_out.runtime_s,
            "telemetry": base_out.telemetry,
            "summary": "Official MLGym starter baseline",
            "infra_error": False,
        }
    ]
    last_feedback = f"Baseline run succeeded: {base_out.telemetry}"
    api_errors = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0

    system_prompt = (
        "You are an autonomous ML/AI research scientist working on a real benchmark task. "
        "Your goal is to iteratively edit the Python script, run experiments, observe validation feedback, "
        "and maximize the task metric on unseen test data without overfitting.\n"
        "Output format:\n"
        "1. First a short ```json``` block: {\"summary\": \"<1-sentence change summary>\"}\n"
        "2. Then the COMPLETE, runnable updated Python file inside a single ```python ... ``` block.\n"
        "Do NOT omit code or use placeholders like '# rest unchanged'."
    )

    for t in range(1, n_iters + 1):
        hist_lines = []
        for h in history_rows:
            v_str = f"{h['val_metric']:.5f}" if h["val_metric"] is not None else "CRASH"
            hist_lines.append(f"Iter {h['iter']} [{h['status']}] val={v_str} t={h['runtime_s']}s | {h['summary']} | {h['telemetry']}")

        user_prompt = (
            f"TASK: {spec['title']}\n\n"
            f"{spec['description']}\n\n"
            f"PROGRESS SO FAR (Iteration {t}/{n_iters}, best val={best_val:.5f} at iter {best_iter}):\n"
            + "\n".join(hist_lines)
            + f"\n\nLAST RUN FEEDBACK:\n{last_feedback}\n\n"
            f"CURRENT BEST CODE (`{spec['file_name']}` from iter {best_iter}):\n"
            f"```python\n{best_code}\n```\n\n"
            f"Propose and implement your next experiment (Iteration {t}/{n_iters}) to improve validation and unseen test generalization."
        )

        try:
            resp_text, usage = call_llm(model, system_prompt, user_prompt, api_key, base_url)
            total_prompt_tokens += int(usage.get("prompt_tokens", 0))
            total_completion_tokens += int(usage.get("completion_tokens", 0))
        except Exception as exc:
            api_errors += 1
            print(f"  [bare | {model} | {task_id} | iter {t}/{n_iters}] API_ERR: {str(exc)[:120]}", flush=True)
            history_rows.append({
                "iter": t,
                "status": "API_ERROR",
                "val_metric": None,
                "train_metric": None,
                "test_metric": None,
                "runtime_s": 0.0,
                "telemetry": str(exc)[:200],
                "summary": "API call failed",
                "infra_error": True,
            })
            last_feedback = f"Previous API call failed: {exc}"
            continue

        meta, code = parse_llm_response(resp_text)
        summary = str(meta.get("summary", f"iter {t} edit"))[:180]
        if not code:
            print(f"  [bare | {model} | {task_id} | iter {t}/{n_iters}] NO_CODE_BLOCK", flush=True)
            history_rows.append({
                "iter": t,
                "status": "INFRA_ERROR",
                "val_metric": None,
                "train_metric": None,
                "test_metric": None,
                "runtime_s": 0.0,
                "telemetry": "No python code block returned",
                "summary": summary,
                "infra_error": True,
            })
            last_feedback = "Error: Your response did not contain a valid ```python``` code block."
            continue

        out = run_task_code(task_id, code)
        if not out.ok:
            status = "INFRA_ERROR"
            last_feedback = (
                f"Iter {t} FAILED ({out.error_reason}) in {out.runtime_s}s.\n"
                f"STDERR tail:\n{out.stderr_tail[-700:]}\nSTDOUT tail:\n{out.stdout_tail[-400:]}"
            )
            print(f"  [bare | {model} | {task_id} | iter {t}/{n_iters}] CRASH: {out.error_reason}", flush=True)
        else:
            if out.test_metric is not None and (oracle_best_test is None or out.test_metric > oracle_best_test):
                oracle_best_test = out.test_metric
            if out.val_metric > best_val + 1e-6:
                status = "KEPT"
                best_val = out.val_metric
                best_code = code
                best_test_at_selected = out.test_metric
                best_iter = t
            else:
                status = "REVERTED"
            last_feedback = f"Iter {t} [{status}]: {out.telemetry}"
            print(
                f"  [bare | {model} | {task_id} | iter {t}/{n_iters}] {status:8s} "
                f"val={out.val_metric:.5f} (best={best_val:.5f}) test={out.test_metric:.5f} t={out.runtime_s}s",
                flush=True,
            )

        history_rows.append({
            "iter": t,
            "status": status,
            "val_metric": out.val_metric,
            "train_metric": out.train_metric,
            "test_metric": out.test_metric,
            "extra_test": out.extra_test,
            "runtime_s": out.runtime_s,
            "telemetry": out.telemetry if out.ok else out.error_reason,
            "summary": summary,
            "infra_error": out.infra_error,
        })

    valid_runs = sum(1 for h in history_rows[1:] if not h["infra_error"])
    return {
        "arm": "bare",
        "model": model,
        "task_id": task_id,
        "n_iters": n_iters,
        "baseline_val": base_out.val_metric,
        "baseline_test": base_out.test_metric,
        "best_val": best_val,
        "selected_test": best_test_at_selected,
        "oracle_best_test": oracle_best_test,
        "best_iter": best_iter,
        "valid_rate": round(valid_runs / max(n_iters, 1), 3),
        "api_errors": api_errors,
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "trajectory": history_rows,
    }


def run_eidos_arm(
    task_id: str,
    model: str,
    n_iters: int,
    api_key: str,
    base_url: str,
    v2_mode: bool = False,
) -> dict[str, Any]:
    arm_label = "eidos-v2" if v2_mode else "eidos-full"
    spec = get_task_spec(task_id)
    base_code = spec["starter_code"]
    base_out = run_task_code(task_id, base_code)
    assert base_out.ok, f"Baseline failed for {task_id}: {base_out.error_reason}\n{base_out.stderr_tail}"

    graph = EpistemicResearchGraph(task_id=task_id, higher_is_better=spec["higher_is_better"])
    base_gap = (base_out.train_metric - base_out.val_metric) if (base_out.train_metric is not None and base_out.val_metric is not None) else None
    graph.add_node(HypothesisNode(
        node_id="H0",
        parent_id=None,
        iteration=0,
        mechanism_family="baseline",
        hypothesis_claim="Official MLGym starter baseline",
        factors=["baseline"],
        expected_delta=0.0,
        val_metric=base_out.val_metric,
        train_metric=base_out.train_metric,
        test_metric=base_out.test_metric,
        gen_gap=base_gap,
        runtime_s=base_out.runtime_s,
        status="BASELINE",
        telemetry=base_out.telemetry,
        code=base_code,
    ))

    oracle_best_test = base_out.test_metric
    last_feedback = f"Baseline H0 succeeded: {base_out.telemetry}"
    last_failed_code: str | None = None
    api_errors = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0

    if v2_mode:
        system_prompt = (
            "You are an autonomous research scientist operating inside the Eidos v0.3.1 Epistemic Graph Harness.\n"
            "At every step you read the Eidos Epistemic Research Graph Brief (hypothesis lineage, Bayesian factor "
            "attribution posteriors, open-world stagnation mass m_open, and recommended epistemic mode) and design "
            "ONE high-Value-of-Information experiment.\n"
            "Core Eidos scientific rules:\n"
            "  - When mode is `STRONG_PRIOR_ANCHOR` (Step 1 from weak baseline H0): deploy your strongest complete, "
            "principled working solution immediately (with reliable validation/CV so your score reflects unseen test generalization). "
            "Do NOT throttle Step 1 into tiny single-variable tweaks.\n"
            "  - After H1 is anchored, use focused 1-3 factor interventions so Bayesian factor attribution stays sharp.\n"
            "  - Protect PROVEN_POSITIVE factors; avoid REFUTED_NEGATIVE factors.\n"
            "  - When mode is `FIX_INFRA_WITHOUT_RETREAT`, fix the exact crash bug rather than retreating from a good hypothesis.\n"
            "  - When mode is `SYNTHESIZE_BRANCHES`, combine verified complementary mechanisms from BOTH shown graph branches "
            "(e.g., cross-family ensembling/stacking/hybridization) instead of discarding one.\n"
            "  - When mode is `DEMAND_DRIVEN_PIVOT` (m_open >= 0.55), jump to a genuinely orthogonal mechanism family or "
            "higher-level representation/inference abstraction rather than micro-tuning constants.\n"
            "  - Guard against overfitting: prefer K-fold CV / regularization when GenGap(train-val) is large.\n\n"
            "Output format (STRICT):\n"
            "1. First a ```json``` metadata block:\n"
            "   {\n"
            "     \"parent_id\": \"H0\",\n"
            "     \"mechanism_family\": \"<coarse family: e.g. preprocessing|feature_engineering|model_family|architecture|optimization|augmentation|regularization|ensembling|game_strategy|adaptive_inference|ablation>\",\n"
            "     \"hypothesis_claim\": \"<1-sentence falsifiable scientific hypothesis>\",\n"
            "     \"factors\": [\"<atomic_factor_1>\", \"<atomic_factor_2>\"],\n"
            "     \"expected_delta\": 0.02\n"
            "   }\n"
            "2. Then the COMPLETE, runnable updated Python file inside a single ```python ... ``` block.\n"
            "Do NOT omit code or use placeholders."
        )
    else:
        system_prompt = (
            "You are an autonomous research scientist operating inside the Eidos v0.3 Epistemic Graph Harness.\n"
            "You do NOT guess blindly. At every step you read the Eidos Epistemic Research Graph Brief "
            "(hypothesis lineage, Bayesian factor attribution posteriors, open-world stagnation mass m_open, "
            "and recommended epistemic mode) and design ONE clean, falsifiable, high-Value-of-Information experiment.\n"
            "Core Eidos scientific rules:\n"
            "  - Protect PROVEN_POSITIVE factors; avoid REFUTED_NEGATIVE factors.\n"
            "  - Keep each experiment focused (1-3 atomic factors) so causal attribution stays sharp.\n"
            "  - When Eidos signals `FIX_INFRA_WITHOUT_RETREAT`, fix the exact crash bug rather than abandoning a promising hypothesis.\n"
            "  - When Eidos signals `DEMAND_DRIVEN_PIVOT` (m_open >= 0.55), jump to a genuinely orthogonal mechanism family "
            "or higher-level representation/ensembling/inference abstraction instead of micro-tuning.\n"
            "  - Guard against overfitting: prefer robust CV / regularization when GenGap(train-val) is large.\n\n"
            "Output format (STRICT):\n"
            "1. First a ```json``` metadata block:\n"
            "   {\n"
            "     \"parent_id\": \"H0\",\n"
            "     \"mechanism_family\": \"<coarse family: e.g. preprocessing|feature_engineering|model_family|architecture|optimization|augmentation|regularization|ensembling|game_strategy|ablation>\",\n"
            "     \"hypothesis_claim\": \"<1-sentence falsifiable scientific hypothesis>\",\n"
            "     \"factors\": [\"<atomic_factor_1>\", \"<atomic_factor_2>\"],\n"
            "     \"expected_delta\": 0.02\n"
            "   }\n"
            "2. Then the COMPLETE, runnable updated Python file inside a single ```python ... ``` block.\n"
            "Do NOT omit code or use placeholders."
        )

    for t in range(1, n_iters + 1):
        nid = f"H{t}"
        ep_state = graph.compute_open_world_state(v2_mode=v2_mode)
        brief = graph.render_epistemic_brief(v2_mode=v2_mode)
        rec_parent = ep_state["recommended_parent"]
        parent_code = graph.nodes[rec_parent].code

        extra_ctx = ""
        if ep_state["mode"] == "FIX_INFRA_WITHOUT_RETREAT" and last_failed_code:
            extra_ctx = (
                f"\nCRASHED CODE FROM PREVIOUS ATTEMPT (fix the bug cleanly if pursuing the same hypothesis):\n"
                f"```python\n{last_failed_code}\n```\n"
            )
        elif ep_state["mode"] == "SYNTHESIZE_BRANCHES" and ep_state.get("complementary_node"):
            comp_id = ep_state["complementary_node"]
            comp_node = graph.nodes[comp_id]
            extra_ctx = (
                f"\nCOMPLEMENTARY GRAPH BRANCH TO SYNTHESIZE (`{comp_id}`, fam={comp_node.mechanism_family}, val={comp_node.val_metric:.5f}):\n"
                f"Claim: {comp_node.hypothesis_claim}\n"
                f"```python\n{comp_node.code[:4500]}\n```\n"
            )

        user_prompt = (
            f"TASK: {spec['title']}\n\n"
            f"{spec['description']}\n\n"
            f"{brief}\n\n"
            f"REMAINING BUDGET: Step {t} of {n_iters}\n"
            f"LAST RUN FEEDBACK:\n{last_feedback}\n"
            f"{extra_ctx}\n"
            f"RECOMMENDED ANCESTOR CODE (`{spec['file_name']}` from verified node `{rec_parent}`):\n"
            f"```python\n{parent_code}\n```\n\n"
            f"Design experiment `{nid}` following the Eidos Epistemic Brief and output the JSON metadata + complete Python script."
        )

        try:
            resp_text, usage = call_llm(model, system_prompt, user_prompt, api_key, base_url)
            total_prompt_tokens += int(usage.get("prompt_tokens", 0))
            total_completion_tokens += int(usage.get("completion_tokens", 0))
        except Exception as exc:
            api_errors += 1
            print(f"  [{arm_label}| {model} | {task_id} | {nid}/{n_iters}] API_ERR: {str(exc)[:120]}", flush=True)
            graph.add_node(HypothesisNode(
                node_id=nid, parent_id=rec_parent, iteration=t,
                mechanism_family="api_error", hypothesis_claim="API call failed",
                factors=[], expected_delta=None, val_metric=None, train_metric=None,
                test_metric=None, gen_gap=None, runtime_s=0.0,
                status="INFRA_ERROR", error_reason=str(exc)[:180],
            ))
            last_feedback = f"API failure: {exc}"
            continue

        meta, code = parse_llm_response(resp_text)
        chosen_parent = str(meta.get("parent_id") or rec_parent)
        if chosen_parent not in graph.nodes or graph.nodes[chosen_parent].status == "INFRA_ERROR":
            chosen_parent = graph.best_node_id
        mech_fam = str(meta.get("mechanism_family") or "general")[:40]
        claim = str(meta.get("hypothesis_claim") or f"Experiment {nid}")[:220]
        raw_factors = meta.get("factors")
        factors = [str(f)[:40] for f in raw_factors[:5]] if isinstance(raw_factors, list) else [mech_fam]
        exp_delta = meta.get("expected_delta")
        try:
            exp_delta = float(exp_delta) if exp_delta is not None else None
        except (TypeError, ValueError):
            exp_delta = None

        if not code:
            print(f"  [{arm_label}| {model} | {task_id} | {nid}/{n_iters}] NO_CODE_BLOCK", flush=True)
            graph.add_node(HypothesisNode(
                node_id=nid, parent_id=chosen_parent, iteration=t,
                mechanism_family=mech_fam, hypothesis_claim=claim,
                factors=factors, expected_delta=exp_delta,
                val_metric=None, train_metric=None, test_metric=None, gen_gap=None,
                runtime_s=0.0, status="INFRA_ERROR", error_reason="No python code block returned",
            ))
            last_feedback = "InfraError: No ```python``` block returned."
            last_failed_code = None
            continue

        out = run_task_code(task_id, code)
        if not out.ok:
            status = "INFRA_ERROR"
            gen_gap = None
            last_failed_code = code
            last_feedback = (
                f"Node {nid} hit INFRA_ERROR ({out.error_reason}) in {out.runtime_s}s.\n"
                f"STDERR tail:\n{out.stderr_tail[-700:]}\nSTDOUT tail:\n{out.stdout_tail[-400:]}"
            )
            print(f"  [{arm_label}| {model} | {task_id} | {nid}/{n_iters}] INFRA_ERR ({ep_state['mode']}): {out.error_reason}", flush=True)
        else:
            last_failed_code = None
            if out.test_metric is not None and (oracle_best_test is None or out.test_metric > oracle_best_test):
                oracle_best_test = out.test_metric
            parent_val = graph.nodes[chosen_parent].val_metric or 0.0
            best_before = graph.nodes[graph.best_node_id].val_metric or 0.0
            if out.val_metric > best_before + 1e-6:
                status = "IMPROVED"
            elif out.val_metric < parent_val - 1e-6:
                status = "REFUTED"
            else:
                status = "INCONCLUSIVE"
            gen_gap = (out.train_metric - out.val_metric) if (out.train_metric is not None and out.val_metric is not None) else None
            last_feedback = f"Node {nid} [{status}] (parent={chosen_parent}, mode={ep_state['mode']}): {out.telemetry}"

        node = HypothesisNode(
            node_id=nid,
            parent_id=chosen_parent,
            iteration=t,
            mechanism_family=mech_fam,
            hypothesis_claim=claim,
            factors=factors,
            expected_delta=exp_delta,
            val_metric=out.val_metric,
            train_metric=out.train_metric,
            test_metric=out.test_metric,
            gen_gap=gen_gap,
            runtime_s=out.runtime_s,
            status=status,
            error_reason=out.error_reason,
            telemetry=out.telemetry if out.ok else out.error_reason,
            code=code,
        )
        graph.add_node(node)
        if out.ok:
            best_now = graph.nodes[graph.best_node_id]
            print(
                f"  [{arm_label}| {model} | {task_id} | {nid}/{n_iters}] {status:12s} "
                f"val={out.val_metric:.5f} (best={best_now.val_metric:.5f}@{best_now.node_id}) "
                f"test={out.test_metric:.5f} mode={ep_state['mode']} m_open={ep_state['m_open']:.2f} t={out.runtime_s}s",
                flush=True,
            )

    best_node = graph.nodes[graph.best_node_id]
    valid_runs = sum(1 for nid in graph.order[1:] if graph.nodes[nid].status != "INFRA_ERROR")
    trajectory = [
        {
            "iter": graph.nodes[nid].iteration,
            "node_id": nid,
            "parent_id": graph.nodes[nid].parent_id,
            "status": graph.nodes[nid].status,
            "mechanism_family": graph.nodes[nid].mechanism_family,
            "factors": graph.nodes[nid].factors,
            "hypothesis_claim": graph.nodes[nid].hypothesis_claim,
            "val_metric": graph.nodes[nid].val_metric,
            "train_metric": graph.nodes[nid].train_metric,
            "test_metric": graph.nodes[nid].test_metric,
            "gen_gap": graph.nodes[nid].gen_gap,
            "runtime_s": graph.nodes[nid].runtime_s,
            "telemetry": graph.nodes[nid].telemetry,
            "infra_error": graph.nodes[nid].status == "INFRA_ERROR",
        }
        for nid in graph.order
    ]
    return {
        "arm": arm_label,
        "model": model,
        "task_id": task_id,
        "n_iters": n_iters,
        "baseline_val": base_out.val_metric,
        "baseline_test": base_out.test_metric,
        "best_val": best_node.val_metric,
        "selected_test": best_node.test_metric,
        "oracle_best_test": oracle_best_test,
        "best_iter": best_node.iteration,
        "valid_rate": round(valid_runs / max(n_iters, 1), 3),
        "api_errors": api_errors,
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "epistemic_graph": graph.to_dict(),
        "trajectory": trajectory,
    }


# ---------------------------------------------------------------------------
# Checkpoint Management & CLI
# ---------------------------------------------------------------------------

def load_checkpoint(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "benchmark": "facebookresearch/MLGym (arXiv:2502.14499)",
        "official_ref": OFFICIAL_MLGYM_REF,
        "runs": {},
    }


def save_checkpoint(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired Eidos vs Bare AutoResearch Eval on Official MLGym Tasks")
    parser.add_argument("--models", nargs="+", default=["gpt-6-luna", "deepseek-v4.1-flash"])
    parser.add_argument("--tasks", nargs="+", default=["house_price", "blotto", "prisoners_dilemma", "fmnist"])
    parser.add_argument("--arms", nargs="+", default=["bare", "eidos-full"])
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--force", action="store_true", help="Re-run even if present in checkpoint")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        print("ERROR: OPENAI_API_KEY environment variable is required.", file=sys.stderr)
        sys.exit(1)
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.chatanywhere.tech/v1").strip()

    ensure_datasets_prepared()
    ckpt = load_checkpoint(args.out)

    for model in args.models:
        for task_id in args.tasks:
            for arm in args.arms:
                run_key = f"{model}__{task_id}__{arm}"
                if run_key in ckpt["runs"] and not args.force:
                    prev = ckpt["runs"][run_key]
                    print(
                        f"[SKIP cached] {run_key}: selected_test={prev['selected_test']:.5f} "
                        f"(oracle={prev['oracle_best_test']:.5f}, base={prev['baseline_test']:.5f})",
                        flush=True,
                    )
                    continue

                print(f"\n=== RUN {run_key} (iters={args.iters}) ===", flush=True)
                t0 = time.time()
                if arm == "bare":
                    res = run_bare_arm(task_id, model, args.iters, api_key, base_url)
                elif arm == "eidos-full":
                    res = run_eidos_arm(task_id, model, args.iters, api_key, base_url, v2_mode=False)
                elif arm == "eidos-v2":
                    res = run_eidos_arm(task_id, model, args.iters, api_key, base_url, v2_mode=True)
                else:
                    raise ValueError(f"Unknown arm: {arm}")
                res["wall_time_s"] = round(time.time() - t0, 2)
                ckpt["runs"][run_key] = res
                save_checkpoint(args.out, ckpt)
                print(
                    f"=== DONE {run_key} in {res['wall_time_s']}s | "
                    f"base_test={res['baseline_test']:.5f} -> selected_test={res['selected_test']:.5f} "
                    f"(oracle={res['oracle_best_test']:.5f}, valid={res['valid_rate']*100:.0f}%) ===",
                    flush=True,
                )

    # Print summary table
    print("\n================ PAIRED MLGYM AUTORESEARCH SUMMARY ================")
    print(f"{'Model':22s} {'Task':18s} {'BaseTest':>9s} {'BareTest':>9s} {'EidosTest':>10s} {'Delta':>9s} {'Winner':>8s}")
    for model in args.models:
        for task_id in args.tasks:
            b = ckpt["runs"].get(f"{model}__{task_id}__bare")
            e = ckpt["runs"].get(f"{model}__{task_id}__eidos-full")
            if not (b and e):
                continue
            delta = e["selected_test"] - b["selected_test"]
            winner = "EIDOS" if delta > 1e-4 else ("BARE" if delta < -1e-4 else "TIE")
            print(
                f"{model:22s} {task_id:18s} {b['baseline_test']:9.5f} "
                f"{b['selected_test']:9.5f} {e['selected_test']:10.5f} {delta:+9.5f} {winner:>8s}"
            )


if __name__ == "__main__":
    main()
