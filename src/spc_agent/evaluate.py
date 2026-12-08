"""Evaluation harness shared by EVERY system (rules, GBM, CNN, LLM, agent).

Any system just writes predictions as JSONL: {"id": ..., "pred": <label>}
(optionally "onset": int). That one contract is what keeps comparisons honest.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from .data import LABELS, Sample


def load_preds(path: str | Path) -> dict[str, dict]:
    with Path(path).open() as f:
        return {r["id"]: r for r in map(json.loads, f)}


def _align(gold: list[Sample], preds: dict[str, dict]):
    missing = [s.id for s in gold if s.id not in preds]
    y = np.array([LABELS.index(s.label) for s in gold])
    # A missing or unparseable prediction counts as wrong, never silently dropped.
    p = np.array(
        [LABELS.index(preds[s.id]["pred"]) if s.id in preds and preds[s.id]["pred"] in LABELS else -1
         for s in gold]
    )
    return y, p, missing


def bootstrap_ci(y, p, metric, n_boot=1000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    n = len(y)
    stats = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        stats.append(metric(y[i], p[i]))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def acc(y, p):
    return float(np.mean(y == p))


def macro_f1(y, p):
    return float(f1_score(y, p, labels=list(range(len(LABELS))), average="macro", zero_division=0))


def evaluate(gold: list[Sample], preds: dict[str, dict]) -> dict:
    y, p, missing = _align(gold, preds)
    per_class = f1_score(y, p, labels=list(range(len(LABELS))), average=None, zero_division=0)
    report = {
        "n": len(y),
        "missing_or_invalid": int(np.sum(p == -1)),
        "accuracy": acc(y, p),
        "accuracy_ci95": bootstrap_ci(y, p, acc),
        "macro_f1": macro_f1(y, p),
        "macro_f1_ci95": bootstrap_ci(y, p, macro_f1),
        "per_class_f1": {lab: round(float(f), 4) for lab, f in zip(LABELS, per_class)},
        "confusion_matrix": confusion_matrix(y, p, labels=list(range(len(LABELS)))).tolist(),
        "labels": LABELS,
    }
    # Onset localization, if the system predicts it (agents should).
    errs = [abs(preds[s.id]["onset"] - s.onset) for s in gold
            if s.onset is not None and s.id in preds and preds[s.id].get("onset") is not None]
    if errs:
        report["onset_mae"] = float(np.mean(errs))
        report["onset_within_3"] = float(np.mean(np.array(errs) <= 3))
    return report


def paired_bootstrap(gold, preds_a, preds_b, n_boot=2000, seed=0) -> dict:
    """Is system B really better than A, or is it noise?
    Returns the accuracy delta (B - A), its 95% CI, and P(B <= A) under resampling."""
    y, pa, _ = _align(gold, preds_a)
    _, pb, _ = _align(gold, preds_b)
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = np.empty(n_boot)
    for k in range(n_boot):
        i = rng.integers(0, n, n)
        deltas[k] = np.mean(pb[i] == y[i]) - np.mean(pa[i] == y[i])
    return {
        "delta_acc": float(np.mean(pb == y) - np.mean(pa == y)),
        "ci95": [float(x) for x in np.quantile(deltas, [0.025, 0.975])],
        "p_b_not_better": float(np.mean(deltas <= 0)),
    }


def format_report(name: str, r: dict) -> str:
    lines = [
        f"== {name} ==",
        f"accuracy  {r['accuracy']:.3f}  (95% CI {r['accuracy_ci95'][0]:.3f}-{r['accuracy_ci95'][1]:.3f})",
        f"macro-F1  {r['macro_f1']:.3f}  (95% CI {r['macro_f1_ci95'][0]:.3f}-{r['macro_f1_ci95'][1]:.3f})",
        f"missing/invalid: {r['missing_or_invalid']} of {r['n']}",
    ]
    if "onset_mae" in r:
        lines.append(f"onset MAE {r['onset_mae']:.2f} pts, within ±3: {r['onset_within_3']:.1%}")
    lines.append("per-class F1: " + ", ".join(f"{k}={v:.2f}" for k, v in r["per_class_f1"].items()))
    return "\n".join(lines)
