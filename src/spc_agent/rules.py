"""Nelson rules on an individuals chart, plus a rules-only classifier.

Two jobs:
  1. Baseline 0 — what a textbook SPC check gets you, no learning at all.
  2. A *tool* the LLM agent will call in Stage 3 (keep its output JSON-friendly).
"""
from __future__ import annotations

import numpy as np

from .data import PHASE1, standardize

RULE_NAMES = {
    1: "1 point beyond 3 sigma",
    2: "9 in a row on one side of center",
    3: "6 in a row steadily increasing or decreasing",
    4: "14 in a row alternating up and down",
    5: "2 of 3 beyond 2 sigma, same side",
    6: "4 of 5 beyond 1 sigma, same side",
    7: "15 in a row within 1 sigma",
    8: "8 in a row beyond 1 sigma, either side",
}


def _windows(n: int, w: int):
    return range(0, n - w + 1)


def nelson_rules(series: list[float]) -> list[dict]:
    """Return violations as [{rule, name, start, end}] (end inclusive),
    evaluated on Phase II points only (index >= PHASE1)."""
    z = standardize(series)
    n = len(z)
    out: list[dict] = []

    def add(rule: int, s: int, e: int):
        if e >= PHASE1:
            out.append({"rule": rule, "name": RULE_NAMES[rule], "start": int(s), "end": int(e)})

    for i in range(n):
        if abs(z[i]) > 3:
            add(1, i, i)
    for s in _windows(n, 9):
        w = z[s : s + 9]
        if np.all(w > 0) or np.all(w < 0):
            add(2, s, s + 8)
    for s in _windows(n, 6):
        d = np.diff(z[s : s + 6])
        if np.all(d > 0) or np.all(d < 0):
            add(3, s, s + 5)
    for s in _windows(n, 14):
        d = np.sign(np.diff(z[s : s + 14]))
        if np.all(d != 0) and np.all(d[1:] != d[:-1]):
            add(4, s, s + 13)
    for s in _windows(n, 3):
        w = z[s : s + 3]
        if (w > 2).sum() >= 2 or (w < -2).sum() >= 2:
            add(5, s, s + 2)
    for s in _windows(n, 5):
        w = z[s : s + 5]
        if (w > 1).sum() >= 4 or (w < -1).sum() >= 4:
            add(6, s, s + 4)
    for s in _windows(n, 15):
        if np.all(np.abs(z[s : s + 15]) < 1):
            add(7, s, s + 14)
    for s in _windows(n, 8):
        if np.all(np.abs(z[s : s + 8]) > 1):
            add(8, s, s + 7)
    return out


def rules_classify(series: list[float]) -> str:
    """Hand-written mapping from violated rules to a fault label.
    Deliberately simple: it's the baseline to beat, not the product."""
    v = nelson_rules(series)
    hits = {r["rule"] for r in v}
    n_r1 = sum(1 for r in v if r["rule"] == 1)
    if not hits:
        return "normal"
    if 7 in hits and len(hits) == 1:
        return "stratification"
    if 3 in hits and (2 in hits or 6 in hits):
        return "trend"
    if 2 in hits or 6 in hits:
        return "mean_shift"
    if 4 in hits:
        return "cycle"
    if 8 in hits or 5 in hits:
        return "variance_increase" if n_r1 >= 3 else "cycle"
    if 1 in hits:
        return "outlier" if n_r1 <= 3 else "variance_increase"
    if 3 in hits:
        return "trend"
    return "normal"
