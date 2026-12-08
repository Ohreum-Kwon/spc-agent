"""Synthetic control-chart data with injected, known faults.

Each sample is an individuals (I) chart of LENGTH points:
  * points [0, PHASE1) are always in control: the "Phase I" reference window
  * a fault (or none) starts at `onset`, somewhere in [ONSET_MIN, ONSET_MAX]

Ground truth comes from what we *injected*, not from any rule set, so the
Nelson-rules baseline is a real baseline that learned models can beat.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

LENGTH = 60
PHASE1 = 20
ONSET_MIN, ONSET_MAX = 25, 45

LABELS = [
    "normal",
    "mean_shift",
    "trend",
    "cycle",
    "outlier",
    "variance_increase",
    "stratification",
]
LABEL2ID = {name: i for i, name in enumerate(LABELS)}


@dataclass
class Sample:
    id: str
    series: list[float]
    label: str
    onset: int | None          # index where the fault starts; None for normal
    mu: float                  # true in-control mean (hidden from models)
    sigma: float               # true in-control std  (hidden from models)
    params: dict = field(default_factory=dict)


def _inject(rng: np.random.Generator, label: str, noise: np.ndarray, onset: int):
    """Return (z-scored series, params) with the fault applied from `onset`."""
    z = noise.copy()
    n = LENGTH - onset
    t = np.arange(n)
    p: dict = {}
    sign = rng.choice([-1.0, 1.0])

    if label == "mean_shift":
        p["delta_sigma"] = float(sign * rng.uniform(1.0, 3.0))
        z[onset:] += p["delta_sigma"]
    elif label == "trend":
        p["slope_sigma_per_pt"] = float(sign * rng.uniform(0.08, 0.3))
        z[onset:] += p["slope_sigma_per_pt"] * t
    elif label == "cycle":
        p["amplitude_sigma"] = float(rng.uniform(1.5, 3.0))
        p["period"] = float(rng.uniform(4, 12))
        phase = rng.uniform(0, 2 * np.pi)
        z[onset:] += p["amplitude_sigma"] * np.sin(2 * np.pi * t / p["period"] + phase)
    elif label == "outlier":
        k = int(rng.integers(1, 4))
        idx = onset + rng.choice(n, size=k, replace=False)
        mags = rng.choice([-1.0, 1.0], size=k) * rng.uniform(3.5, 6.0, size=k)
        z[idx] += mags
        p["indices"] = sorted(int(i) for i in idx)
    elif label == "variance_increase":
        p["sigma_mult"] = float(rng.uniform(2.0, 3.5))
        z[onset:] *= p["sigma_mult"]
    elif label == "stratification":
        p["sigma_mult"] = float(rng.uniform(0.15, 0.35))
        z[onset:] *= p["sigma_mult"]
    elif label != "normal":
        raise ValueError(f"unknown label {label}")
    return z, p


def make_sample(rng: np.random.Generator, label: str, idx: int) -> Sample:
    mu = float(rng.uniform(5, 100))
    sigma = float(mu * rng.uniform(0.005, 0.05))
    noise = rng.standard_normal(LENGTH)
    onset = int(rng.integers(ONSET_MIN, ONSET_MAX + 1))
    z, params = _inject(rng, label, noise, onset)
    series = (mu + sigma * z).round(4).tolist()
    return Sample(
        id=f"s{idx:06d}",
        series=series,
        label=label,
        onset=None if label == "normal" else onset,
        mu=round(mu, 4),
        sigma=round(sigma, 4),
        params=params,
    )


def generate(n: int, seed: int) -> list[Sample]:
    """Class-balanced dataset of n samples."""
    rng = np.random.default_rng(seed)
    labels = [LABELS[i % len(LABELS)] for i in range(n)]
    rng.shuffle(labels)
    return [make_sample(rng, lab, i) for i, lab in enumerate(labels)]


def save_jsonl(samples: list[Sample], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for s in samples:
            f.write(json.dumps(asdict(s)) + "\n")


def load_jsonl(path: str | Path) -> list[Sample]:
    with Path(path).open() as f:
        return [Sample(**json.loads(line)) for line in f]


def standardize(series: list[float]) -> np.ndarray:
    """Z-score using ONLY the Phase I window (what a real engineer would know)."""
    x = np.asarray(series, dtype=np.float64)
    ref = x[:PHASE1]
    # sigma from average moving range, the standard I-chart estimator
    sigma_hat = np.mean(np.abs(np.diff(ref))) / 1.128
    return (x - ref.mean()) / max(sigma_hat, 1e-9)
