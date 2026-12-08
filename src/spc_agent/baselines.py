"""Stage 1 — models trained from scratch.

  * GBM on hand-crafted features  (classic ML, fast, interpretable)
  * 1D CNN on the standardized series (your first PyTorch training loop)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .data import LABEL2ID, LABELS, PHASE1, Sample, standardize


# ---------- features + gradient boosting ----------

def features(series: list[float]) -> np.ndarray:
    z = standardize(series)
    ph2 = z[PHASE1:]
    d = np.diff(ph2)
    t = np.arange(len(ph2))
    slope = np.polyfit(t, ph2, 1)[0]
    # lag-k autocorrelation picks up cycles
    def ac(x, k):
        x = x - x.mean()
        return float(np.dot(x[:-k], x[k:]) / (np.dot(x, x) + 1e-9))
    return np.array([
        ph2.mean(), ph2.std(), np.abs(ph2).max(), (np.abs(ph2) > 3).sum(),
        (np.abs(ph2) < 1).mean(), slope, np.abs(d).mean(),
        ac(ph2, 1), ac(ph2, 3), ac(ph2, 5), np.median(ph2),
        ph2[-15:].mean() - ph2[:15].mean(), ph2[-15:].std() / (ph2[:15].std() + 1e-9),
    ])


def train_gbm(train: list[Sample], out_dir: Path, seed: int = 0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    import joblib

    X = np.stack([features(s.series) for s in train])
    y = np.array([LABEL2ID[s.label] for s in train])
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=seed)
    clf.fit(X, y)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, out_dir / "gbm.joblib")
    return clf


def predict_gbm(clf, samples: list[Sample]) -> list[dict]:
    X = np.stack([features(s.series) for s in samples])
    return [{"id": s.id, "pred": LABELS[k]} for s, k in zip(samples, clf.predict(X))]


# ---------- 1D CNN ----------

def _tensors(samples: list[Sample]):
    import torch
    X = torch.tensor(np.stack([standardize(s.series) for s in samples]), dtype=torch.float32)
    X = X.clamp(-10, 10).unsqueeze(1)                     # (N, 1, L)
    y = torch.tensor([LABEL2ID[s.label] for s in samples])
    return X, y


def build_cnn(n_classes: int = len(LABELS)):
    import torch.nn as nn
    return nn.Sequential(
        nn.Conv1d(1, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
        nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
        nn.MaxPool1d(2),
        nn.Conv1d(64, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
        nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        nn.Dropout(0.2), nn.Linear(64, n_classes),
    )


def train_cnn(train: list[Sample], val: list[Sample], out_dir: Path,
              epochs: int = 30, lr: float = 3e-3, batch_size: int = 128,
              patience: int = 5, seed: int = 0):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    Xtr, ytr = _tensors(train)
    Xva, yva = _tensors(val)
    model = build_cnn().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    out_dir.mkdir(parents=True, exist_ok=True)
    log, best, bad = [], -1.0, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot = 0.0
        for i in range(0, len(perm), batch_size):
            b = perm[i : i + batch_size]
            loss = F.cross_entropy(model(Xtr[b].to(device)), ytr[b].to(device))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        sched.step()
        model.eval()
        with torch.no_grad():
            va_acc = (model(Xva.to(device)).argmax(1).cpu() == yva).float().mean().item()
        log.append({"epoch": ep, "train_loss": tot / len(Xtr), "val_acc": va_acc})
        print(f"epoch {ep:2d}  loss {tot/len(Xtr):.4f}  val_acc {va_acc:.4f}")
        if va_acc > best:
            best, bad = va_acc, 0
            torch.save(model.state_dict(), out_dir / "cnn.pt")
        else:
            bad += 1
            if bad >= patience:
                print(f"early stop at epoch {ep}")
                break
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=2))
    model.load_state_dict(torch.load(out_dir / "cnn.pt", map_location=device))
    return model


def predict_cnn(model, samples: list[Sample]) -> list[dict]:
    import torch
    device = next(model.parameters()).device
    X, _ = _tensors(samples)
    model.eval()
    with torch.no_grad():
        k = model(X.to(device)).argmax(1).cpu().tolist()
    return [{"id": s.id, "pred": LABELS[i]} for s, i in zip(samples, k)]
