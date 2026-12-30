"""Plain-numpy versions of the few scikit-learn functions this project uses.

Written so the project runs on machines where scikit-learn's compiled files are
blocked (e.g. Windows Smart App Control). Results match scikit-learn
(verified against it to 1e-12 on random data with ties).
"""
from __future__ import annotations

import numpy as np


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(len(x), dtype=float)
    _, first, counts = np.unique(xs, return_index=True, return_counts=True)
    avg = first + (counts + 1) / 2.0            # 1-based average rank of each tie group
    ranks[order] = np.repeat(avg, counts)
    return ranks


def roc_auc_score(y_true, y_score) -> float:
    y = np.asarray(y_true).astype(bool)
    s = np.asarray(y_score, dtype=float)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("only one class present")
    r = _average_ranks(s)
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision_score(y_true, y_score) -> float:
    y = np.asarray(y_true).astype(float)
    s = np.asarray(y_score, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    last = np.r_[np.where(np.diff(s))[0], len(s) - 1]   # last index of each distinct score
    tps = np.cumsum(y)[last]
    fps = (last + 1) - tps
    precision = tps / (tps + fps)
    recall = tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def calibration_curve(y_true, y_prob, n_bins: int = 10, strategy: str = "quantile"):
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    if strategy == "quantile":
        bins = np.percentile(p, np.linspace(0, 100, n_bins + 1))
    else:
        bins = np.linspace(0.0, 1.0, n_bins + 1)
    ids = np.searchsorted(bins[1:-1], p)
    tot = np.bincount(ids, minlength=len(bins))
    pos = np.bincount(ids, weights=y, minlength=len(bins))
    pred = np.bincount(ids, weights=p, minlength=len(bins))
    nz = tot > 0
    return pos[nz] / tot[nz], pred[nz] / tot[nz]


def fit_logistic_1d(z, y, l2: float = 1e-4, iters: int = 100) -> tuple[float, float]:
    """Platt scaling: fit sigmoid(a*z + b) to labels y by Newton's method."""
    z = np.asarray(z, dtype=float); y = np.asarray(y, dtype=float)
    a, b = 1.0, 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(a * z + b, -35, 35)))
        w = p * (1 - p)
        g = np.array([np.dot(p - y, z) + l2 * a, np.sum(p - y)])
        H = np.array([[np.dot(w, z * z) + l2, np.dot(w, z)], [np.dot(w, z), np.sum(w) + 1e-12]])
        step = np.linalg.solve(H, g)
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-10:
            break
    return float(a), float(b)
