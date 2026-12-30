"""Comparison models from the paper: ResNet-ECG (waveform CNN) and XGBoost on structured features."""
from __future__ import annotations

import numpy as np
import torch.nn as nn


class ResBlock1d(nn.Module):
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(c_in, c_out, 15, stride=stride, padding=7, bias=False), nn.BatchNorm1d(c_out), nn.ReLU(),
            nn.Dropout(0.2), nn.Conv1d(c_out, c_out, 15, padding=7, bias=False), nn.BatchNorm1d(c_out))
        self.skip = nn.Identity() if (c_in == c_out and stride == 1) else nn.Sequential(
            nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm1d(c_out))
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


class ResNetECG(nn.Module):
    """1D ResNet over the raw 12-lead signal (waveform-only baseline)."""

    def __init__(self, n_classes: int = 13, n_leads: int = 12, width: int = 64, **_):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv1d(n_leads, w, 15, stride=2, padding=7, bias=False),
                                  nn.BatchNorm1d(w), nn.ReLU(), nn.MaxPool1d(3, 2, 1))
        chans = [w, w, 2 * w, 2 * w, 4 * w, 4 * w]
        layers, c = [], w
        for i, co in enumerate(chans):
            layers.append(ResBlock1d(c, co, stride=2 if i % 2 == 0 and i > 0 else 1))
            c = co
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(c, n_classes))

    def forward(self, x, feats=None, mask=None, demo=None, return_attn=False):
        return self.head(self.body(self.stem(x)))


def train_xgboost(X_tr, Y_tr, X_va, Y_va, params: dict | None = None):
    """One binary XGBoost per label (structured features only), early-stopped on val.
    Uses xgboost's native API, so scikit-learn is not needed."""
    import xgboost as xgb
    params = params or {}
    models = []
    for k in range(Y_tr.shape[1]):
        pos = Y_tr[:, k].sum()
        if pos == 0 or pos == len(Y_tr):
            models.append(float(pos / len(Y_tr)))       # constant predictor
            continue
        p = {"objective": "binary:logistic", "eval_metric": "auc", "max_depth": params.get("max_depth", 6),
             "eta": params.get("learning_rate", 0.05), "subsample": 0.8, "colsample_bytree": 0.8,
             "scale_pos_weight": float((len(Y_tr) - pos) / pos), "tree_method": "hist", "verbosity": 0}
        dtr = xgb.DMatrix(X_tr, label=Y_tr[:, k])
        use_val = 0 < Y_va[:, k].sum() < len(Y_va)
        dva = xgb.DMatrix(X_va, label=Y_va[:, k]) if use_val else dtr
        bst = xgb.train(p, dtr, num_boost_round=params.get("n_estimators", 500), evals=[(dva, "val")],
                        early_stopping_rounds=params.get("early_stopping_rounds", 30), verbose_eval=False)
        models.append(bst)
    return models


def predict_xgboost(models, X) -> np.ndarray:
    import xgboost as xgb
    out = np.zeros((len(X), len(models)), np.float32)
    d = xgb.DMatrix(X)
    for k, m in enumerate(models):
        out[:, k] = m if isinstance(m, float) else m.predict(d, iteration_range=(0, m.best_iteration + 1))
    return out
