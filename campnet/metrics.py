"""Per-label and macro metrics used in the paper: AUC, AUPRC, F1, recall, precision,
accuracy, specificity. Labels with only one class present in a split get NaN for
AUC/AUPRC and are skipped in the macro average (nanmean)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from .npmetrics import average_precision_score, roc_auc_score

from .labels import CLASSES


def per_label_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5,
                      classes=CLASSES) -> pd.DataFrame:
    rows = []
    y_pred = (y_prob >= threshold).astype(int)
    for k, name in enumerate(classes):
        t, p, yp = y_true[:, k], y_prob[:, k], y_pred[:, k]
        both = 0 < t.sum() < len(t)
        tp = int(((yp == 1) & (t == 1)).sum()); tn = int(((yp == 0) & (t == 0)).sum())
        fp = int(((yp == 1) & (t == 0)).sum()); fn = int(((yp == 0) & (t == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else np.nan
        rows.append({
            "label": name, "n_pos": int(t.sum()),
            "AUC": roc_auc_score(t, p) if both else np.nan,
            "AUPRC": average_precision_score(t, p) if both else np.nan,
            "F1": (2 * prec * rec / (prec + rec)) if (rec == rec and prec + rec) else 0.0,
            "Recall": rec, "Precision": prec,
            "Accuracy": (tp + tn) / len(t),
            "Specificity": tn / (tn + fp) if tn + fp else np.nan,
        })
    return pd.DataFrame(rows)


def macro(df: pd.DataFrame) -> dict:
    cols = ["AUC", "AUPRC", "F1", "Recall", "Precision", "Accuracy", "Specificity"]
    return {c: float(np.nanmean(df[c].values.astype(float))) for c in cols}


def selection_score(y_true, y_prob, threshold=0.5) -> tuple[float, dict]:
    """Paper's model-selection metric: 0.5 * macro AUC + 0.5 * macro accuracy."""
    m = macro(per_label_metrics(y_true, y_prob, threshold))
    auc = m["AUC"] if m["AUC"] == m["AUC"] else 0.5
    return 0.5 * auc + 0.5 * m["Accuracy"], m
