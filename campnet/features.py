"""Nine structured machine-measured ECG features from machine_measurements.csv.

The paper names PR, QRS and QT intervals and the electrical axes as examples of
its nine features. We derive exactly nine from the fiducial points that the
open MIMIC-IV-ECG release provides (all in ms / degrees):

  rr_interval, pr_interval, p_duration, qrs_duration, qt_interval, qtc_bazett,
  p_axis, qrs_axis, t_axis

Missing values (29999 sentinel or implausible) become NaN here; later they are
replaced by 0 after standardisation and flagged in a binary validity mask.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_NAMES = [
    "rr_interval", "pr_interval", "p_duration", "qrs_duration", "qt_interval",
    "qtc_bazett", "p_axis", "qrs_axis", "t_axis",
]
N_FEATURES = len(FEATURE_NAMES)

RAW_COLUMNS = ["rr_interval", "p_onset", "p_end", "qrs_onset", "qrs_end", "t_end",
               "p_axis", "qrs_axis", "t_axis"]

PLAUSIBLE = {
    "rr_interval": (200, 3000), "pr_interval": (40, 600), "p_duration": (20, 300),
    "qrs_duration": (40, 300), "qt_interval": (150, 800), "qtc_bazett": (200, 800),
    "p_axis": (-180, 360), "qrs_axis": (-180, 360), "t_axis": (-180, 360),
}


def compute_features(mm: pd.DataFrame) -> pd.DataFrame:
    """mm: machine_measurements rows. Returns DataFrame[FEATURE_NAMES] (NaN = missing)."""
    raw = mm.reindex(columns=RAW_COLUMNS).apply(pd.to_numeric, errors="coerce").astype(float)
    raw = raw.mask(raw.abs() >= 29999)                       # MIMIC missing sentinel
    out = pd.DataFrame(index=mm.index)
    out["rr_interval"] = raw["rr_interval"]
    out["pr_interval"] = raw["qrs_onset"] - raw["p_onset"]
    out["p_duration"] = raw["p_end"] - raw["p_onset"]
    out["qrs_duration"] = raw["qrs_end"] - raw["qrs_onset"]
    out["qt_interval"] = raw["t_end"] - raw["qrs_onset"]
    with np.errstate(invalid="ignore", divide="ignore"):
        out["qtc_bazett"] = out["qt_interval"] / np.sqrt(out["rr_interval"] / 1000.0)
    out["p_axis"] = raw["p_axis"]
    out["qrs_axis"] = raw["qrs_axis"]
    out["t_axis"] = raw["t_axis"]
    for name, (lo, hi) in PLAUSIBLE.items():
        out[name] = out[name].where(out[name].between(lo, hi))
    return out[FEATURE_NAMES]


def fit_stats(train_feats: pd.DataFrame) -> dict:
    mean = train_feats.mean(skipna=True).fillna(0.0)
    std = train_feats.std(skipna=True).replace(0, 1.0).fillna(1.0)
    return {"mean": mean.tolist(), "std": std.tolist()}


def standardize(feats: np.ndarray, stats: dict) -> tuple[np.ndarray, np.ndarray]:
    """feats: (N, 9) raw with NaN. Returns (standardised with 0 for missing, validity mask)."""
    feats = np.asarray(feats, dtype=np.float64)
    mask = (~np.isnan(feats)).astype(np.float32)
    z = (feats - np.asarray(stats["mean"])) / np.asarray(stats["std"])
    z = np.nan_to_num(z, nan=0.0).astype(np.float32)
    return z, mask
