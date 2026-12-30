"""Waveform loading and preprocessing (paper: NaN->0, 5000 samples, per-lead z-score)."""
from __future__ import annotations

import numpy as np

TARGET_FS = 500
TARGET_LEN = 5000                 # 10 s at 500 Hz
N_LEADS = 12
LEAD_ORDER = ["I", "II", "III", "aVR", "aVF", "aVL", "V1", "V2", "V3", "V4", "V5", "V6"]


def load_wfdb(record_path_no_ext: str) -> tuple[np.ndarray, float]:
    """Read a MIMIC-IV-ECG WFDB record. Returns (signal (12, L), fs)."""
    import wfdb
    sig, fields = wfdb.rdsamp(record_path_no_ext)
    names = [n.strip() for n in fields["sig_name"]]
    if set(LEAD_ORDER).issubset(names):
        sig = sig[:, [names.index(n) for n in LEAD_ORDER]]
    return sig.T.astype(np.float32), float(fields["fs"])


def fix_length(sig: np.ndarray, target_len: int = TARGET_LEN) -> np.ndarray:
    L = sig.shape[1]
    if L >= target_len:
        return sig[:, :target_len]
    return np.pad(sig, ((0, 0), (0, target_len - L)))


def preprocess(sig: np.ndarray, fs: float = TARGET_FS, target_len: int = TARGET_LEN) -> np.ndarray:
    """sig: (12, L). Missing -> 0, resample if fs != 500, truncate/zero-pad, per-lead z-score."""
    sig = np.nan_to_num(np.asarray(sig, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if fs and abs(fs - TARGET_FS) > 1e-6:
        from scipy.signal import resample
        sig = resample(sig, int(round(sig.shape[1] * TARGET_FS / fs)), axis=1).astype(np.float32)
    sig = fix_length(sig, target_len)
    mu = sig.mean(axis=1, keepdims=True)
    sd = sig.std(axis=1, keepdims=True)
    sd[sd < 1e-6] = 1.0
    return ((sig - mu) / sd).astype(np.float32)
