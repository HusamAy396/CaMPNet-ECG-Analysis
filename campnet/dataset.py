from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .data_prep import FEAT_COLS, LABEL_COLS, MASK_COLS


class ECGDataset(Dataset):
    """Reads the cached float16 memmap + metadata written by data_prep."""

    def __init__(self, data_dir: str | Path, split: str):
        data_dir = Path(data_dir)
        self.meta = pd.read_csv(data_dir / f"{split}_meta.csv")
        self.X = np.load(data_dir / f"{split}_X.npy", mmap_mode="r")
        self.y = self.meta[LABEL_COLS].values.astype(np.float32)
        self.f = self.meta[FEAT_COLS].values.astype(np.float32)
        self.m = self.meta[MASK_COLS].values.astype(np.float32)
        self.demo = self.meta[["age", "sex"]].values.astype(np.float32)

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        return {
            "x": torch.from_numpy(np.asarray(self.X[i], dtype=np.float32)),
            "feats": torch.from_numpy(self.f[i]),
            "mask": torch.from_numpy(self.m[i]),
            "demo": torch.from_numpy(self.demo[i]),
            "y": torch.from_numpy(self.y[i]),
        }
