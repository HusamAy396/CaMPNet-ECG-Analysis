"""Build the cohort, labels, features and splits, and cache preprocessed waveforms.

Inputs (real data):
  --ecg-dir     folder of MIMIC-IV-ECG v1.0 (contains record_list.csv,
                machine_measurements.csv and files/...)
  --labels-csv  records_w_diag_icd10.csv from MIMIC-IV-ECG-Ext-ICD v1.0.1
                (omit and pass --label-source reports for the interim stand-in)

Outputs in --out-dir:
  {split}_meta.csv          ids, labels, standardised features, masks, age, sex
  {split}_X.npy             float16 memmap (N, 12, 5000) of preprocessed waveforms
  stats.json                training-set feature/age statistics (used again by the server)

Splits follow the paper: sort by ecg_time, latest 10% = 'temporal' holdout,
remaining 90% split randomly 7:1:1 into train / val / test.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap

from .features import FEATURE_NAMES, compute_features, fit_stats, standardize
from .labels import CLASSES, codes_to_multihot, parse_code_list, report_to_multihot
from .signals import N_LEADS, TARGET_LEN, load_wfdb, preprocess

LABEL_COLS = [f"y_{i}" for i in range(len(CLASSES))]
FEAT_COLS = [f"f_{n}" for n in FEATURE_NAMES]
MASK_COLS = [f"m_{n}" for n in FEATURE_NAMES]


def _rel_path(p: str) -> str:
    """Normalise any MIMIC path to 'files/pNNNN/pXXXXXXXX/sZZZZZZZZ/ZZZZZZZZ'."""
    p = str(p).replace("\\", "/")
    m = re.search(r"files/p\d+/p\d+/s\d+/\d+", p)
    return m.group(0) if m else p


def build_cohort(ecg_dir: Path, labels_csv: Path | None, label_source: str,
                 max_records: int | None, seed: int) -> pd.DataFrame:
    rl = pd.read_csv(ecg_dir / "record_list.csv")
    mm = pd.read_csv(ecg_dir / "machine_measurements.csv", low_memory=False)
    mm = mm.drop_duplicates("study_id")

    if label_source == "icd":
        lab = pd.read_csv(labels_csv, low_memory=False)
        keep = [c for c in ["study_id", "subject_id", "ecg_time", "file_name", "all_diag_all",
                            "gender", "age"] if c in lab.columns]
        df = lab[keep].merge(rl[["study_id", "path"]], on="study_id", how="left")
        df["path"] = df["path"].fillna(df.get("file_name"))
        y = np.stack([codes_to_multihot(parse_code_list(v)) for v in df["all_diag_all"]])
    else:  # interim stand-in from open machine report text
        df = rl[["study_id", "subject_id", "ecg_time", "path"]].copy()
        rep_cols = [c for c in mm.columns if c.startswith("report_")]
        text = mm[rep_cols].fillna("").astype(str).agg(" ".join, axis=1)
        df = df.merge(pd.DataFrame({"study_id": mm["study_id"], "_report": text}), on="study_id", how="left")
        y = np.stack([report_to_multihot(t) for t in df["_report"].fillna("")])
        df["gender"], df["age"] = np.nan, np.nan

    df["path"] = df["path"].map(_rel_path)
    df[LABEL_COLS] = y
    feats = compute_features(mm.set_index("study_id").reindex(df["study_id"]).reset_index())
    df[FEAT_COLS] = feats.values
    df["ecg_time"] = pd.to_datetime(df["ecg_time"], errors="coerce")
    df["sex"] = df["gender"].map({"M": 1.0, "F": 0.0})
    df["age_raw"] = pd.to_numeric(df["age"], errors="coerce")

    exists = df["path"].map(lambda p: (ecg_dir / f"{p}.hea").exists())
    print(f"records in label table: {len(df):,}; waveform present locally: {int(exists.sum()):,}")
    df = df[exists].reset_index(drop=True)
    if max_records and len(df) > max_records:
        df = df.sample(max_records, random_state=seed).reset_index(drop=True)
    return df


def make_splits(df: pd.DataFrame, temporal_frac: float, ratios: tuple, seed: int) -> pd.DataFrame:
    df = df.sort_values("ecg_time", kind="mergesort").reset_index(drop=True)
    n_temp = int(round(len(df) * temporal_frac))
    split = np.array(["dev"] * len(df), dtype=object)
    if n_temp:
        split[len(df) - n_temp:] = "temporal"
    dev_idx = np.where(split == "dev")[0]
    rng = np.random.default_rng(seed)
    rng.shuffle(dev_idx)
    r = np.asarray(ratios, dtype=float) / sum(ratios)
    n_tr, n_va = int(len(dev_idx) * r[0]), int(len(dev_idx) * r[1])
    split[dev_idx[:n_tr]] = "train"
    split[dev_idx[n_tr:n_tr + n_va]] = "val"
    split[dev_idx[n_tr + n_va:]] = "test"
    df["split"] = split
    return df


def _load_one(args):
    root, rel = args
    try:
        sig, fs = load_wfdb(str(Path(root) / rel))
        return preprocess(sig, fs).astype(np.float16), True
    except Exception as e:  # corrupt/missing record -> zeros, flagged
        print(f"  ! failed {rel}: {e}")
        return np.zeros((N_LEADS, TARGET_LEN), np.float16), False


def cache_waveforms(df: pd.DataFrame, ecg_dir: Path, out_path: Path, workers: int) -> np.ndarray:
    X = open_memmap(out_path, mode="w+", dtype=np.float16, shape=(len(df), N_LEADS, TARGET_LEN))
    ok = np.zeros(len(df), bool)
    jobs = [(str(ecg_dir), p) for p in df["path"]]
    with Pool(max(1, workers)) as pool:
        for i, (x, good) in enumerate(pool.imap(_load_one, jobs, chunksize=64)):
            X[i] = x
            ok[i] = good
            if (i + 1) % 5000 == 0:
                print(f"  cached {i + 1:,}/{len(df):,}")
    X.flush()
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ecg-dir", required=True, type=Path)
    ap.add_argument("--labels-csv", type=Path, default=None)
    ap.add_argument("--label-source", choices=["icd", "reports"], default="icd")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--max-records", type=int, default=None, help="random subset (for limited disk/compute)")
    ap.add_argument("--temporal-frac", type=float, default=0.10)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    if a.label_source == "icd" and a.labels_csv is None:
        ap.error("--labels-csv is required with --label-source icd")

    a.out_dir.mkdir(parents=True, exist_ok=True)
    df = build_cohort(a.ecg_dir, a.labels_csv, a.label_source, a.max_records, a.seed)
    df = make_splits(df, a.temporal_frac, (7, 1, 1), a.seed)

    tr = df[df.split == "train"]
    fstats = fit_stats(tr[FEAT_COLS].set_axis(FEATURE_NAMES, axis=1))
    age_mean = float(tr["age_raw"].mean()) if tr["age_raw"].notna().any() else 0.0
    age_std = float(tr["age_raw"].std()) if tr["age_raw"].notna().sum() > 1 else 1.0
    stats = {"features": FEATURE_NAMES, "feat_mean": fstats["mean"], "feat_std": fstats["std"],
             "age_mean": age_mean, "age_std": age_std or 1.0, "classes": CLASSES,
             "label_source": a.label_source}
    (a.out_dir / "stats.json").write_text(json.dumps(stats, indent=2))

    z, m = standardize(df[FEAT_COLS].values, {"mean": fstats["mean"], "std": fstats["std"]})
    df[FEAT_COLS], df[MASK_COLS] = z, m
    df["age"] = ((df["age_raw"] - age_mean) / stats["age_std"]).fillna(0.0)
    df["sex"] = df["sex"].fillna(0.5)            # unknown sex -> neutral value

    print("\nsplit sizes:", df["split"].value_counts().to_dict())
    prev = df[LABEL_COLS].mean().set_axis(CLASSES)
    print("label prevalence:\n" + (prev * 100).round(1).to_string())

    for split in ["train", "val", "test", "temporal"]:
        part = df[df.split == split].reset_index(drop=True)
        if part.empty:
            continue
        print(f"caching {split}: {len(part):,} waveforms")
        ok = cache_waveforms(part, a.ecg_dir, a.out_dir / f"{split}_X.npy", a.workers)
        part["wave_ok"] = ok
        cols = ["study_id", "subject_id", "ecg_time", "path", "age_raw", "age", "sex", "wave_ok"] \
            + LABEL_COLS + FEAT_COLS + MASK_COLS
        part[cols].to_csv(a.out_dir / f"{split}_meta.csv", index=False)
    print(f"\ndone -> {a.out_dir}")


if __name__ == "__main__":
    main()
