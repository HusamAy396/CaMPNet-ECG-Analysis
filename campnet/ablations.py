"""XGBoost structured-features baseline + comparison table across all runs
(CaMPNet, ResNet-ECG, waveform-only, no age/sex, XGBoost, structured features masked).

Usage: python -m campnet.ablations --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from .baselines import predict_xgboost, train_xgboost
from .data_prep import FEAT_COLS, LABEL_COLS, MASK_COLS
from .metrics import macro, per_label_metrics


def run_xgboost(data_dir: Path, out_dir: Path, params: dict, threshold: float):
    load = lambda s: pd.read_csv(data_dir / f"{s}_meta.csv")
    tr, va = load("train"), load("val")
    cols = FEAT_COLS + MASK_COLS
    models = train_xgboost(tr[cols].values, tr[LABEL_COLS].values, va[cols].values, va[LABEL_COLS].values, params)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = {"run": "xgboost_structured", "splits": {}}
    for split in ["test", "temporal"]:
        f = data_dir / f"{split}_meta.csv"
        if not f.exists():
            continue
        d = load(split)
        df = per_label_metrics(d[LABEL_COLS].values, predict_xgboost(models, d[cols].values), threshold)
        df.to_csv(out_dir / f"per_label_{split}.csv", index=False)
        rep["splits"][split] = {"n": len(d), "macro": macro(df)}
    (out_dir / "evaluation.json").write_text(json.dumps(rep, indent=2))
    print("[xgboost] test macro AUC %.3f" % rep["splits"]["test"]["macro"]["AUC"])


def summarize(output_dir: Path) -> pd.DataFrame:
    rows = []
    for ev in sorted(output_dir.glob("*/evaluation.json")):
        r = json.loads(ev.read_text())
        for split, e in r["splits"].items():
            rows.append({"model": r["run"], "split": split, **e["macro"]})
            if "macro_struct_masked" in e:
                rows.append({"model": r["run"] + " (structured features masked)", "split": split,
                             **e["macro_struct_masked"]})
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["split", "model"])
        df.to_csv(output_dir / "comparison_table.csv", index=False)
        print(df.round(3).to_string(index=False))
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--skip-xgboost", action="store_true")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    out = Path(cfg["output_dir"])
    if not a.skip_xgboost:
        try:
            import xgboost  # noqa: F401
        except (ImportError, OSError) as e:   # e.g. DLL blocked by Windows Smart App Control
            print(f"[xgboost] skipped: xgboost could not be loaded ({e})")
            a.skip_xgboost = True
    if not a.skip_xgboost:
        run_xgboost(Path(cfg["data_dir"]), out / "xgboost_structured", cfg.get("xgboost", {}), cfg.get("threshold", 0.5))
    summarize(out)


if __name__ == "__main__":
    main()
