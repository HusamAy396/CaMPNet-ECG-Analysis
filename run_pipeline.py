"""End-to-end pipeline: prepare -> train (all runs) -> evaluate -> ablations/summary.

Real data:
  python run_pipeline.py --config configs/default.yaml \
      --ecg-dir /data/mimic-iv-ecg/1.0 \
      --labels-csv /data/mimic-iv-ecg-ext-icd-labels/1.0.1/records_w_diag_icd10.csv

Synthetic smoke test (no data access needed):
  python run_pipeline.py --config configs/smoke.yaml --synthetic

Then serve:  MODEL_CKPT=outputs/campnet/best.pt uvicorn serving.app:app --port 8000
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

from campnet import ablations, data_prep, evaluate, train

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ecg-dir", type=Path)
    ap.add_argument("--labels-csv", type=Path)
    ap.add_argument("--label-source", choices=["icd", "reports"], default="icd")
    ap.add_argument("--max-records", type=int)
    ap.add_argument("--synthetic", action="store_true", help="generate fake MIMIC-format data first")
    ap.add_argument("--synthetic-n", type=int, default=600)
    ap.add_argument("--steps", default="prep,train,eval,ablate")
    ap.add_argument("--runs", default=None, help="comma list; default = all runs in config")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    steps = set(a.steps.split(","))
    runs = a.runs.split(",") if a.runs else list(cfg["runs"])

    if a.synthetic:
        syn = ROOT / "data" / "synthetic"
        if not (syn / "mimic-iv-ecg" / "record_list.csv").exists():
            subprocess.run([sys.executable, str(ROOT / "scripts" / "make_synthetic_mimic.py"),
                            "--out", str(syn), "--n", str(a.synthetic_n)], check=True)
        a.ecg_dir = syn / "mimic-iv-ecg"
        a.labels_csv = syn / "mimic-iv-ecg-ext-icd-labels" / "records_w_diag_icd10.csv"

    if "prep" in steps:
        args = ["--ecg-dir", str(a.ecg_dir), "--out-dir", cfg["data_dir"], "--label-source", a.label_source]
        if a.labels_csv:
            args += ["--labels-csv", str(a.labels_csv)]
        if a.max_records:
            args += ["--max-records", str(a.max_records)]
        data_prep.main(args)
    if "train" in steps:
        for r in runs:
            train.train(train.load_config(a.config, r))
    if "eval" in steps:
        for r in runs:
            evaluate.evaluate(Path(cfg["output_dir"]) / r / "best.pt")
    if "ablate" in steps:
        ablations.main(["--config", a.config])


if __name__ == "__main__":
    main()
