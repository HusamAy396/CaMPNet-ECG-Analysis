"""Export one record as a 5000 x 12 CSV (header = lead names) to try the web interface.

python scripts/export_sample_csv.py --record data/synthetic/mimic-iv-ecg/files/p1000/p10000000/s40000000/40000000 --out sample_ecg.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from campnet.signals import LEAD_ORDER, load_wfdb  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--record", required=True, help="WFDB record path without extension")
ap.add_argument("--out", default="sample_ecg.csv")
a = ap.parse_args()
sig, fs = load_wfdb(a.record)
pd.DataFrame(sig.T, columns=LEAD_ORDER).to_csv(a.out, index=False, float_format="%.4f")
print(f"wrote {a.out} ({sig.shape[1]} samples @ {fs:.0f} Hz)")
