"""Download only part of MIMIC-IV-ECG (open access, no login needed) instead of the 90 GB release.

Step 1 grabs the small CSVs (record_list.csv, machine_measurements.csv, ...).
Step 2 downloads the .hea/.dat pairs for N records. If you pass --labels-csv
(the credentialed records_w_diag_icd10.csv), only records that have labels are chosen.

python scripts/download_subset.py --out data/mimic-iv-ecg --n 20000 \
    --labels-csv data/records_w_diag_icd10.csv
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

try:  # use the operating system's certificate store (fixes SSL errors behind antivirus/university proxies)
    import truststore
    truststore.inject_into_ssl()
except Exception:
    pass

BASE = os.environ.get("MIMIC_ECG_BASE_URL", "https://physionet.org/files/mimic-iv-ecg/1.0/")
CSV_FILES = ["record_list.csv", "machine_measurements.csv", "machine_measurements_data_dictionary.csv"]


def fetch(url: str, dest: Path, retries: int = 4) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "campnet-replication/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(dest.with_suffix(dest.suffix + ".part"), "wb") as f:
                f.write(r.read())
            dest.with_suffix(dest.suffix + ".part").rename(dest)
            return True
        except Exception as e:
            if k == 0 and "physionet.org" in url and url.endswith(".csv"):
                print(f"  attempt failed: {type(e).__name__}: {e}", flush=True)
            if k == retries - 1:
                print(f"  ! {url}: {type(e).__name__}: {e}", flush=True)
            time.sleep(2 ** k)
    return False


def enriched_sample(rl: pd.DataFrame, mm_path: Path, n: int, seed: int) -> pd.DataFrame:
    """No labels file (open-data mode): choose records so that every report-derived class
    has examples. Takes up to n/(2*13) records per class first, then fills at random."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from campnet.labels import CLASSES, report_to_multihot
    mm = pd.read_csv(mm_path, low_memory=False).drop_duplicates("study_id")
    rep = mm[[c for c in mm.columns if c.startswith("report_")]].fillna("").astype(str).agg(" ".join, axis=1)
    Y = pd.DataFrame([report_to_multihot(t) for t in rep], columns=CLASSES, index=mm["study_id"])
    Y = Y.reindex(rl["study_id"]).fillna(0)
    rng = np.random.default_rng(seed)
    chosen, per_class = set(), max(1, n // (2 * len(CLASSES)))
    for c in CLASSES[::-1]:
        ids = Y.index[Y[c].values > 0].values
        chosen.update(rng.choice(ids, min(per_class, len(ids)), replace=False).tolist())
    rest = rl[~rl.study_id.isin(chosen)]
    fill = rest.sample(max(0, min(n - len(chosen), len(rest))), random_state=seed)
    out = pd.concat([rl[rl.study_id.isin(chosen)], fill]).head(n)
    print("report-derived label counts in the chosen subset:")
    print(Y.loc[out.study_id].sum().astype(int).to_string())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--labels-csv", type=Path)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--base-url", default=BASE, help="mirror/testing only")
    a = ap.parse_args()
    print("downloading from", a.base_url)
    for f in CSV_FILES:
        print("fetching", f, flush=True)
        ok = fetch(a.base_url + f, a.out / f)
        if not ok and f != "machine_measurements_data_dictionary.csv":
            sys.exit(f"could not download {f}. Check the internet connection and that {a.base_url} opens in your browser.")
    rl = pd.read_csv(a.out / "record_list.csv")
    if a.labels_csv:
        rl = rl[rl.study_id.isin(pd.read_csv(a.labels_csv, usecols=["study_id"]).study_id)]
        rl = rl.sample(min(a.n, len(rl)), random_state=a.seed)
    else:
        rl = enriched_sample(rl, a.out / "machine_measurements.csv", a.n, a.seed)
    jobs = [(a.base_url + p + ext, a.out / (p + ext)) for p in rl["path"] for ext in (".hea", ".dat")]
    print(f"downloading {len(rl):,} records ({len(jobs):,} files)")
    done = 0
    with ThreadPoolExecutor(a.threads) as ex:
        for ok in ex.map(lambda j: fetch(*j), jobs):
            done += 1
            if done % 2000 == 0:
                print(f"  {done:,}/{len(jobs):,}")
    print("done")


if __name__ == "__main__":
    main()
