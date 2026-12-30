"""Generate a small FAKE dataset laid out exactly like the real PhysioNet files,
so the full pipeline can be tested before you have data access:

  <out>/mimic-iv-ecg/record_list.csv
  <out>/mimic-iv-ecg/machine_measurements.csv
  <out>/mimic-iv-ecg/files/pNNNN/pXXXXXXXX/sZZZZZZZZ/ZZZZZZZZ.{hea,dat}   (WFDB, 500 Hz, 12 leads)
  <out>/mimic-iv-ecg-ext-icd-labels/records_w_diag_icd10.csv

Signals are crude synthetic beats whose rhythm/morphology depends on the label,
so the models have something learnable. Results are meaningless clinically.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

LEADS = ["I", "II", "III", "aVR", "aVF", "aVL", "V1", "V2", "V3", "V4", "V5", "V6"]
CODE_POOL = {  # one example ICD-10 code per condition, written without dots like the real file
    "af": "I4891", "svt": "I471", "arrest": "I469", "avb": "I442", "ua": "I200", "mi": "I214",
    "pe": "I2699", "hcm": "I421", "aortic": "I350", "mitral": "I341", "ph": "I270", "hf": "I5022",
}
PREV = {"af": .3, "svt": .05, "arrest": .02, "avb": .06, "ua": .04, "mi": .1, "pe": .03, "hcm": .03,
        "aortic": .08, "mitral": .05, "ph": .07, "hf": .3}
FILLER = ["I10", "E785", "N179", "E119", "Z7901", "K219"]


def beat_train(n, fs, rr_ms, rng, irregular, p_wave, wide_qrs, st_elev, pr_ms):
    t = np.zeros(n, np.float32); pos = int(rng.uniform(0, rr_ms) * fs / 1000)
    while pos < n:
        def g(c, w, a):
            idx = np.arange(max(0, c - 4 * w), min(n, c + 4 * w))
            t[idx] += a * np.exp(-0.5 * ((idx - c) / w) ** 2)
        if p_wave:
            g(pos - int(pr_ms * fs / 1000), 10, 0.15)
        g(pos, 12 if wide_qrs else 5, 1.0)
        g(pos + 15, 6, -0.25)
        g(pos + 150, 30, 0.3 + (0.3 if st_elev else 0))
        rr = rr_ms * (rng.uniform(0.6, 1.4) if irregular else rng.uniform(0.97, 1.03))
        pos += int(rr * fs / 1000)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    ecg_root = a.out / "mimic-iv-ecg"; lab_root = a.out / "mimic-iv-ecg-ext-icd-labels"
    lab_root.mkdir(parents=True, exist_ok=True)
    fs, n = 500, 5000
    rl, mm, lab = [], [], []
    t0 = pd.Timestamp("2110-01-01")
    for i in range(a.n):
        subj = 10000000 + i * 7; study = 40000000 + i * 13
        rel = f"files/p{str(subj)[:4]}/p{subj}/s{study}/{study}"
        conds = {c for c, p in PREV.items() if rng.random() < p}
        age = int(np.clip(rng.normal(65 + 8 * ("hf" in conds), 15), 18, 91)); sex = rng.choice(["M", "F"])
        rr = 1000 * 60 / rng.uniform(55, 95)
        if "svt" in conds: rr = 1000 * 60 / rng.uniform(150, 200)
        if "avb" in conds: rr *= 1.3
        pr = 160 + (120 if "avb" in conds else 0)
        base = beat_train(n, fs, rr, rng, "af" in conds, "af" not in conds, "hf" in conds or "hcm" in conds,
                          "mi" in conds or "ua" in conds, pr)
        gains = rng.uniform(0.4, 1.5, 12) * (0.6 if "hf" in conds else 1.0) * (1.8 if "hcm" in conds else 1.0)
        sig = np.stack([g * base for g in gains], 1) + rng.normal(0, 0.03, (n, 12))
        if "pe" in conds: sig[:, 6:9] *= -1
        sig[rng.random((n, 12)) < 0.0005] = np.nan            # a few missing samples
        d = ecg_root / Path(rel).parent; d.mkdir(parents=True, exist_ok=True)
        wfdb.wrsamp(str(study), fs=fs, units=["mV"] * 12, sig_name=LEADS,
                    p_signal=np.nan_to_num(sig).astype(np.float64), fmt=["16"] * 12, write_dir=str(d))
        when = t0 + pd.Timedelta(days=int(i * 3650 / a.n), minutes=int(rng.integers(0, 1440)))
        rl.append({"subject_id": subj, "study_id": study, "file_name": study, "ecg_time": when, "path": rel})
        qrs = 140 if ("hf" in conds or "hcm" in conds) else 90
        def miss(v): return 29999 if rng.random() < 0.05 else v
        mm.append({"subject_id": subj, "study_id": study, "cart_id": 1, "ecg_time": when,
                   "report_0": ("Atrial fibrillation" if "af" in conds else "Sinus rhythm"),
                   "report_1": ("1st degree A-V block" if "avb" in conds else ("Left ventricular hypertrophy" if "hcm" in conds else "")),
                   "report_2": ("Acute MI / STEMI" if "mi" in conds else ("Inferior ST-T changes may be due to myocardial ischemia" if "ua" in conds else "")),
                   "report_3": ("Right ventricular hypertrophy" if "ph" in conds else ("Ventricular tachycardia" if "svt" in conds else "")),
                   "report_4": ("Normal ECG" if not conds else "Abnormal ECG"),
                   "bandwidth": "0.5-150 Hz", "filtering": "60 Hz notch Baseline filter",
                   "rr_interval": miss(int(rr)), "p_onset": miss(40 if "af" not in conds else 29999),
                   "p_end": miss(140), "qrs_onset": miss(40 + pr), "qrs_end": miss(40 + pr + qrs),
                   "t_end": miss(40 + pr + 380 + (40 if "hf" in conds else 0)),
                   "p_axis": miss(int(rng.normal(50, 20))), "qrs_axis": miss(int(rng.normal(20, 40))),
                   "t_axis": miss(int(rng.normal(40, 30)))})
        codes = [CODE_POOL[c] for c in sorted(conds)] + list(rng.choice(FILLER, rng.integers(0, 4), replace=False))
        lab.append({"file_name": f"mimic-iv-ecg/{rel}", "study_id": study, "subject_id": subj, "ecg_time": when,
                    "ed_stay_id": np.nan, "ed_hadm_id": np.nan, "hosp_hadm_id": np.nan,
                    "ed_diag_ed": "[]", "ed_diag_hosp": "[]", "hosp_diag_hosp": str(codes),
                    "all_diag_hosp": str(codes), "all_diag_all": str(codes),
                    "gender": sex, "age": age, "anchor_age": age, "anchor_year": 2110, "dod": np.nan,
                    "ecg_no_within_stay": 0, "ecg_taken_in_ed": False, "ecg_taken_in_hosp": True,
                    "ecg_taken_in_ed_or_hosp": True, "fold": i % 20, "strat_fold": i % 20})
    pd.DataFrame(rl).to_csv(ecg_root / "record_list.csv", index=False)
    pd.DataFrame(mm).to_csv(ecg_root / "machine_measurements.csv", index=False)
    pd.DataFrame(lab).to_csv(lab_root / "records_w_diag_icd10.csv", index=False)
    print(f"wrote {a.n} synthetic records under {a.out}")


if __name__ == "__main__":
    main()
