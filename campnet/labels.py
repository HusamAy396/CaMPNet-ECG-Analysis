"""Diagnostic label definitions (13 classes) and ICD-10 -> multi-hot mapping.

The paper lists the 13 categories but not the exact ICD-10 codes. The prefixes
below are our clinically standard mapping (documented as an assumption in the
README). Codes in MIMIC-IV-ECG-Ext-ICD are stored WITHOUT the dot, e.g. 'I4891',
so matching is done on dot-stripped, upper-cased prefixes.
"""
from __future__ import annotations

import ast
import re
from typing import Iterable

import numpy as np

CLASSES = [
    "Normal",
    "Atrial fibrillation",
    "SVT/VT",
    "Cardiac arrest",
    "AV block",
    "Unstable angina",
    "STEMI/NSTEMI",
    "Pulmonary embolism",
    "Hypertrophic cardiomyopathy",
    "Aortic stenosis/insufficiency",
    "Mitral valve prolapse/stenosis",
    "Pulmonary hypertension",
    "Heart failure",
]
N_CLASSES = len(CLASSES)

# ICD-10-CM prefixes for the 12 cardiovascular conditions.
ICD10_PREFIXES: dict[str, list[str]] = {
    "Atrial fibrillation": ["I48"],                       # AF and flutter
    "SVT/VT": ["I471", "I472"],                           # SVT, VT
    "Cardiac arrest": ["I46"],
    "AV block": ["I440", "I441", "I442", "I443"],          # 1st/2nd/3rd degree, other AV block
    "Unstable angina": ["I200"],
    "STEMI/NSTEMI": ["I21", "I22"],                       # acute / subsequent MI
    "Pulmonary embolism": ["I26"],
    "Hypertrophic cardiomyopathy": ["I421", "I422"],      # obstructive / other HCM
    "Aortic stenosis/insufficiency": ["I350", "I351", "I352", "I060", "I061", "I062", "Q230", "Q231"],
    "Mitral valve prolapse/stenosis": ["I341", "I342", "I050", "I052"],
    "Pulmonary hypertension": ["I270", "I272"],
    "Heart failure": ["I50", "I110", "I130", "I132", "I0981"],
}

# Interim stand-in ONLY for when the credentialed ICD file is not yet available:
# regular expressions searched in the free-text machine statements (report_0..report_17)
# of the OPEN MIMIC-IV-ECG release. These are ECG findings, not hospital diagnoses, so
# several classes are proxies (see REPORT_PROXY_NOTES). Heart failure, pulmonary
# embolism and aortic valve disease have no ECG statement and stay 0 in this mode.
REPORT_PATTERNS: dict[str, list[str]] = {
    "Normal": [r"(?<![a-z])normal ecg"],                      # must not match "abnormal ecg"
    "Atrial fibrillation": [r"atrial fibrillation", r"atrial flutter"],
    "SVT/VT": [r"supraventricular tachycardia", r"ventricular tachycardia",
               r"\bsvt\b", r"wide qrs tachycardia", r"junctional tachycardia"],
    "Cardiac arrest": [r"ventricular fibrillation", r"asystole"],
    "AV block": [r"a-?v block", r"atrioventricular block", r"heart block", r"a-?v dissociation"],
    "Unstable angina": [r"myocardial ischemia", r"st depression", r"subendocardial injury"],
    "STEMI/NSTEMI": [r"acute mi\b", r"acute infarct", r"\bstemi\b", r"st elevation", r"injury pattern"],
    "Hypertrophic cardiomyopathy": [r"left ventricular hypertrophy", r"\blvh\b"],
    "Mitral valve prolapse/stenosis": [r"left atrial (enlargement|abnormality)"],
    "Pulmonary hypertension": [r"right ventricular hypertrophy", r"\brvh\b",
                               r"right atrial (enlargement|abnormality)"],
}
REPORT_PROXY_NOTES = {
    "Unstable angina": "ischemia / ST depression on the ECG",
    "STEMI/NSTEMI": "acute MI / ST elevation statement",
    "Hypertrophic cardiomyopathy": "left ventricular hypertrophy",
    "Mitral valve prolapse/stenosis": "left atrial enlargement",
    "Pulmonary hypertension": "right ventricular hypertrophy / right atrial enlargement",
    "Cardiac arrest": "ventricular fibrillation / asystole",
}
_REPORT_RE = {k: re.compile("|".join(v)) for k, v in REPORT_PATTERNS.items()}


def parse_code_list(value) -> list[str]:
    """Parse the string repr of a python list stored in the CSV (e.g. "['I10', 'E785']")."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, (list, tuple)):
        items = value
    else:
        s = str(value).strip()
        if not s or s in ("[]", "nan"):
            return []
        try:
            items = ast.literal_eval(s)
        except (ValueError, SyntaxError):
            items = [t.strip(" '\"") for t in s.strip("[]").split(",")]
    return [str(c).replace(".", "").strip().upper() for c in items if str(c).strip()]


def codes_to_multihot(codes: Iterable[str]) -> np.ndarray:
    y = np.zeros(N_CLASSES, dtype=np.float32)
    codes = list(codes)
    for k, name in enumerate(CLASSES[1:], start=1):
        prefixes = ICD10_PREFIXES[name]
        if any(c.startswith(p) for c in codes for p in prefixes):
            y[k] = 1.0
    if y[1:].sum() == 0:          # "Normal" = none of the 12 cardiovascular conditions
        y[0] = 1.0
    return y


def report_to_multihot(report_text: str) -> np.ndarray:
    y = np.zeros(N_CLASSES, dtype=np.float32)
    t = (report_text or "").lower()
    for name, rx in _REPORT_RE.items():
        if rx.search(t):
            y[CLASSES.index(name)] = 1.0
    if y[1:].sum() > 0:
        y[0] = 0.0
    return y
