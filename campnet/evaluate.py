"""Evaluate a trained checkpoint as in the paper:
- per-label + macro AUC, AUPRC, F1, recall, precision, accuracy, specificity
  on the internal test set and the temporal holdout
- Platt scaling (fitted per label on validation logits) + calibration curves
- subgroup analysis by sex and age quartiles
- feature masking at inference (all structured features removed)
- attention maps (CLS -> waveform patch attention, last encoder layer)

Usage: python -m campnet.evaluate --ckpt outputs/campnet/best.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .dataset import ECGDataset
from .labels import CLASSES
from .metrics import macro, per_label_metrics
from .npmetrics import calibration_curve, fit_logistic_1d
from .train import build_model, logits_of, predict


def fit_platt(val_probs, val_y) -> list[tuple[float, float]]:
    params = []
    z = logits_of(val_probs)
    for k in range(val_y.shape[1]):
        if 0 < val_y[:, k].sum() < len(val_y):
            params.append(fit_logistic_1d(z[:, k], val_y[:, k]))
        else:
            params.append((1.0, 0.0))
    return params


def apply_platt(probs, params):
    z = logits_of(probs)
    a = np.array([p[0] for p in params]); b = np.array([p[1] for p in params])
    return 1 / (1 + np.exp(-(z * a + b)))


def subgroups(meta: pd.DataFrame, y, p, thr) -> pd.DataFrame:
    rows = []
    groups = {"sex=male": meta["sex"] == 1.0, "sex=female": meta["sex"] == 0.0}
    if meta["age_raw"].notna().sum() >= 8:
        q = pd.qcut(meta["age_raw"], 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
        for lab in q.cat.categories:
            groups[f"age {lab} ({meta['age_raw'][q == lab].min():.0f}-{meta['age_raw'][q == lab].max():.0f})"] = q == lab
    for name, sel in groups.items():
        sel = sel.values
        if sel.sum() < 2:
            continue
        rows.append({"group": name, "n": int(sel.sum()), **macro(per_label_metrics(y[sel], p[sel], thr))})
    cols = ["group", "n", "AUC", "AUPRC", "F1", "Recall", "Precision", "Accuracy", "Specificity"]
    return pd.DataFrame(rows, columns=cols)   # empty when age/sex are unavailable (open mode)


def plot_calibration(y, p_raw, p_cal, path):
    fig, axes = plt.subplots(3, 5, figsize=(18, 10)); axes = axes.ravel()
    for k, name in enumerate(CLASSES):
        ax = axes[k]; ax.plot([0, 1], [0, 1], "k:", lw=1)
        if 0 < y[:, k].sum() < len(y):
            for pp, lab in [(p_raw, "raw"), (p_cal, "Platt")]:
                fy, fx = calibration_curve(y[:, k], pp[:, k], n_bins=10, strategy="quantile")
                ax.plot(fx, fy, marker="o", ms=3, label=lab)
        ax.set_title(name, fontsize=9); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    axes[0].legend(fontsize=8)
    for ax in axes[len(CLASSES):]:
        ax.axis("off")
    fig.supxlabel("Predicted probability"); fig.supylabel("Observed frequency")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def plot_attention(x, attn, probs, y, path, lead=1):
    """Lead II with CLS->patch attention as a heat overlay."""
    sig = x[lead]; P = len(attn); plen = len(sig) // P
    a = (attn - attn.min()) / (np.ptp(attn) + 1e-9)
    fig, ax = plt.subplots(figsize=(14, 3))
    for i in range(P):
        ax.axvspan(i * plen, (i + 1) * plen, color=plt.cm.Reds(a[i]), alpha=0.6, lw=0)
    ax.plot(sig, "k", lw=0.7)
    top = np.argsort(-probs)[:3]
    ax.set_title("pred: " + ", ".join(f"{CLASSES[k]} {probs[k]:.2f}" for k in top) +
                 " | true: " + ", ".join(CLASSES[k] for k in np.where(y > 0)[0]), fontsize=9)
    ax.set_xlabel("sample (500 Hz)"); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def evaluate(ckpt_path: Path, n_attention: int = 4):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]; out_dir = ckpt_path.parent
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["model"]).to(device); model.load_state_dict(ck["model"]); model.eval()
    thr = cfg.get("threshold", 0.5); bs = cfg["train"]["batch_size"] * 2
    is_campnet = cfg["model"].get("type", "campnet") == "campnet"

    data = {}
    for split in ["val", "test", "temporal"]:
        if (Path(cfg["data_dir"]) / f"{split}_meta.csv").exists():
            ds = ECGDataset(cfg["data_dir"], split)
            data[split] = (ds, predict(model, DataLoader(ds, batch_size=bs), device))

    platt = fit_platt(data["val"][1][0], data["val"][1][1])
    (out_dir / "platt.json").write_text(json.dumps({"classes": CLASSES, "params": platt}))

    report = {"run": cfg["run"], "checkpoint_epoch": ck["epoch"], "threshold": thr, "splits": {}}
    for split in ["test", "temporal"]:
        if split not in data:
            continue
        ds, (p, y) = data[split]
        df = per_label_metrics(y, p, thr); df.to_csv(out_dir / f"per_label_{split}.csv", index=False)
        pc = apply_platt(p, platt)
        entry = {"n": len(y), "macro": macro(df),
                 "brier_raw": float(np.mean((p - y) ** 2)), "brier_platt": float(np.mean((pc - y) ** 2))}
        if is_campnet and cfg["model"].get("use_struct", True):
            pm, _ = predict(model, DataLoader(ds, batch_size=bs), device, zero_struct=True)
            entry["macro_struct_masked"] = macro(per_label_metrics(y, pm, thr))
        report["splits"][split] = entry
        if split == "test":
            plot_calibration(y, p, pc, out_dir / "calibration_test.png")
            sg = subgroups(ds.meta, y, p, thr); sg.to_csv(out_dir / "subgroups_test.csv", index=False)
            report["subgroups_test"] = sg.to_dict(orient="records")

    if is_campnet and "test" in data:
        ds = data["test"][0]
        idx = list(range(min(n_attention, len(ds))))
        sub = torch.utils.data.Subset(ds, idx)
        p, y, a = predict(model, DataLoader(sub, batch_size=len(idx)), device, return_attn=True)
        for j, i in enumerate(idx):
            plot_attention(np.asarray(ds.X[i], np.float32), a[j], p[j], y[j], out_dir / f"attention_test_{i}.png")

    (out_dir / "evaluation.json").write_text(json.dumps(report, indent=2, default=float))
    t = report["splits"].get("test", {}).get("macro", {})
    print(f"[{cfg['run']}] test macro: " + "  ".join(f"{k} {v:.3f}" for k, v in t.items()))
    if "temporal" in report["splits"]:
        tm = report["splits"]["temporal"]["macro"]
        print(f"[{cfg['run']}] temporal macro AUC {tm['AUC']:.3f}  AUPRC {tm['AUPRC']:.3f}")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--n-attention", type=int, default=4)
    a = ap.parse_args(argv)
    evaluate(a.ckpt, a.n_attention)


if __name__ == "__main__":
    main()
