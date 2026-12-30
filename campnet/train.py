"""Training loop following the paper:
- adaptive weighted BCE, pos_weight_c = (N - n_c) / (n_c + eps) from training counts
- adaptive optimiser (AdamW; exact optimiser/LR not reported in the paper)
- ReduceLROnPlateau on the combined val metric (0.5*AUC + 0.5*accuracy),
  relative threshold + cooldown
- gradient clipping, up to 200 epochs, early stopping, best checkpoint kept

Usage:  python -m campnet.train --config configs/default.yaml --run campnet
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from .baselines import ResNetECG
from .dataset import ECGDataset
from .labels import CLASSES
from .metrics import selection_score
from .model import CaMPNet


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def build_model(mcfg: dict) -> nn.Module:
    kind = mcfg.get("type", "campnet")
    kw = {k: v for k, v in mcfg.items() if k != "type"}
    if kind == "campnet":
        return CaMPNet(n_classes=len(CLASSES), **kw)
    if kind == "resnet":
        return ResNetECG(n_classes=len(CLASSES), **kw)
    raise ValueError(kind)


def load_config(path, run: str) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    runs = cfg.pop("runs", {})
    if run not in runs:
        raise KeyError(f"run '{run}' not in config; available: {list(runs)}")
    model = {**cfg.get("model", {}), **runs[run].get("model", {})}
    out = {**cfg, **{k: v for k, v in runs[run].items() if k != "model"}}
    out["model"], out["run"] = model, run
    return out


@torch.no_grad()
def predict(model, loader, device, zero_struct=False, return_attn=False):
    model.eval()
    probs, ys, attn = [], [], []
    for b in loader:
        x = b["x"].to(device); f = b["feats"].to(device); m = b["mask"].to(device); d = b["demo"].to(device)
        if zero_struct:                                    # feature masking at inference
            f, m = torch.zeros_like(f), torch.zeros_like(m)
        out = model(x, f, m, d, return_attn=return_attn)
        if return_attn:
            out, a = out
            attn.append(a["cls_to_patch"].float().cpu().numpy())
        probs.append(torch.sigmoid(out.float()).cpu().numpy()); ys.append(b["y"].numpy())
    res = (np.concatenate(probs), np.concatenate(ys))
    return (*res, np.concatenate(attn)) if return_attn else res


def logits_of(probs):
    p = np.clip(probs, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def train(cfg: dict):
    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg["output_dir"]) / cfg["run"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    t = cfg["train"]
    tr, va = ECGDataset(cfg["data_dir"], "train"), ECGDataset(cfg["data_dir"], "val")
    nw = 0 if os.name == "nt" else t.get("num_workers", 2)   # Windows: worker processes would copy the memmap
    tl = DataLoader(tr, batch_size=t["batch_size"], shuffle=True, num_workers=nw, drop_last=len(tr) > t["batch_size"],
                    pin_memory=device.type == "cuda", persistent_workers=nw > 0)
    vl = DataLoader(va, batch_size=t["batch_size"] * 2, num_workers=nw, persistent_workers=nw > 0)

    model = build_model(cfg["model"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{cfg['run']}] params: {n_params/1e6:.2f}M  device: {device}  train/val: {len(tr)}/{len(va)}")

    n_c = tr.y.sum(0); N = len(tr)
    pos_weight = torch.tensor((N - n_c) / (n_c + 1e-6), dtype=torch.float32)
    pos_weight = pos_weight.clamp(max=t.get("max_pos_weight", 1e4)).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=t.get("lr_factor", 0.5), patience=t.get("lr_patience", 3),
        threshold=t.get("lr_threshold", 1e-3), threshold_mode="rel", cooldown=t.get("lr_cooldown", 1),
        min_lr=t.get("min_lr", 1e-7))
    use_amp = device.type == "cuda" and t.get("amp", True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best, bad, history = -np.inf, 0, []
    for epoch in range(1, t["epochs"] + 1):
        model.train(); t0 = time.time(); tot = 0.0
        for b in tl:
            x = b["x"].to(device, non_blocking=True); y = b["y"].to(device)
            f, m, d = b["feats"].to(device), b["mask"].to(device), b["demo"].to(device)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(x, f, m, d).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), t.get("grad_clip", 1.0))
            scaler.step(opt); scaler.update()
            tot += loss.item() * len(x)
        probs, ys = predict(model, vl, device)
        score, mac = selection_score(ys, probs, cfg.get("threshold", 0.5))
        sched.step(score)
        rec = {"epoch": epoch, "train_loss": tot / len(tr), "val_score": score, "val_auc": mac["AUC"],
               "val_acc": mac["Accuracy"], "lr": opt.param_groups[0]["lr"], "sec": time.time() - t0}
        history.append(rec)
        print(f"[{cfg['run']}] ep {epoch:3d} loss {rec['train_loss']:.4f} valAUC {mac['AUC']:.4f} "
              f"valAcc {mac['Accuracy']:.4f} score {score:.4f} lr {rec['lr']:.2e} ({rec['sec']:.0f}s)")
        if score > best + t.get("min_delta", 1e-4):
            best, bad = score, 0
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch, "val_score": score},
                       out_dir / "best.pt")
        else:
            bad += 1
            if bad >= t.get("early_stop_patience", 10):
                print(f"[{cfg['run']}] early stopping at epoch {epoch}")
                break
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(f"[{cfg['run']}] best val score {best:.4f} -> {out_dir/'best.pt'}")
    return out_dir / "best.pt"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", default="campnet")
    a = ap.parse_args(argv)
    train(load_config(a.config, a.run))


if __name__ == "__main__":
    main()
