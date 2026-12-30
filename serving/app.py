"""Online prediction interface (paper's 'Deployment' section).

- Upload a 12-lead ECG CSV (5000 rows x 12 lead columns, or 12 x 5000), age, sex,
  optional 9 machine features -> multilabel predictions + attention heatmap.
- Users rate predictions 1-5 stars with their experience level; feedback is
  stored as JSON in a SQLite backend database.

Run:  MODEL_CKPT=outputs/campnet/best.pt uvicorn serving.app:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import io
import json
import os
import sqlite3
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from campnet.features import FEATURE_NAMES, standardize           # noqa: E402
from campnet.labels import CLASSES                                 # noqa: E402
from campnet.signals import N_LEADS, TARGET_LEN, preprocess         # noqa: E402
from campnet.train import build_model                              # noqa: E402

CKPT = Path(os.environ.get("MODEL_CKPT", ROOT / "outputs" / "campnet" / "best.pt"))
DB_PATH = Path(os.environ.get("FEEDBACK_DB", ROOT / "serving" / "feedback.db"))

app = FastAPI(title="CaMPNet ECG comorbidity detection")
STATE: dict = {}


def db():
    con = sqlite3.connect(DB_PATH)
    con.execute("CREATE TABLE IF NOT EXISTS predictions (id TEXT PRIMARY KEY, created TEXT, payload TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS feedback (id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT, payload TEXT)")
    return con


@app.on_event("startup")
def load():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg["model"]); model.load_state_dict(ck["model"]); model.eval()
    stats = json.loads((Path(cfg["data_dir"]) if Path(cfg["data_dir"]).is_absolute()
                        else ROOT / cfg["data_dir"]).joinpath("stats.json").read_text())
    STATE.update(model=model, cfg=cfg, stats=stats, threshold=cfg.get("threshold", 0.5))
    db().close()


def parse_ecg_csv(raw: bytes) -> np.ndarray:
    first = raw.split(b"\n", 1)[0].decode("utf-8", "ignore")
    has_header = any(ch.isalpha() and ch not in "eE" for ch in first)   # lead names, not 1e-3
    df = pd.read_csv(io.BytesIO(raw), header=0 if has_header else None)
    arr = df.apply(pd.to_numeric, errors="coerce").values.astype(np.float32)
    if arr.shape[1] == N_LEADS:
        arr = arr.T
    if arr.shape[0] != N_LEADS:
        raise HTTPException(400, f"expected 12 leads, got array of shape {arr.shape}")
    return arr


@app.get("/")
def index():
    return FileResponse(ROOT / "serving" / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model": STATE["cfg"]["run"], "classes": CLASSES}


@app.post("/predict")
async def predict(file: UploadFile = File(...), age: float = Form(...), sex: str = Form(...),
                  features: str = Form("{}")):
    sig = parse_ecg_csv(await file.read())
    x = preprocess(sig)                                        # same preprocessing as training
    try:
        fdict = json.loads(features or "{}")
    except json.JSONDecodeError:
        raise HTTPException(400, "features must be a JSON object")
    raw = np.array([[float(fdict[n]) if fdict.get(n) not in (None, "") else np.nan for n in FEATURE_NAMES]])
    st = STATE["stats"]
    f, m = standardize(raw, {"mean": st["feat_mean"], "std": st["feat_std"]})
    s = {"m": 1.0, "male": 1.0, "f": 0.0, "female": 0.0}.get(sex.strip().lower(), 0.5)
    demo = np.array([[(age - st["age_mean"]) / st["age_std"], s]], np.float32)

    model = STATE["model"]
    with torch.no_grad():
        args = (torch.from_numpy(x)[None], torch.from_numpy(f), torch.from_numpy(m), torch.from_numpy(demo))
        if STATE["cfg"]["model"].get("type", "campnet") == "campnet":
            logits, attn = model(*args, return_attn=True)
            attention = attn["cls_to_patch"][0].numpy().tolist()
        else:
            logits, attention = model(*args), None
    probs = torch.sigmoid(logits)[0].numpy()
    thr = STATE["threshold"]
    result = {
        "prediction_id": str(uuid.uuid4()),
        "probabilities": {c: round(float(p), 4) for c, p in zip(CLASSES, probs)},
        "predicted_labels": [c for c, p in zip(CLASSES, probs) if p >= thr],
        "threshold": thr,
        "attention": attention,
        "features_used": [n for n, v in zip(FEATURE_NAMES, m[0]) if v > 0],
        "signal_preview": x[:, ::5].round(3).tolist(),         # 12 x 1000 for plotting
    }
    con = db()
    con.execute("INSERT INTO predictions VALUES (?,?,?)", (result["prediction_id"], datetime.now(timezone.utc).isoformat(),
                json.dumps({"age": age, "sex": sex, "features": fdict, "probabilities": result["probabilities"]})))
    con.commit(); con.close()
    return result


class Feedback(BaseModel):
    prediction_id: str
    rating: int = Field(ge=1, le=5)
    experience_level: str
    comment: str | None = None


@app.post("/feedback")
def feedback(fb: Feedback):
    con = db()
    con.execute("INSERT INTO feedback (created, payload) VALUES (?, ?)",
                (datetime.now(timezone.utc).isoformat(), fb.model_dump_json()))
    con.commit(); con.close()
    return {"status": "stored"}


@app.get("/feedback")
def list_feedback(limit: int = 50):
    con = db()
    rows = con.execute("SELECT created, payload FROM feedback ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    con.close()
    return [{"created": c, **json.loads(p)} for c, p in rows]
