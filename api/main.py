"""FastAPI service exposing the trained model.

python run.py api   ->  http://localhost:8000/docs  (interactive Swagger UI — nice to show judges)

POST /predict        {"records": [{"col": value, ...}, ...]}
POST /predict/file   multipart CSV upload
GET  /model          model metadata + metrics
GET  /schema         expected input fields
GET  /health
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.inference import Predictor  # noqa: E402

app = FastAPI(title="ML MVP API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
_P: Predictor | None = None


def P() -> Predictor:
    global _P
    if _P is None:
        try:
            _P = Predictor()
        except FileNotFoundError as e:
            raise HTTPException(503, str(e))
    return _P


class Records(BaseModel):
    records: list[dict[str, Any]]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": (ROOT / "artifacts" / "model.joblib").exists()}


@app.get("/schema")
def schema():
    return P().schema


@app.get("/model")
def model_info():
    m = ROOT / "artifacts" / "metrics.json"
    metrics = json.loads(m.read_text(encoding="utf-8")) if m.exists() else {}
    keep = ("task", "metric", "selected_model", "params", "cv_mean", "cv_std", "holdout_score", "fit_diagnosis",
            "model_size_mb", "latency_ms_per_row", "classes")
    return {"meta": P().meta, **{k: metrics.get(k) for k in keep}}


@app.post("/predict")
def predict(body: Records):
    if not body.records:
        raise HTTPException(400, "records is empty")
    out = P().predict(pd.DataFrame(body.records))
    return {"predictions": json.loads(out.to_json(orient="records")), "latency_ms": P().last_latency_ms}


@app.post("/predict/file")
async def predict_file(file: UploadFile = File(...)):
    raw = await file.read()
    df = pd.read_csv(io.BytesIO(raw)) if file.filename.lower().endswith(".csv") else pd.read_excel(io.BytesIO(raw))
    out = P().predict(df)
    return {"n": len(out), "predictions": json.loads(out.to_json(orient="records"))}


@app.post("/reload")
def reload_model():
    global _P
    _P = None
    P()
    return {"reloaded": True}
