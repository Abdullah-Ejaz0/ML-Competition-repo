"""Single source of truth for inference — used by the Streamlit app, FastAPI and batch CLI."""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import ROOT

DEFAULT_MODEL = ROOT / "artifacts" / "model.joblib"


class Predictor:
    def __init__(self, path: str | Path = DEFAULT_MODEL):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"No trained model at {self.path}. Run: python run.py train")
        b = joblib.load(self.path)
        self.bundle = b
        self.pipeline = b["pipeline"]
        self.task = b["task"]
        self.label_encoder = b.get("label_encoder")
        self.threshold = b.get("threshold")
        self.schema = b.get("schema", {})
        self.raw_columns = b.get("raw_columns", [])
        self.presets = b.get("presets", {})
        self.meta = b.get("meta", {})

    @property
    def classes(self) -> list:
        if self.label_encoder is None:
            return []
        return [str(c) for c in self.label_encoder.classes_]

    # ------------------------------------------------------------------ helpers
    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.columns = [str(c).strip() for c in df.columns]
        for c in self.raw_columns:
            if c not in df.columns:
                df[c] = np.nan
        for c, info in self.schema.items():
            if c in df.columns and info["kind"] == "numeric":
                df[c] = pd.to_numeric(df[c], errors="coerce")
        return df[self.raw_columns] if self.raw_columns else df

    def predict(self, df: pd.DataFrame | dict | list) -> pd.DataFrame:
        if isinstance(df, dict):
            df = pd.DataFrame([df])
        elif isinstance(df, list):
            df = pd.DataFrame(df)
        X = self._prepare(df)
        t0 = time.perf_counter()
        out = pd.DataFrame(index=X.index)
        if self.task == "classification":
            proba = self.pipeline.predict_proba(X) if hasattr(self.pipeline, "predict_proba") else None
            if proba is not None:
                if self.threshold is not None and proba.shape[1] == 2:
                    pred = (proba[:, 1] >= self.threshold).astype(int)
                else:
                    pred = proba.argmax(1)
                for i, c in enumerate(self.classes):
                    out[f"proba_{c}"] = proba[:, i]
                out["confidence"] = proba.max(1)
            else:
                pred = self.pipeline.predict(X)
            out.insert(0, "prediction", self.label_encoder.inverse_transform(np.asarray(pred).astype(int)))
        else:
            out.insert(0, "prediction", self.pipeline.predict(X))
        self.last_latency_ms = (time.perf_counter() - t0) * 1000
        return out

    def predict_one(self, row: dict) -> dict:
        r = self.predict(pd.DataFrame([row])).iloc[0].to_dict()
        return {k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()}
