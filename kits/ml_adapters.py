"""ML adapters for the web MVP (mvp_web/) and Streamlit app.

* TabularPipelineAdapter wraps src.inference.Predictor (artifacts/model.joblib) and exposes the
  metadata format the web front-end expects, plus live SHAP drivers.
* ONNXVisionAdapter loads artifacts/model.onnx + artifacts/vision_metadata.json
  (export with: python dl/image_classifier.py export-onnx).

>>> EDIT THE TWO DOMAIN HOOKS BELOW ON COMPETITION DAY (shared by the web app AND Streamlit) <<<
"""
from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.config import ROOT, load_config

ART = ROOT / "artifacts"


# ============================================================================ DOMAIN HOOKS
def compute_risk_tier(task_type: str, score: Optional[float], label: Any = None, app_cfg: dict | None = None) -> str:
    """HIGH / MEDIUM / LOW. Display + workflow only, NEVER changes the model's prediction.
    binary: score = P(positive class); multiclass: label in app.high_risk_classes -> HIGH;
    regression: thresholds app.regression_high / app.regression_medium on the predicted value."""
    a = app_cfg or {}
    if score is None:
        return "LOW"
    if task_type == "binary":
        return "HIGH" if score >= a.get("high_risk_threshold", 0.7) else \
            "MEDIUM" if score >= a.get("medium_risk_threshold", 0.4) else "LOW"
    if task_type == "multiclass":
        if str(label) in [str(c) for c in (a.get("high_risk_classes") or [])]:
            return "HIGH"
        return "MEDIUM" if score < 0.6 else "LOW"  # low-confidence predictions need a human look
    hi, med = a.get("regression_high"), a.get("regression_medium")
    if hi is not None and score >= hi:
        return "HIGH"
    if med is not None and score >= med:
        return "MEDIUM"
    return "LOW"


def recommend_action(task_type: str, risk_tier: str, label: Any) -> str:
    """What should the USER do with this prediction? Rewrite for the problem domain (judges love this)."""
    if task_type == "binary":
        if risk_tier == "HIGH":
            return f"Immediate attention required ({label}). Trigger priority review and notify the operations team."
        if risk_tier == "MEDIUM":
            return f"Borderline signal ({label}). Schedule a secondary check and monitor closely."
        return f"Low risk ({label}). Routine handling."
    if task_type == "multiclass":
        if risk_tier == "HIGH":
            return f"Class '{label}' is flagged as critical: escalate to the specialist queue."
        if risk_tier == "MEDIUM":
            return f"Predicted '{label}' with low confidence: route to manual review."
        return f"Route case to the workflow queue for class '{label}'."
    return f"Use the predicted estimate ({label}) for planning; review if it crosses business thresholds."
# =========================================================================================


class TabularPipelineAdapter:
    modality = "tabular"

    def __init__(self, model_path: Path = ART / "model.joblib"):
        self.model_path = Path(model_path)
        self.P = None
        self.meta: Dict[str, Any] = {}
        self._bg = None
        self._mtime = None
        self.reload()

    # ------------------------------------------------------------------ loading
    def reload(self) -> bool:
        if not self.model_path.exists():
            self.P, self.meta = None, {}
            return False
        from src.inference import Predictor
        self.P = Predictor(self.model_path)
        self._mtime = self.model_path.stat().st_mtime
        self._bg = None
        self.cfg = load_config()
        self.app_cfg = dict(self.cfg.get("app") or {})
        self.meta = self._build_meta()
        return True

    def maybe_reload(self):
        if self.model_path.exists() and self.model_path.stat().st_mtime != self._mtime:
            self.reload()

    @property
    def is_ready(self) -> bool:
        return self.P is not None

    @property
    def task_type(self) -> str:
        if self.P.task == "regression":
            return "regression"
        return "binary" if len(self.P.classes) == 2 else "multiclass"

    def positive_class(self) -> Optional[str]:
        if self.task_type != "binary":
            return None
        pc = self.app_cfg.get("positive_class")
        if pc is not None and str(pc) in self.P.classes:
            return str(pc)
        m = self._metrics()
        per = (m.get("holdout_metrics") or {}).get("per_class") or {}
        sup = {c: per[c]["support"] for c in self.P.classes if c in per}
        return min(sup, key=sup.get) if len(sup) == 2 else self.P.classes[1]

    def _metrics(self) -> dict:
        p = ART / "metrics.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def _build_meta(self) -> Dict[str, Any]:
        m = self._metrics()
        P = self.P
        schema = {}
        for c, i in P.schema.items():
            if i["kind"] == "numeric":
                schema[c] = {"dtype": "numeric", "median": i["median"], "is_int": i.get("is_int", False),
                             "min": i["min"], "max": i["max"]}
            elif i["kind"] == "categorical":
                schema[c] = {"dtype": "categorical", "categories": i["options"][:200], "default": i["mode"]}
            elif i["kind"] == "date":
                schema[c] = {"dtype": "text", "default": i.get("max") or ""}
            else:
                schema[c] = {"dtype": "text", "default": i.get("example", "")}
        lower = m.get("metric") in ("rmse", "mse", "mae", "log_loss")
        gap = None
        if "train_score" in m and "cv_mean" in m:
            gap = (m["cv_mean"] - m["train_score"]) if lower else (m["train_score"] - m["cv_mean"])
        diag = m.get("fit_diagnosis", "")
        status = "OVERFITTING" if diag.startswith("OVERFIT") else "UNDERFITTING" if diag.startswith("UNDERFIT") \
            else "MILD OVERFIT" if diag.startswith("mild") else "HEALTHY"
        pc = self.positive_class()
        neg = [c for c in P.classes if c != pc][0] if pc else None
        proj = self.cfg.get("project") or {}
        return {
            "project_name": proj.get("name", "ML MVP"),
            "problem_summary": proj.get("problem_statement", ""),
            "best_model_name": m.get("selected_model", P.meta.get("model_name")),
            "task_type": self.task_type,
            "primary_metric": m.get("metric"),
            "cv_val_mean": m.get("cv_mean"),
            "cv_val_std": m.get("cv_std"),
            "cv_train_mean": m.get("train_score"),
            "holdout_score": m.get("holdout_score"),
            "overfit_gap": gap,
            "generalization_status": status,
            "fit_diagnosis": diag,
            "n_splits": self.cfg.split.get("cv_folds"),
            "model_size_mb": m.get("model_size_mb"),
            "inference_ms_per_sample": m.get("latency_ms_per_row"),
            "oof_threshold": m.get("threshold") if m.get("threshold") is not None else 0.5,
            "positive_label_name": pc, "negative_label_name": neg, "label_classes": P.classes,
            "feature_cols": list(P.schema),
            "feature_schema": schema,
            "sample_presets": list(P.presets.values()),
            "sample_preset_names": list(P.presets.keys()),
            "best_params": m.get("params"),
            "justification_notes": (
                f"{m.get('selected_model')} selected by {m.get('cv')} cross-validated {m.get('metric')} "
                f"({m.get('cv_mean', float('nan')):.4f} ± {m.get('cv_std', 0):.4f}); untouched holdout "
                f"{m.get('holdout_score', float('nan')):.4f}. Fit: {diag}. Tuned with Optuna TPE (CV objective with "
                f"overfit penalty). Size {m.get('model_size_mb')} MB, {m.get('latency_ms_per_row')} ms/row."
                if m else ""),
        }

    # ------------------------------------------------------------------ prediction
    def _drivers(self, row_df: pd.DataFrame, class_idx: Optional[int], top_k=8) -> List[Dict[str, Any]]:
        try:
            from src.explain import explain_row
            if self._bg is None:
                from src.data import load_train
                tr = load_train(self.cfg)
                self._bg = self.P._prepare(tr.drop(columns=[self.cfg.data.target]).sample(min(200, len(tr)), random_state=0))
            ex = explain_row(self.P.pipeline, self.P._prepare(row_df), self._bg, class_idx=class_idx, top=top_k)
            return [{"feature": str(f), "impact": round(float(v), 5)} for f, v in zip(ex.feature, ex.contribution)]
        except Exception:
            imp = self._metrics().get("importance") or {}
            return [{"feature": f"{k} (global)", "impact": round(float(v), 5)} for k, v in list(imp.items())[:top_k]]

    def _score(self, out_row: pd.Series):
        task = self.task_type
        if task == "binary":
            pc = self.positive_class()
            return float(out_row.get(f"proba_{pc}", np.nan)), self.P.classes.index(pc)
        if task == "multiclass":
            label = str(out_row["prediction"])
            return float(out_row.get("confidence", np.nan)), self.P.classes.index(label)
        return float(out_row["prediction"]), None

    def predict_one(self, features: Dict[str, Any]) -> Dict[str, Any]:
        if not self.is_ready:
            raise RuntimeError("No trained model found. Run `python run.py train`.")
        t0 = time.perf_counter()
        row_df = pd.DataFrame([features])
        out = self.P.predict(row_df).iloc[0]
        task = self.task_type
        score, cls_idx = self._score(out)
        label = out["prediction"] if task != "regression" else f"{float(out['prediction']):,.4f}"
        tier = compute_risk_tier(task, score, label, self.app_cfg)
        probs = {c.replace("proba_", ""): round(float(v), 4) for c, v in out.items() if str(c).startswith("proba_")}
        return {
            "modality": self.modality, "model_name": self.meta.get("best_model_name"), "task_type": task,
            "prediction_label": str(label), "score": None if score != score else round(score, 5),
            "threshold": self.meta.get("oof_threshold") if task == "binary" else None,
            "risk_tier": tier, "recommended_action": recommend_action(task, tier, label),
            "top_drivers": self._drivers(row_df, cls_idx), "probabilities": probs,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def predict_batch(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        if not self.is_ready:
            raise RuntimeError("No trained model found.")
        out = self.P.predict(df)
        task = self.task_type
        rows = []
        for idx, (_, r) in enumerate(out.iterrows()):
            score, _ = self._score(r)
            label = r["prediction"] if task != "regression" else f"{float(r['prediction']):,.4f}"
            tier = compute_risk_tier(task, score, label, self.app_cfg)
            rows.append({"row_index": idx, "prediction_label": str(label),
                         "score": None if score != score else round(score, 5), "risk_tier": tier,
                         "recommended_action": recommend_action(task, tier, label)})
        return rows


class ONNXVisionAdapter:
    """artifacts/model.onnx + artifacts/vision_metadata.json (python dl/image_classifier.py export-onnx)."""

    modality = "vision"

    def __init__(self, onnx_path: Path = ART / "model.onnx", meta_path: Path = ART / "vision_metadata.json"):
        self.onnx_path, self.meta_path = Path(onnx_path), Path(meta_path)
        self.session = None
        self.meta: Dict[str, Any] = {}
        self.reload()

    def reload(self) -> bool:
        if self.onnx_path.exists() and self.meta_path.exists():
            import onnxruntime as ort
            self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self.session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
            return True
        return False

    @property
    def is_ready(self) -> bool:
        return self.session is not None

    def predict_image_bytes(self, image_bytes: bytes) -> Dict[str, Any]:
        from PIL import Image
        if not self.is_ready:
            raise RuntimeError("No ONNX vision model found in artifacts/model.onnx.")
        t0 = time.perf_counter()
        size = int(self.meta.get("img_size", 224))
        classes = self.meta["class_names"]
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        # same preprocessing as training eval transform: resize short side -> center crop
        w, h = img.size
        s = int(size / float(self.meta.get("crop_pct", 0.875))) / min(w, h)
        img = img.resize((max(size, round(w * s)), max(size, round(h * s))))
        w, h = img.size
        l, t = (w - size) // 2, (h - size) // 2
        img = img.crop((l, t, l + size, t + size))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        mean = np.array(self.meta.get("mean", [0.485, 0.456, 0.406]), np.float32)
        std = np.array(self.meta.get("std", [0.229, 0.224, 0.225]), np.float32)
        arr = (arr - mean) / std
        x = np.transpose(arr, (2, 0, 1))[None, ...]
        logits = self.session.run(None, {self.session.get_inputs()[0].name: x})[0][0]
        e = np.exp(logits - logits.max())
        probs = e / e.sum()
        idx = int(probs.argmax())
        conf, label = float(probs[idx]), classes[idx]
        app_cfg = dict(load_config().get("app") or {})
        tier = compute_risk_tier("multiclass", conf, label, app_cfg)
        return {
            "modality": self.modality, "model_name": self.meta.get("model_name", "onnx_vision"),
            "task_type": "multiclass", "prediction_label": label, "score": round(conf, 5), "risk_tier": tier,
            "recommended_action": recommend_action("multiclass", tier, label),
            "top_drivers": [{"feature": f"P({c})", "impact": round(float(p), 4)}
                            for c, p in sorted(zip(classes, probs), key=lambda kv: -kv[1])[:5]],
            "probabilities": {c: round(float(p), 4) for c, p in zip(classes, probs)},
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
