"""Full-Stack SaaS Web MVP Server (FastAPI + Static SPA + Kits).

Run:
    python run.py web        (or: python -m uvicorn mvp_web.server:app --reload --port 8080)
Open:
    http://localhost:8080        (Full SaaS Web Application)
    http://localhost:8080/docs   (REST API Swagger Documentation)
"""
from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from kits.assistant import CopilotKit
from kits.auth import verify_credentials
from kits.database import AppDatabase
from kits.messaging import MessagingKit
from kits.ml_adapters import ONNXVisionAdapter, TabularPipelineAdapter
from kits.pdf_report import build_prediction_pdf
from src.config import ROOT as _ROOT

REPORTS_DIR = _ROOT / "reports"

load_dotenv(ROOT / ".env")

WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"
TEMPLATE_INDEX = WEB_DIR / "templates" / "index.html"

app = FastAPI(
    title="Technoverse 5.0 — Full-Stack ML MVP",
    description="End-to-end ML SaaS Web App with Live SHAP, Batch Triage, SQLite Workflow, Multi-Channel Alerts, PDF Reports & Copilot.",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/reports", StaticFiles(directory=str(REPORTS_DIR)), name="reports")

db = AppDatabase()
messaging = MessagingKit(db=db)
copilot = CopilotKit(db=db)
tabular_adapter = TabularPipelineAdapter()
vision_adapter = ONNXVisionAdapter()

_LAST_PREDICTION: Dict[str, Any] = {}


def refresh_adapters() -> None:
    if not tabular_adapter.is_ready:
        tabular_adapter.reload()
    else:
        tabular_adapter.maybe_reload()  # picks up a freshly retrained model automatically
    if not vision_adapter.is_ready:
        vision_adapter.reload()


# --- Request Schemas ---
class PredictRequest(BaseModel):
    features: Dict[str, Any]
    auto_alert: bool = True
    alert_channels: List[str] = Field(default_factory=lambda: ["in_app"])


class CaseUpdateRequest(BaseModel):
    workflow_status: str = Field(..., description="Pending Review | Action Taken | Dismissed")
    operator_note: str = ""


class SendMessageRequest(BaseModel):
    channel: str = Field(default="in_app", description="in_app | email | webhook | slack | discord | sms | whatsapp")
    recipient: str = ""
    subject: str
    message: str
    prediction_id: Optional[int] = None


class CopilotRequest(BaseModel):
    question: str


class LoginRequest(BaseModel):
    username: str
    password: str


# --- Frontend SPA Route ---
@app.get("/", response_class=HTMLResponse)
def serve_home():
    return HTMLResponse(TEMPLATE_INDEX.read_text(encoding="utf-8"))


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" rx="14" '
           'fill="#4C5FD5"/><circle cx="22" cy="40" r="6" fill="#fff"/><circle cx="32" cy="24" r="6" fill="#fff"/>'
           '<circle cx="44" cy="36" r="6" fill="#fff"/></svg>')
    return Response(content=svg, media_type="image/svg+xml")


# --- App Bootstrap & Model Info ---
@app.get("/api/bootstrap")
def bootstrap():
    refresh_adapters()
    exp_rows: List[Dict[str, Any]] = []
    lb_path = REPORTS_DIR / "leaderboard.csv"
    if lb_path.exists():
        lb = pd.read_csv(lb_path).head(15)
        lower = (tabular_adapter.meta or {}).get("primary_metric") in ("rmse", "mse", "mae", "log_loss")
        for _, r in lb.iterrows():
            gap = (r.cv_mean - r.train_mean) if lower else (r.train_mean - r.cv_mean)
            exp_rows.append({"stage": r.stage, "model_name": r.model, "cv_train_mean": float(r.train_mean),
                             "cv_val_mean": float(r.cv_mean), "cv_val_std": float(r.cv_std),
                             "overfit_gap": float(gap), "generalization_status": r.get("fit", "")})

    report_images = [
        "/reports/" + p.relative_to(REPORTS_DIR).as_posix()
        for p in sorted(REPORTS_DIR.glob("figures/*.png")) + sorted(REPORTS_DIR.glob("eda/*.png"))
    ]

    return {
        "tabular_ready": tabular_adapter.is_ready,
        "vision_ready": vision_adapter.is_ready,
        "meta": tabular_adapter.meta if tabular_adapter.is_ready else {},
        "vision_meta": vision_adapter.meta if vision_adapter.is_ready else {},
        "stats": db.get_dashboard_stats(),
        "experiments": exp_rows,
        "report_images": report_images,
    }


@app.post("/api/reload-models")
def reload_models():
    t_ok = tabular_adapter.reload()
    v_ok = vision_adapter.reload()
    return {"tabular_ready": t_ok, "vision_ready": v_ok}


# --- Auth Kit Endpoint ---
@app.post("/api/auth/login")
def login(req: LoginRequest):
    session = verify_credentials(req.username, req.password)
    if not session:
        raise HTTPException(status_code=401, detail="Invalid credentials (try admin/admin123 or analyst/analyst123)")
    return session


# --- Prediction Endpoints (Tabular + Batch + Vision) ---
@app.post("/api/predict")
def predict_single(req: PredictRequest):
    refresh_adapters()
    if not tabular_adapter.is_ready:
        raise HTTPException(status_code=503, detail="No trained model found. Run `python run.py train` first.")

    result = tabular_adapter.predict_one(req.features)
    pred_id = db.save_prediction(
        modality=result["modality"],
        model_name=result["model_name"],
        input_payload=req.features,
        prediction_label=result["prediction_label"],
        score=result["score"],
        risk_tier=result["risk_tier"],
        top_drivers=result["top_drivers"],
        recommended_action=result["recommended_action"],
    )
    result["id"] = pred_id

    alerts_fired = []
    if req.auto_alert and result["risk_tier"] == "HIGH":
        alerts_fired = messaging.auto_alert_if_high_risk(
            prediction_id=pred_id,
            risk_tier=result["risk_tier"],
            label=result["prediction_label"],
            score=result["score"],
            recommended_action=result["recommended_action"],
            channels=req.alert_channels,
        )
    result["alerts_fired"] = alerts_fired
    _LAST_PREDICTION.clear()
    _LAST_PREDICTION.update(result)
    return result


@app.post("/api/predict/batch-csv")
async def predict_batch_csv(file: UploadFile = File(...)):
    refresh_adapters()
    if not tabular_adapter.is_ready:
        raise HTTPException(status_code=503, detail="No trained model found.")
    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}")

    results = tabular_adapter.predict_batch(df)
    high_cnt = sum(1 for r in results if r["risk_tier"] == "HIGH")
    med_cnt = sum(1 for r in results if r["risk_tier"] == "MEDIUM")
    low_cnt = sum(1 for r in results if r["risk_tier"] == "LOW")
    return {
        "filename": file.filename,
        "total_rows": len(results),
        "summary": {"HIGH": high_cnt, "MEDIUM": med_cnt, "LOW": low_cnt},
        "rows": results[:500],
    }


@app.post("/api/predict/image")
async def predict_image(file: UploadFile = File(...)):
    refresh_adapters()
    if not vision_adapter.is_ready:
        raise HTTPException(status_code=503, detail="No ONNX vision model in artifacts/model.onnx (python dl/image_classifier.py export-onnx).")
    img_bytes = await file.read()
    result = vision_adapter.predict_image_bytes(img_bytes)
    pred_id = db.save_prediction(
        modality="vision",
        model_name=result["model_name"],
        input_payload={"filename": file.filename},
        prediction_label=result["prediction_label"],
        score=result["score"],
        risk_tier=result["risk_tier"],
        top_drivers=result["top_drivers"],
        recommended_action=result["recommended_action"],
    )
    result["id"] = pred_id
    _LAST_PREDICTION.clear()
    _LAST_PREDICTION.update(result)
    return result


# --- Case History, Workflow & PDF Export ---
@app.get("/api/cases")
def list_cases(limit: int = Query(50, ge=1, le=200), risk_tier: str = Query("ALL")):
    return {"cases": db.list_predictions(limit=limit, risk_tier=risk_tier), "stats": db.get_dashboard_stats()}


@app.patch("/api/cases/{case_id}")
def update_case(case_id: int, req: CaseUpdateRequest):
    ok = db.update_workflow_status(case_id, req.workflow_status, req.operator_note)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Case #{case_id} not found")
    return {"updated": True, "case_id": case_id, "workflow_status": req.workflow_status}


@app.get("/api/cases/{case_id}/pdf")
def download_case_pdf(case_id: int):
    record = db.get_prediction(case_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Case #{case_id} not found")
    meta = tabular_adapter.meta if tabular_adapter.is_ready else vision_adapter.meta
    pdf_bytes = build_prediction_pdf(record, meta)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="decision_report_case_{case_id}.pdf"'},
    )


# --- Messaging & Alerts Endpoints ---
@app.get("/api/messages")
def list_messages(limit: int = Query(50, ge=1, le=200)):
    return {"messages": db.list_notifications(limit=limit)}


@app.post("/api/messages/send")
def send_message(req: SendMessageRequest):
    return messaging.dispatch(
        channel=req.channel,
        recipient=req.recipient,
        subject=req.subject,
        message=req.message,
        prediction_id=req.prediction_id,
    )


# --- Model-Aware Copilot Chat ---
@app.post("/api/copilot")
def ask_copilot(req: CopilotRequest):
    meta = tabular_adapter.meta if tabular_adapter.is_ready else vision_adapter.meta
    latest = _LAST_PREDICTION or (db.list_predictions(limit=1)[0] if db.list_predictions(limit=1) else None)
    answer = copilot.reply(req.question, model_meta=meta, latest_prediction=latest)
    return {"reply": answer}
