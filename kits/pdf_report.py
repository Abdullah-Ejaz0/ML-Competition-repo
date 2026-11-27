"""Branded PDF Decision Report Generator (powered by fpdf2, 100% offline).

Generates a clean executive PDF for any prediction record — ideal for judge demos!
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict

from fpdf import FPDF


def _safe_text(text: Any) -> str:
    """Convert arbitrary text to Latin-1 safe string for core PDF fonts."""
    return str(text).encode("latin-1", errors="replace").decode("latin-1")


def build_prediction_pdf(record: Dict[str, Any], model_meta: Dict[str, Any]) -> bytes:
    """Render a professional single-page PDF decision report and return raw PDF bytes."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header Banner
    pdf.set_fill_color(30, 27, 75)
    pdf.rect(0, 0, 210, 32, style="F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_xy(14, 9)
    project = model_meta.get("project_name", "Technoverse 5.0 ML Solution")
    pdf.cell(0, 8, _safe_text(project), ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_x(14)
    pdf.cell(
        0,
        6,
        _safe_text(f"AI Decision & Explainability Report | Case #{record.get('id', 'N/A')} | {datetime.now().strftime('%Y-%m-%d %H:%M')}"),
        ln=True,
    )

    pdf.ln(14)
    pdf.set_text_color(15, 23, 42)

    # Prediction Verdict Box
    tier = str(record.get("risk_tier", "LOW")).upper()
    if tier == "HIGH":
        pdf.set_fill_color(254, 226, 226)
        pdf.set_draw_color(239, 68, 68)
    elif tier == "MEDIUM":
        pdf.set_fill_color(254, 243, 199)
        pdf.set_draw_color(245, 158, 11)
    else:
        pdf.set_fill_color(209, 250, 229)
        pdf.set_draw_color(16, 185, 129)

    pdf.set_font("Helvetica", "B", 13)
    score_val = record.get("score")
    score_txt = f"{score_val:.4f}" if isinstance(score_val, (int, float)) else "N/A"
    verdict_line = f"Verdict: {record.get('prediction_label', 'N/A')}   |   Priority Tier: {tier}   |   Score: {score_txt}"
    pdf.cell(0, 12, _safe_text(verdict_line), border=1, ln=True, fill=True)
    pdf.ln(4)

    # Recommended Action
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Recommended Workflow Action", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, _safe_text(record.get("recommended_action", "Review prediction and proceed according to standard operating procedure.")))
    pdf.ln(4)

    # Top SHAP / Explainability Drivers
    drivers = record.get("top_drivers", [])
    if drivers:
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 7, "Key Explainability Drivers (Why the Model Decided This)", ln=True)
        pdf.set_font("Helvetica", "", 10)
        for drv in drivers[:8]:
            feat = drv.get("feature", "")
            imp = drv.get("impact", 0.0)
            direction = "+" if float(imp) >= 0 else ""
            pdf.cell(95, 6, _safe_text(f"  - {feat}"), border=0)
            pdf.cell(45, 6, _safe_text(f"{direction}{float(imp):.4f}"), border=0, ln=True)
        pdf.ln(4)

    # Input Features Table
    inputs = record.get("inputs", {})
    if inputs:
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 7, "Submitted Input Summary", ln=True)
        pdf.set_font("Helvetica", "", 9)
        for k, v in list(inputs.items())[:24]:
            pdf.cell(75, 5.5, _safe_text(k), border=1)
            pdf.cell(105, 5.5, _safe_text(v), border=1, ln=True)
        pdf.ln(4)

    # Model Audit Footer
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(0, 6, "Model Audit & Generalization Metadata", ln=True)
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(
        0,
        5,
        _safe_text(
            f"Model: {model_meta.get('best_model_name', record.get('model_name', 'N/A'))} | "
            f"Val {model_meta.get('primary_metric', 'metric')}: {model_meta.get('cv_val_mean', 'N/A')} | "
            f"Generalization: {model_meta.get('generalization_status', 'N/A')} | "
            f"Size: {model_meta.get('model_size_mb', 'N/A')} MB | "
            f"CPU Latency: {model_meta.get('inference_ms_per_sample', 'N/A')} ms/row"
        ),
    )

    out = pdf.output()
    return bytes(out) if isinstance(out, (bytes, bytearray)) else out.encode("latin-1")
