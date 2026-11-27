---
name: ml-mvp-builder
description: >-
  Build, customize, and smoke-test the mandatory end-to-end ML MVP (Streamlit app +
  FastAPI REST backend) with live predictions, presets, risk tiers, batch uploads,
  SHAP explainability, history and model card.
---

# End-to-End ML MVP Builder

A standalone model or notebook does **not** satisfy the competition. Judges evaluate a live MVP integrated into a workflow.

## What already exists
1. **`app/streamlit_app.py`** (`python run.py app`), generated from the trained model's schema:
   - **Predict**: auto-built form, one-click presets (real holdout rows), prediction, probability chart, risk tier,
     recommended action, confidence, latency, and "Why this prediction?" (per-row SHAP).
   - **Batch**: CSV/Excel upload, risk-tier KPIs and filter, live metrics if labels are present, download, input template.
   - **History**: every prediction logged to SQLite with case status and notes, plus CSV export.
   - **Performance**: train / CV / holdout, fit diagnosis, leaderboard, params, holdout metrics, all figures, Optuna history.
   - **Explain**: permutation importance, SHAP summary, what-if curve for one feature.
   - **Data insights**: EDA figures, leakage and drift warnings. **About**: model card.
2. **`api/main.py`** (`python run.py api`): `GET /health`, `/schema`, `/model`; `POST /predict` (records), `/predict/file`, `/reload`. Swagger at `:8000/docs`.
3. **`mvp_web/`** (`python run.py web`): a SaaS-style alternative UI. See the `ml-fullstack-mvp` skill.
4. **`app/dl_app.py`**: image (torch or ONNX) and text model UI.

## Customization checklist (hours 4.5–5.5)
1. `config.yaml → project.*` (title, problem statement, team).
2. In `app/streamlit_app.py`: `APP_ICON`, `FIELD_LABELS` (friendly field names), `CLASS_MESSAGES`.
3. Domain actions: `recommend_action()` / `compute_risk_tier()` in `kits/ml_adapters.py` (shared with the web MVP).
4. `app.positive_class` and the risk thresholds in config.
5. Verify: `python -m pytest tests -q` (includes a headless app test), then click through every tab before 5:45 PM.
6. Offline check: no CDN needed. Streamlit and the web app both run without internet.
