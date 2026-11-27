---
name: ml-fullstack-mvp
description: >-
  Customize and launch the full-stack SaaS Web MVP (mvp_web/) and software kits
  (kits/: SQLite case workflow, multi-channel Email/Slack/Discord/WhatsApp alerts,
  PDF decision reports, AI Copilot chat, demo auth, tabular + ONNX vision adapters)
  for the live judge demo.
---

# Full-Stack SaaS Web MVP & Software Kits

Use this to turn the trained model into a product-like experience (beyond a form).

## Architecture
- **Web app (`mvp_web/`)**: a zero-build, offline-capable SPA served by FastAPI.
  - Launch: `python run.py web` (or `.\launch_web_mvp.ps1`). UI at `http://localhost:8080`, Swagger at `http://localhost:8080/docs`.
  - Reads the same `artifacts/model.joblib` as Streamlit/API. It reloads automatically when the model file changes.
- **Kits (`kits/`)**:
  - `ml_adapters.py`: `TabularPipelineAdapter` (wraps `src.inference.Predictor`, live SHAP drivers, demo presets) and
    `ONNXVisionAdapter` (`artifacts/model.onnx`, from `python dl/image_classifier.py export-onnx`), plus the **domain hooks**
    `compute_risk_tier()` and `recommend_action()`, which Streamlit uses too.
  - `database.py`: SQLite `artifacts/app_state.db`. Stores predictions, workflow status (Pending Review / Action Taken / Dismissed), notes and the alert log.
  - `messaging.py`: in-app, Email (SMTP), Discord/Slack webhook and Twilio SMS/WhatsApp. Falls back to `SIMULATED_LOCAL` with no credentials, so it is demo-safe offline.
  - `pdf_report.py`: one-click PDF decision report per case (fpdf2).
  - `assistant.py`: offline model-aware copilot (SHAP drivers, overfitting, stats, next action).
  - `auth.py`: demo roles `admin/admin123`, `analyst/analyst123`.

## Customization in about 10 minutes
1. **Domain actions**: rewrite `recommend_action()` and, if needed, `compute_risk_tier()` in `kits/ml_adapters.py` for the problem.
2. **Branding and risk**: `config.yaml → project.name / problem_statement / team`, and `app.positive_class`,
   `high_risk_threshold`, `medium_risk_threshold`, `high_risk_classes` (multiclass), `regression_high/medium`.
   These are display/workflow only and never change predictions.
3. **Copy**: edit wording in `mvp_web/templates/index.html` if the domain needs it (e.g. "Patients" instead of "Cases").
4. **Optional live alerts**: `cp .env.example .env`, then add a Discord/Slack webhook or a Gmail app password.
5. **Verify**: `python -m pytest tests/test_web.py -q`, then launch and click through: preset → predict → PDF → case status → copilot.
