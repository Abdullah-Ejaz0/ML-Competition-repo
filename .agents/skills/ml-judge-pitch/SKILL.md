---
name: ml-judge-pitch
description: >-
  Generate the competition technical report (REPORT.md), Model Card, and
  structured 5-minute live judge demo script directly mapped to every
  Technoverse 5.0 evaluation criterion.
---

# Judge Pitch & Technical Justification Generator

Use this skill in the final 45 minutes (5:15–6:00 PM) so every rubric item is explicitly answered with quantitative proof.

## Generate `REPORT.md` Covering All 8 Judge Questions

1. **Problem Statement & Solution Workflow**: How the MVP solves the real user problem end-to-end (not just a standalone model).
2. **Exploratory Data Insights**: Key dataset traits (size, imbalance/skew, missingness, leakage checks, adversarial validation).
3. **Validation & Anti-Leakage Strategy**: Exact CV scheme, pipeline encapsulation, Train vs. Val generalization table proving no overfitting/underfitting, and confirmation of **zero test-set threshold tuning** (OOF-only threshold if applicable).
4. **Model Selection Ladder**: Side-by-side table from `reports/leaderboard.csv` showing Dummy -> Linear -> RF -> LightGBM -> XGBoost -> CatBoost -> Tuned/Ensemble.
5. **Hyperparameter Tuning Evidence**: Optuna trial count, search space rationale, optimization history & parameter importance charts, and before-vs-after CV gain.
6. **Efficiency & Architecture Justification**: Model size (MB), parameter count, and CPU inference latency (ms/sample) — explicitly justifying why we avoided unnecessarily large models.
7. **Model Explainability (SHAP)**: Top global drivers + concrete example of local prediction explanation.
8. **Live MVP & API Integration**: Architecture diagram (`Raw Input -> Saved Sklearn/ONNX Pipeline -> FastAPI + Streamlit UI -> Actionable Output`).

## 5-Minute Live Judge Demo Script

- **0:00–0:45 (Problem & Workflow)**: State the problem and show the Streamlit MVP home screen.
- **0:45–2:15 (Live End-to-End Demo)**: Click a preset realistic case -> predict live -> show confidence + actionable guidance + live SHAP explanation ("why the model made this call"). Then upload a batch CSV in Tab 2 and show instant batch scoring & download.
- **2:15–3:45 (Engineering Rigor — Performance & Explain tabs, or the web MVP Model Audit view)**: Show the Model Comparison table (Train vs. Val gap proving generalization), Optuna tuning curve, Efficiency comparison (size & latency), and confirm OOF-only threshold & zero leakage.
- **3:45–4:30 (Production API)**: Flash `http://localhost:8000/docs` (`python run.py api`) or `http://localhost:8080/docs` (web MVP) (FastAPI Swagger UI) to prove reusable backend integration.
- **4:30–5:00 (Q&A Readiness)**: Keep `REPORT.md` and `reports/leaderboard.csv` open to answer any judge question with exact numbers.
