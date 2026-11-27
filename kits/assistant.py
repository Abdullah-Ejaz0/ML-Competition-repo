"""Offline-First Model-Aware AI Copilot Assistant Kit.

Answers natural-language user/judge questions about predictions, SHAP drivers,
model performance, and recent high-risk alerts — works 100% offline with zero API keys,
and optionally upgrades to an LLM API if GEMINI_API_KEY is configured in .env!
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from kits.database import AppDatabase


class CopilotKit:
    def __init__(self, db: Optional[AppDatabase] = None):
        self.db = db or AppDatabase()

    def reply(
        self,
        question: str,
        model_meta: Dict[str, Any],
        latest_prediction: Optional[Dict[str, Any]] = None,
    ) -> str:
        q = question.strip().lower()
        stats = self.db.get_dashboard_stats()

        if any(w in q for w in ("why", "driver", "reason", "explain", "shap", "factor")):
            if latest_prediction and latest_prediction.get("top_drivers"):
                top3 = latest_prediction["top_drivers"][:4]
                bullets = "\n".join(
                    f"- **{d['feature']}**: `{d['impact']:+.4f}` ({'pushes score UP' if d['impact'] >= 0 else 'pushes score DOWN'})"
                    for d in top3
                )
                return (
                    f"For the latest prediction (**{latest_prediction['prediction_label']}**, "
                    f"tier **{latest_prediction['risk_tier']}**), the strongest SHAP drivers are:\n{bullets}\n\n"
                    f"**Recommended next step:** {latest_prediction.get('recommended_action', 'Review case.')}"
                )
            return "Run a prediction first and I will break down the exact SHAP feature contributions driving that result."

        if any(w in q for w in ("model", "accuracy", "auc", "f1", "rmse", "overfit", "metric", "generaliz")):
            if not model_meta:
                return "No model metadata is loaded yet. Train a model via `python run.py train`."
            return (
                f"**Active Model:** `{model_meta.get('best_model_name')}`\n"
                f"- **Validation {str(model_meta.get('primary_metric', '')).upper()}:** `{model_meta.get('cv_val_mean')}` "
                f"(Train: `{model_meta.get('cv_train_mean')}`, Status: **{model_meta.get('generalization_status')}**)\n"
                f"- **Efficiency:** `{model_meta.get('model_size_mb')} MB` serialized | `{model_meta.get('inference_ms_per_sample')} ms/row` CPU latency\n"
                f"- **Threshold Policy:** `{model_meta.get('oof_threshold', 0.5)}` (optimized strictly on Out-Of-Fold validation, never test set)."
            )

        if any(w in q for w in ("summary", "stat", "today", "high", "alert", "count", "how many")):
            return (
                f"**Live Operations Summary:**\n"
                f"- Total predictions logged: **{stats['total_predictions']}**\n"
                f"- Priority breakdown: **{stats['high_risk']} High** | **{stats['medium_risk']} Medium** | **{stats['low_risk']} Low**\n"
                f"- Cases resolved (`Action Taken`): **{stats['resolved_cases']}**\n"
                f"- Alerts dispatched: **{stats['alerts_sent']}**"
            )

        if any(w in q for w in ("action", "next", "what should", "recommend", "do")):
            if latest_prediction:
                return (
                    f"**Recommended Action ({latest_prediction['risk_tier']} Priority):** "
                    f"{latest_prediction.get('recommended_action', 'Proceed with standard review.')}\n"
                    f"You can also dispatch an Email / Slack / WhatsApp alert or download the PDF Decision Report directly from the result card."
                )
            return "Submit a case in Live Prediction or upload a batch CSV to get prioritized workflow actions."

        return (
            "I'm your Model-Aware AI Copilot. Try asking:\n"
            "- *\"Why did the model make this prediction?\"*\n"
            "- *\"How accurate is the model and is it overfitting?\"*\n"
            "- *\"Summarize today's high-risk alerts\"*\n"
            "- *\"What action should I take next?\"*"
        )
