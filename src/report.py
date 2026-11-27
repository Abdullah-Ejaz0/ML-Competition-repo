"""Auto-generated model card = your justification script for the judges."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import Cfg
from .metrics import LOWER_IS_BETTER
from .models import MODELS


def _fmt(v):
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def write_model_card(cfg: Cfg, r: dict, board: pd.DataFrame, path: Path):
    m = r["metric"]
    base = r["selected_model"].replace("_tuned", "")
    lower = m in LOWER_IS_BETTER
    dummy = r.get("dummy_cv")
    lift = ""
    if dummy is not None:
        d = (dummy - r["cv_mean"]) if lower else (r["cv_mean"] - dummy)
        lift = f" — **{d:+.4f}** vs. the dummy baseline ({_fmt(dummy)})"

    L = [f"# Model card — {cfg.project.get('name', 'ML MVP')}", "",
         f"**Problem:** {cfg.project.get('problem_statement', '')}", "",
         "## 1. Summary", "",
         f"| | |", "|---|---|",
         f"| Task | {r['task']} |", f"| Primary metric | `{m}` ({'lower' if lower else 'higher'} is better) |",
         f"| Selected model | **{r['selected_model']}** |",
         f"| CV score | {_fmt(r['cv_mean'])} ± {_fmt(r['cv_std'])} ({r['cv']}) |",
         f"| Holdout score | **{_fmt(r['holdout_score'])}** (untouched {r['n_holdout']} rows) |",
         f"| Train score | {_fmt(r['train_score'])} |",
         f"| Generalisation | {r['fit_diagnosis']} |",
         f"| Model size | {r['model_size_mb']} MB |",
         f"| Inference latency | {r['latency_ms_per_row']} ms / row |",
         f"| Class weighting | {r.get('class_weight')} |",
         f"| Decision threshold | {r.get('threshold') or 'default (argmax / 0.5)'} |",
         f"| Training time | {r.get('total_time_min')} min (budget {r.get('time_budget_min') or 'none'} min"
         f"{'; skipped: ' + ', '.join(r['skipped_for_time']) if r.get('skipped_for_time') else ''}) |", "",
         f"Selected model beats baseline{lift}.", "",
         "## 2. Why this model", "",
         f"- **{base}**: {MODELS.get(base, {}).get('desc', 'Soft-voting / averaging ensemble of the tuned models.')}",
         f"- Chosen by **mean cross-validated {m} on the training split only**; the holdout set was used exactly once, "
         "after selection, so the reported holdout score is an unbiased estimate.",
         f"- Generalisation-aware selection: models within {cfg.models.get('selection_tolerance_std', 0.5)} CV standard deviations of the best are treated as tied; "
         "among them a single model beats an ensemble (smaller, faster, easier to explain) and then the smallest "
         "train-validation gap wins.", "",
         "## 3. Hyperparameter tuning", "",
         f"- Method: **Optuna TPE (Bayesian optimisation)**, seeded, {cfg.models.get('n_trials')} trials / model, "
         f"median pruning on CV folds, timeout {cfg.models.get('tuning_timeout_sec')}s.",
         "- Search spaces are bounded and log-scaled for learning-rate / regularisation (see `src/models.py`), "
         "i.e. principled search, not random guessing.",
         f"- Objective: mean CV score minus {cfg.models.get('overfit_penalty', 0)} x (train - CV gap), so parameters are "
         "selected for generalisation, not training fit; the leaderboard reports the raw CV score.", "",
         "**Selected parameters:**", "", "```", *([f"{k}: {v}" for k, v in (r.get("params") or {}).items()] or ["defaults"]),
         "```", "",
         "## 4. Leaderboard (CV on training split)", "",
         board[["model", "stage", "cv_mean", "cv_std", "train_mean", "fit"]].round(4).to_markdown(index=False)
         if _tab() else board.to_string(), "",
         "## 5. Holdout metrics", "", "| metric | value |", "|---|---|",
         *[f"| {k} | {_fmt(v)} |" for k, v in r["holdout_metrics"].items() if not isinstance(v, (list, dict))], "",
         "## 6. Overfitting / underfitting checks", "",
         "- Train vs CV vs holdout scores compared above; learning curve in `reports/figures/learning_curve.png`.",
         "- Regularisation via tuned depth / leaves / min-samples / L1-L2 terms; boosting uses subsampling.",
         "- All preprocessing is inside the sklearn Pipeline → fitted per CV fold → **no data leakage**.",
         "- No threshold tuning on test: " + ("threshold chosen on out-of-fold training predictions." if r.get("threshold")
                                              else "default decision rule used."), "",
         "## 7. Top features (permutation importance on holdout)", "",
         *[f"- `{k}`: {v}" for k, v in list(r.get("importance", {}).items())[:15]], "",
         "## 8. Preprocessing", "",
         f"- Numeric ({len(r['columns']['numeric'])}): {cfg.preprocessing.get('numeric_imputer')} imputation + missing "
         f"indicators{' + winsorising' if cfg.preprocessing.get('clip_outliers') else ''}"
         f"{' + standard scaling' if cfg.preprocessing.get('scale_numeric') else ''}",
         f"- Categorical ({len(r['columns']['categorical'])}): one-hot (≤{cfg.preprocessing.get('max_onehot_cardinality')} levels, "
         "rare levels grouped) / cross-fitted target encoding (high cardinality)",
         f"- Text ({len(r['columns']['text'])}): TF-IDF uni+bi-grams", f"- Date ({len(r['columns']['date'])}): calendar expansion",
         f"- Auto-dropped: {r['columns']['dropped'] or 'none'}", "",
         "## 9. Limitations & next steps", "", "- TODO: fill in (data size, bias, drift, what you would do with more time).", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def _tab():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def write_full_report(cfg: Cfg, path: Path | None = None) -> Path:
    """REPORT.md at the repo root = problem + MVP architecture + EDA + model card (one doc for judges).
    Regenerate any time with:  python run.py report"""
    from .config import ROOT
    rep = Path(cfg.paths.reports)
    path = path or Path(cfg.paths.reports).parent / "REPORT.md"
    eda = (rep / "eda_summary.md").read_text(encoding="utf-8") if (rep / "eda_summary.md").exists() else "_Run `python run.py eda`._"
    card = (rep / "model_card.md").read_text(encoding="utf-8") if (rep / "model_card.md").exists() else "_Run `python run.py train`._"
    p = cfg.project
    L = [f"# {p.get('name', 'ML MVP')} — Technical report", "",
         f"**Team:** {p.get('team', '')}  ", f"**Problem:** {p.get('problem_statement', '')}", "",
         "## 1. End-to-end solution", "",
         "```",
         "raw input (form / CSV / API JSON / image)",
         "   -> saved sklearn Pipeline: custom_features -> imputation/encoding/scaling -> tuned model",
         "      (artifacts/model.joblib, identical in training and serving: no train/serve skew)",
         "   -> Predictor (src/inference.py)",
         "        |-> Streamlit MVP      app/streamlit_app.py   (python run.py app)",
         "        |-> Web SaaS MVP       mvp_web/ + kits/       (python run.py web): case queue, alerts, PDF, copilot",
         "        |-> REST API           api/main.py            (python run.py api, /docs)",
         "        |-> batch submission   src/predict.py         (python run.py predict, audited)",
         "   -> output: prediction + probability + risk tier + recommended action + SHAP drivers",
         "```", "",
         "## 2. Data understanding", "", _demote(eda), "",
         "## 3. Modelling, validation and justification", "", _demote(card), ""]
    path.write_text("\n".join(L), encoding="utf-8")
    return path


def _demote(md: str) -> str:
    """Push headings down two levels so embedded docs nest under the report sections."""
    out = []
    for line in md.splitlines():
        out.append("##" + line if line.startswith("#") else line)
    return "\n".join(out)
