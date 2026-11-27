# CLAUDE.md — Technoverse 5.0 ML competition repo

6-hour build (12:00–18:00), then live judging. Deliverable: a **working end-to-end MVP** (Streamlit app + API) that uses the
trained model. A model or notebook on its own does not count. AI tools are allowed.

## Hardware
Run `python run.py doctor` first. Two laptops are possible: this dev machine (RTX 5060 8 GB, 34 GB RAM: fine-tune ViTs and
DeBERTa locally) and possibly an i3 / 8 GB CPU-only laptop (use embed modes, small models, Colab for fine-tuning).
All DL scripts auto-select the GPU. Windows: use `python -m streamlit` / `python -m uvicorn`. On CPU keep `tuning_timeout_sec` ≤ 300.

## How the repo works
- `config.yaml` is the only file that must change: data paths, `target`, `id_column`, `metric` (use the judges' metric), column types.
- `src/features.py::custom_features` is where domain features go. It runs inside the saved pipeline, so the app and API get them automatically.
- `python run.py eda | fast | train | predict | app | api` (see README). Use `--config configs/x.yaml` for another config.
- One saved bundle, `artifacts/model.joblib`, is loaded by `src/inference.py::Predictor`, which the app, API and batch CLI all use.
- Three front ends on the same model: Streamlit (`python run.py app`), a SaaS-style web app with case queue, alerts, PDF and copilot
  (`python run.py web`, `mvp_web/` + `kits/`), and the REST API (`python run.py api`). Domain risk/action logic is in
  `kits/ml_adapters.py::compute_risk_tier / recommend_action` (shared by both UIs).
- Non-tabular, one script per problem type (all with time budgets + a `python run.py dlapp` UI mode):
  `dl/image_classifier.py` (CNN / ViT / DINOv2 / CLIP), `dl/object_detection.py` (YOLO11 / RT-DETR, seg, pose),
  `dl/segmentation.py` (SegFormer, per-pixel), `dl/text_classifier.py` (TF-IDF / embeddings / DeBERTa),
  `dl/multilabel.py`, `dl/ner.py`, `dl/forecasting.py` (backtested LightGBM vs baselines), `dl/recommender.py`,
  `dl/rag_qa.py` (local document Q&A + summarisation), `dl/unsupervised.py` (clustering, anomalies), `dl/audio_classifier.py`.
  **Start with the `ml-problem-router` skill** to map the problem statement to the right script.
  The decision table is in `docs/MODEL_GUIDE.md`: always run the fast tier first and move up only on a real validation gain.
- `python -m pytest tests -q` must stay green: smoke tests (3 demo tasks), app, web MVP, DL templates and
  `tests/test_robustness.py` (deleted config keys, removed or misspelled models, uninstalled packages, task switch, deleted kits/).
- `python scripts/train_all_models.py` trains EVERY model on this laptop; results are in `reports/model_matrix.md`.
- Removing a model: delete it from `models.candidates` (tabular) or just don't run that DL script. Unknown or removed
  names are skipped with a warning. Switching models overwrites `artifacts/` safely (DL scripts retire the other variant).

## Environment is frozen (do NOT install or upgrade packages on competition day)
- Every model was verified on this laptop with the exact versions in `requirements-lock.txt` (`reports/model_matrix.md`).
- Third-party skills (scikit-learn, shap, transformers, statistical-analysis, torch-geometric) have "Installation"
  sections that pin other versions. **Ignore them.** Use what is installed. Never run `pip install -U`, `uv pip install`
  or a torch reinstall without the user explicitly asking.
- Known traps already fixed: torch and torchvision must both be `+cu128` builds; `huggingface-hub<2.0` (transformers 5.x);
  `protobuf>=7.36` (DeBERTa/SentencePiece tokenizers).
- If something does break: `pip install -r requirements-lock.txt`, then `python -m pytest tests -q`.

## Rules that map to the judging rubric (never break these)
1. All preprocessing stays inside the sklearn Pipeline. Never `fit` on the full data before splitting.
2. The holdout is scored once, after selection. Model and parameter choices come from CV only.
3. The threshold (binary) comes only from out-of-fold training predictions (`threshold.optimize`). Never adjust it after seeing holdout or test results.
4. Report train vs CV vs holdout and the fit diagnosis. Fix overfitting (regularise, simplify) before adding complexity.
5. Tune with Optuna (`src/models.py` search spaces). The objective is CV − `overfit_penalty`·gap. Never hand-pick parameters.
6. Don't use a bigger model unless its CV gain exceeds `selection_tolerance_std`·std (single model > ensemble when tied).
7. **Everything must finish inside the 6-hour build.** Never remove the time budgets (`models.time_budget_min`,
   `--time_budget_min`) or raise epochs/trials without checking the clock. The final full `train` starts by 16:00 at the latest.
   On huge data, prefer embed modes / `fast` / subsampling over waiting.
8. Submissions: `python run.py predict` audits and versions every file. Ties favour fewer submissions, so only resubmit on a real CV gain.

## When asked to adapt to the dataset
1. Inspect the data (`head`, dtypes, target, ID, leakage-looking columns such as post-event timestamps or IDs correlated with the target).
2. Edit `config.yaml`. Run `python run.py eda` and read `reports/eda_summary.md` (leakage, adversarial AUC, imbalance, skew).
3. `python run.py fast` gives a working model. Then `python run.py app`. Get to a working MVP first, and improve after that.
4. Add features in `custom_features`. Keep a feature only if `fast` CV improves without widening the gap.
5. Customise the app: `FIELD_LABELS`, `CLASS_MESSAGES`, `recommend_action()` in `app/streamlit_app.py`, and `app.positive_class` in config.
6. Final `python run.py train` (also writes `REPORT.md`). Fill in section 9 of `reports/model_card.md`. Use `docs/JUDGES.md` for the pitch.

## Claude Code customizations (`.claude/`)
- Slash commands: `/eda`, `/train`, `/tune`, `/mvp`, `/audit-sub`, `/pitch`
- Subagents: `eda-leakage-auditor`, `ml-model-engineer`, `mvp-fullstack-builder`, `submission-auditor` (haiku), `judge-pitch-reviewer`
- Skills: `ml-problem-router` (use first), `ml-eda-profiler`, `ml-validation-guard`, `ml-feature-engineering`, `ml-tabular-modeling`, `ml-deep-learning-efficient`,
  `ml-mvp-builder`, `ml-fullstack-mvp`, `ml-submission-auditor`, `ml-judge-pitch`
- Third-party reference skills (vetted; MIT/BSD/Apache): `scikit-learn`, `shap`, `transformers`, `statistical-analysis`
  (e.g. is model A significantly better than B across folds?), `torch-geometric` (only if the problem is a graph; PyG is
  NOT installed), plus Anthropic's `frontend-design` (polish the web MVP's look) and `webapp-testing` (Playwright UI checks;
  needs `pip install playwright && playwright install chromium`). Never follow their install/upgrade steps (see above).
- A SessionStart hook (`.claude/hooks/session_start.py`) injects the data, model and submission status at the start of each session.
