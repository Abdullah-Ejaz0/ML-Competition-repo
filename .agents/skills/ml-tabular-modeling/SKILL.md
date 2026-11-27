---
name: ml-tabular-modeling
description: >-
  Execute the full tabular competition modeling ladder in this repo: baseline comparison,
  LightGBM/XGBoost/CatBoost, Optuna Bayesian tuning with overfit penalty, OOF-weighted
  ensembling, generalisation-aware selection, and efficiency benchmarking.
---

# Tabular Competition Modeling Workflow

Everything runs from one command (`python run.py train`, or `python run.py fast` for a quick pass), driven by `config.yaml → models:`.

## Step 1: Model ladder (baseline CV)
`models.candidates` are all scored on identical CV folds (`split.cv_folds`, splitter chosen from `split.group_column` / `split.time_column` / stratification):
1. **dummy**: sanity floor. Every model must beat it, or the fit diagnosis says UNDERFIT.
2. **linear** (LogisticRegression / Ridge): interpretable, low-variance baseline.
3. **random_forest / extra_trees**: bagging baselines.
4. **hist_gb / lightgbm / xgboost / catboost**: gradient boosting.
5. Optional: `svm`, `knn`, `mlp`, `decision_tree`, `naive_bayes` (add to `candidates`; avoid svm/knn above ~20k rows).

Results go to `reports/leaderboard.csv`: `cv_mean`, `cv_std`, `train_mean`, the `fit` diagnosis (train-val gap) and `fit_sec`.
Model size (MB) and latency (ms/row) of the selected model are in `artifacts/metrics.json`.

## Step 2: Hyperparameter tuning (Optuna)
- The top `models.tune_top_k` non-dummy models are tuned with **TPE (seeded) + MedianPruner**, `models.n_trials` trials, and a `models.tuning_timeout_sec` cap.
- Search spaces live in `src/models.py` (`_sp_*`). They are bounded, with learning rate and regularisation on log scales. Edit them there; never hand-pick values.
- Objective = mean CV score − `models.overfit_penalty` × max(0, train − CV). This deliberately prefers parameters that generalise.
- Evidence: `reports/figures/optuna_<model>.png` (history) and `reports/optuna_<model>.csv` (all trials). Best params go to `artifacts/metrics.json`.

## Step 3: Ensembling (only kept if it earns it)
- `models.ensemble: true` with `ensemble_method: weighted` fits non-negative blend weights (SLSQP) on **out-of-fold** predictions
  of the tuned models (log-loss / normalised MSE proxy). The blend is then CV-scored like any other model.
- Selection (`models.selection: generalization`): models within `selection_tolerance_std` × CV-std of the best are treated as tied.
  Among those, a single model beats the ensemble, then the smallest train-val gap wins ("avoid unnecessarily large models").

## Step 4: Evaluation, explainability, artifacts
- The holdout (`split.holdout_size`) is scored once, after selection. Results: `artifacts/metrics.json`, figures in `reports/figures/`
  (confusion / ROC-PR / calibration or residuals, learning curve, permutation importance, SHAP summary).
- `artifacts/model.joblib` holds the pipeline refit on all data (`refit_full`). `reports/model_card.md` and `REPORT.md` are regenerated.

## Iteration loop for features
1. Add a feature in `src/features.py::custom_features`.
2. `python run.py fast` and compare `cv_mean` and the gap in the leaderboard.
3. Keep it only if CV improves and the gap does not widen. Do one full `python run.py train` near the end.
