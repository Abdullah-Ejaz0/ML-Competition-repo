---
name: ml-validation-guard
description: >-
  Design leak-free cross-validation schemes, verify generalization (train vs.
  validation gap), enforce zero test-set leakage, and perform OOF-only
  threshold optimization. Use before training any model or selecting thresholds.
---

# ML Validation & Generalization Guard

Directly satisfies the rubric criteria: *Models must generalize well (no overfitting & underfitting)* and *No manual threshold tuning after seeing test results*.

## Non-Negotiable Rules

1. **Choose the right CV splitter**:
   - Classification (i.i.d.): `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
   - Regression (i.i.d.): `KFold(n_splits=5, shuffle=True, random_state=42)` (or StratifiedKFold on binned target)
   - Entity/User/Patient/Location clusters: `GroupKFold` / `StratifiedGroupKFold` (NEVER leak the same group across train & val!)
   - Temporal / Sequential data: `TimeSeriesSplit` or strict chronological holdout (NEVER shuffle future into past!)
2. **Zero Preprocessing Leakage**:
   - Imputers, scalers, target encoders, TF-IDF vectorizers, PCA/SVD, and SMOTE/resampling MUST be fit ONLY inside each training fold (`sklearn.pipeline.Pipeline` or explicit per-fold fit).
   - NEVER call `.fit_transform()` on the full dataset before splitting.
3. **Always Measure Generalization Gap**:
   - Log both **Train CV** and **Val CV** on every run (`overfit_gap = train_score - val_score` for higher-is-better metrics).
   - Gap guidelines:
     - `gap <= 0.03`: Healthy generalization.
     - `0.03 < gap <= 0.08`: Mild overfitting -> increase regularization (`reg_alpha`, `reg_lambda`, `min_child_samples`, `max_depth`, `colsample_bytree`).
     - `gap > 0.08`: Strong overfitting -> simplify features, lower capacity, enable early stopping.
     - Both Train & Val poor: Underfitting -> engineer informative features or use stronger model family.
4. **Strict OOF-Only Threshold Optimization (Binary Classification)**:
   - Compute optimal probability threshold ONLY on Out-Of-Fold validation probabilities (`threshold.optimize: true in config.yaml`).
   - Freeze the threshold in `artifacts/metrics.json` and document it in `REPORT.md`. NEVER adjust thresholds after observing test/leaderboard results.
