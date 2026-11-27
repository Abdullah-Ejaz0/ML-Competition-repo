# Demo script + judge Q&A

## 3-minute demo flow

1. **Problem (20s)**: "The task is ___. Users need ___. Our MVP lets them ___."
2. **Live app (60s)**: Predict tab. Enter a realistic case, show the prediction and confidence, then open *Why this prediction?* (SHAP).
   Batch tab: upload a CSV, download predictions. If the file has labels, the app scores them live.
3. **How the model is integrated (20s)**: "The same saved pipeline (preprocessing + model) is loaded by the app, the REST API (`/docs`) and
   the batch CLI, so training and serving can't drift apart."
4. **Model choice (30s)**: Performance tab, leaderboard. "We compared N model families under the same K-fold CV. ___ won on `<metric>`.
   It beats the dummy baseline by ___."
5. **Generalisation (30s)**: train ___ / CV ___ / holdout ___ and the learning curve. "The holdout was used once, after model selection."
6. **Tuning (20s)**: Optuna history plot. "Bayesian optimisation over bounded, log-scaled spaces with CV as the objective."

## Likely questions and answers

**Why this model?** Tabular data with mixed types and non-linear interactions. Gradient-boosted trees are the state of the art there:
they handle missing values, need no scaling, and are fast. It won the CV comparison against linear, RF, ET and other boosters, and was
the simplest model within one standard deviation of the best.

**How did you tune hyperparameters?** Optuna's TPE sampler (Bayesian optimisation), seeded for reproducibility. Learning rate and
regularisation are searched on log scales, tree depth and leaves are bounded, the objective is mean K-fold CV score, and unpromising
trials are pruned after the first folds. There's a hard time cap per model.

**Why these parameters?** (Read them from the model card.) For example: a low learning rate with more trees generalises better. Leaves and depth
cap complexity. Subsample and colsample add randomness that reduces variance. L1/L2 penalise large leaf weights.

**How do you know it doesn't overfit?** The train-to-CV gap is ___. The holdout score matches CV within ___. The learning curve shows the
validation score plateauing near the training score. All preprocessing sits inside the Pipeline, so it's fitted per fold with no leakage.

**Underfitting?** It clearly beats the dummy baseline, and the training score is not saturated-low. The learning curve shows ___.

**Did you tune the threshold on test data?** No. It's either the default, or chosen on out-of-fold training predictions before the holdout
was ever scored.

**Why this metric?** (Classification) Classes are imbalanced (___x), so accuracy is misleading. Macro-F1 / ROC-AUC weight the minority class.
(Regression) RMSE penalises large errors, and R² gives the share of variance explained.

**Class imbalance?** Stratified splits plus `class_weight="balanced"`. SMOTE inside the CV pipeline is an option (`src/extras.py`).

**Missing values / categoricals?** Median imputation plus missing-indicator flags. One-hot encoding for low cardinality with rare levels grouped.
Cross-fitted target encoding for high cardinality.

**Model size / speed?** ___ MB, ___ ms per row (shown in the app header). We avoided large models that brought no gain.

**What would you do with more time?** More domain features, error analysis on the worst residuals and confused classes,
probability calibration, and monitoring for data drift.

**Deep learning (if used)?** A pretrained EfficientNet-B0 (5.3M params) or MiniLM (22M) instead of a large model. Two-phase fine-tuning,
AdamW with a one-cycle LR schedule, label smoothing, augmentation, and early stopping on validation macro-F1.
