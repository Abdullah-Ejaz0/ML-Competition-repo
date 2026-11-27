---
description: Tune the top models with Optuna, try the OOF-weighted ensemble, and report before/after.
---
Arguments (optional, e.g. "40 trials, top 3"): $ARGUMENTS

1. Set `models.tune_top_k`, `models.n_trials` and `models.tuning_timeout_sec` in `config.yaml` from the arguments (keep the timeout ≤ 300 on this laptop).
2. Run `python run.py train`.
3. From the log and `reports/leaderboard.csv`, report baseline → tuned CV for each tuned model, the blend weights and ensemble CV,
   which model was selected and why (selection rule), the train-val gap, and the top SHAP / permutation drivers.
