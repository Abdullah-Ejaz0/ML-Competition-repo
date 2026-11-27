---
description: Train (fast first, then full), and summarise the leaderboard and generalisation.
---
Mode: $ARGUMENTS (default: fast)

1. Run `python run.py fast` (or `python run.py train` if the argument says full).
2. Read `reports/leaderboard.csv` and `artifacts/metrics.json`.
3. Summarise: selected model, CV ± std, train vs CV vs holdout, fit diagnosis, size (MB), latency, and how far it beats the dummy baseline.
4. If overfitting: suggest concrete regularisation or config changes. If underfitting: suggest features for `custom_features`.
