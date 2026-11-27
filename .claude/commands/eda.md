---
description: Inspect the competition dataset, fill config.yaml, run EDA and summarise risks.
---
Dataset / notes: $ARGUMENTS

1. Look at the files in `data/` (shape, dtypes, `head`). Identify target, ID column, task type, date/text columns and obvious leakage columns.
2. Edit `config.yaml` (paths, target, id_column, drop_columns, date_columns, text_columns, metric = the metric the judges named, problem_statement).
3. Run `python run.py eda` and read `reports/eda_summary.md`.
4. Report in at most 10 bullets: imbalance/skew (suggest `log_target`), missingness, leakage suspects, adversarial-validation AUC with the recommended CV splitter (group/time column?), and config changes made.
