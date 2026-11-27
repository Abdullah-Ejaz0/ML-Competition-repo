---
description: Generate an audited, versioned submission and decide whether it is worth submitting.
---
1. Run `python run.py predict` (add `--proba` only if the metric needs probabilities).
2. Check the audit lines (row count, NaN, ID order, sample_submission columns, class mix / mean vs train).
3. Read `artifacts/submissions_log.csv`. Recommend submitting only if CV beat the previous submission (ties favour fewer submissions).
