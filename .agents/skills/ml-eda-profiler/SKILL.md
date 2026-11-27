---
name: ml-eda-profiler
description: >-
  Perform fast, comprehensive Exploratory Data Analysis (EDA), target/metric
  identification, missingness and outlier audits, target leakage detection, and
  train-vs-test adversarial validation at the start of an ML competition.
---

# ML EDA & Leakage Profiler

Run this skill within the first 20–30 minutes after the dataset drops.

## Procedure

1. **Inspect raw files** in `data/` (shapes, file sizes, formats: CSV, Parquet, JSON, images, audio, text).
2. **Update `config.yaml`** with dataset paths (`data.train_path`, `data.test_path`, `data.sample_submission_path`), `data.target`, `data.id_column`, `data.date_columns`, `data.text_columns`, `drop_columns`, `task.type` (auto/classification/regression) and `task.metric` (the judges' metric).
3. **Run automated EDA**:
   ```powershell
   python run.py eda
   ```
4. **Review `reports/eda_summary.md` and generated plots** for 6 critical findings:
   - **Target distribution**: Class imbalance ratio (binary/multiclass) or heavy skew/outliers (regression -> consider `log1p` target transform).
   - **Data types & cardinality**: Numeric, low-card categorical, high-card categorical, datetime columns, free-text columns.
   - **Missing value patterns**: Random vs. informative missingness (missing indicator flags often boost CV!).
   - **Duplicate rows & target conflicts**: Identical features with conflicting labels or duplicate IDs.
   - **Leakage red flags**: Columns with >0.95 correlation to target, post-event timestamps, or IDs monotonically correlated with target.
   - **Adversarial Validation (Train vs. Test AUC)**:
     - AUC ~ 0.50: Train & test are identically distributed -> standard `StratifiedKFold` / `KFold`.
     - AUC > 0.70: Distribution shift exists -> inspect top separating features (likely time or group split -> use `TimeSeriesSplit` or `GroupKFold`).
5. **Summarize findings** into a 10-bullet "Data Insights" section for `REPORT.md` so judges see deep problem understanding.
