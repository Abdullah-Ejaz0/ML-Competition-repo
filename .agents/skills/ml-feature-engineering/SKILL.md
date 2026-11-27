---
name: ml-feature-engineering
description: >-
  Systematically engineer domain-specific and statistical features inside
  leak-free pipelines, verifying every feature group via CV ablation so only
  CV-improving features are retained.
---

# ML Feature Engineering & Ablation Playbook

## Core Principle

Every feature addition MUST be tested against the locked CV baseline. **Keep a feature group ONLY if Val CV improves AND Train-Val gap does not blow up.**

## High-ROI Feature Families

1. **Missingness Signals**:
   - Row-wise missing count (`n_missing`) + binary missingness flags for columns with >5% NaNs.
2. **Numeric Interactions & Ratios**:
   - Domain ratios (e.g., `price / area`, `debt / income`, `clicks / impressions`), differences, log1p transforms on heavy-tailed skewed features (`skew > 1.5`).
3. **Group Aggregations (Fit Safely)**:
   - For key categorical columns (`cat`), compute group mean/std/min/max of top numeric features and deviation from group mean (`x - group_mean`).
   - Compute statistics ONLY from training fold when target-related; for unsupervised feature aggregations, ensure consistent mapping at inference time inside the pipeline!
4. **Categorical Encoding**:
   - Low cardinality (<= 15): OneHotEncoder (`handle_unknown="ignore"`) or native categorical support in LightGBM/CatBoost.
   - High cardinality (> 15): Frequency encoding + fold-internal `TargetEncoder` (`sklearn.preprocessing.TargetEncoder`, built-in cross-fitting!).
   - Rare categories (<1% frequency): Collapse into `"__RARE__"` to prevent overfitting.
5. **Datetime Decomposition**:
   - Year, month, day, dayofweek, is_weekend, hour, cyclical sin/cos encodings (`sin(2*pi*hour/24)`), elapsed days since reference date.
6. **Text Columns Inside Tabular Data**:
   - Basic stats (`char_len`, `word_count`, `digit_ratio`, `upper_ratio`) + `TfidfVectorizer(max_features=300, ngram_range=(1,2))` -> `TruncatedSVD(n_components=16)` inside `ColumnTransformer`.

## Integration Requirement

All feature engineering logic MUST live inside `src/features.py` (as scikit-learn `BaseEstimator, TransformerMixin` transformers inside the saved `Pipeline`) so that `app/streamlit_app.py` and `api/main.py` receive raw user inputs and apply identical transformations with **zero train-serve skew**.

## Already built into this repo's pipeline (don't re-implement)
- Missing-indicator flags (`SimpleImputer(add_indicator=True)`) and the row-wise `n_missing` count (`preprocessing.add_missing_count`).
- One-hot encoding with rare levels grouped (`min_frequency=5`) up to `max_onehot_cardinality`. Above that, cross-fitted `TargetEncoder`.
- Dates (`data.date_columns`): year/month/day/dow/doy/hour/is_weekend/days-since plus cyclical sin/cos for month and dow.
- Text (`data.text_columns`): TF-IDF uni+bi-grams. Add length/word-count stats in `custom_features` if useful.
- Optional winsorising (`preprocessing.clip_outliers`), `log_target` for skewed regression, and lag/rolling helpers in
  `src/extras.py` and `templates/timeseries_starter.py`.
Domain ratios, interactions and group aggregations go in `src/features.py::custom_features` (it must work on a single row too).
For group aggregations that need the full dataset, compute the mapping on the training data, save it to
`artifacts/`, and look it up inside `custom_features`. Never use target values in it.
