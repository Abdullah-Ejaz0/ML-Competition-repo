---
name: ml-submission-auditor
description: >-
  Validate test predictions and submission files before submitting to protect
  the Technoverse 5.0 tiebreaker (fewer submissions and shorter time taken).
  Use before every single submission.
---

# Pre-Submission Gate & Tiebreaker Auditor

Competition rule: *"Resubmissions are allowed; in case of accuracy ties, preference is given to fewer submissions and shorter time taken."*

## Mandatory Pre-Submission Checklist

Run `python run.py predict` and verify ALL 7 gates pass before submitting:

1. **Exact Row Count & ID Alignment**: Submission rows == test rows; IDs match `sample_submission` / `test.csv` in exact order.
2. **Exact Column Names & Dtypes**: Header names match expected submission schema; probabilities vs. integer class labels match metric requirements.
3. **Zero Invalid Values**: Zero `NaN`, `null`, `inf`, or `-inf` predictions.
4. **Distribution Sanity Check**: Compare predicted target mean, std, min, max, and class proportions against training target distribution. Flag massive unexplained shifts immediately!
5. **Strict CV Improvement Gate**: New submission MUST beat the previous submitted model's Validation CV score (or fix a verified bug). NEVER submit random parameter guesses.
6. **Zero Test Leakage Check**: Confirm threshold/preprocessing was computed ONLY on training folds / OOF validation predictions.
7. **Submission Budget Discipline**: Aim for **2–3 high-confidence submissions total**:
   - Submission #1 (~Hour 1.5): Clean verified baseline (secures early valid timestamp!).
   - Submission #2 (~Hour 4.0): Feature-engineered + Optuna-tuned best model.
   - Submission #3 (~Hour 5.3): Final validated ensemble / calibrated best model (ONLY if CV beats Submission #2!).
