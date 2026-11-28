# FEEDER-24 model card

**Data preparation**
- **Meter fixes:** timestamps converted UTC→PKT; 7 feeders' kW readings converted to MW; 2,273 duplicates dropped; frozen meters (the same load and voltage for 3+ hours) and readings above 1.5× capacity marked missing.
- **Demand target:** excludes hours that were shed, tripped or read zero, plus the 2 pick-up hours after each.
- **F12→F40 load transfer:** load features are relative to each feeder's own last 7 days; pre-transfer F12 gets its own ID; F40 before commissioning is left out of peer averages.
- **Complaints:** train uses the previous day's last-block value, which matches the test 00:00 snapshot; the same-day value leaks the trip.

**Validation and results**
- **Method:** features use only the 7 days before the target day plus its weather. 6-fold month-grouped CV with a 7-day purge; Jul–Oct 2025 reported separately (the test is Jul–Oct); a forward test trains before Mar 2026 and scores Mar–Jun. The public scoreboard was never used for tuning.

| Task | CV result (Jul–Oct 2025) | Forward test | Baseline |
|---|---|---|---|
| B demand | RMSE **0.280 MW** (0.290), R² 0.971, MAE 0.178 | 0.312 | 7-day profile 0.716 |
| A trip risk | AUC **0.778** (0.773), F1 **0.293** (0.297), PR-AUC 0.254 | AUC 0.799 | feeder×block rate AUC 0.709 |
| C shedding | **184** cost per station-day | — | shed nothing 863 |

**Model choices and tuning**
- **B:** LightGBM (95 leaves, Huber loss), 3 seeds. It predicts each feeder's deviation from its 7-day hourly profile, using peer profiles from same-category and same-station feeders.
- **A:** LightGBM (7 leaves; feeder, category and station IDs as categories), 3 seeds, averaged with a depth-3 XGBoost. Inputs include out-of-fold B forecasts and same-station load, voltage and trip features.
- **C:** a mixed-integer program per station-day (scipy/HiGHS) with the exact replay rules (pick-up surge, 2 h and 6 h limits), plus a greedy fallback.
- **Tuning:** every change was kept only if it beat the shipped model on this CV. Dropped: CatBoost, categorical XGBoost, heat index, season weighting.

**Classification cut-off:** `trip_flag = trip_prob ≥ 0.135`. It maximises a smoothed F1 curve on out-of-fold predictions and was fixed before any test score. A nested check, choosing the cut-off on the other folds, gives the same F1 (0.293). Probabilities are calibrated: mean 0.052 against a 5.3% trip rate.

**Shedding safety margin:** each station is planned at forecast × **1.04** + **0.5σ**, where σ ≈ 1.2 MW is the station-level forecast error per hour. Chosen on 450 backtest station-days replayed against real demand (supply curves synthetic); it holds up best at our real 3–5% station-level error in a forecast-error stress test.

**Model size and run time:** the bundle is 14.8 MB. Full training takes 13.5 min on 24 CPU cores. Prediction for all 15 test windows takes about 20 s and is deterministic.
