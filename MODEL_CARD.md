# FEEDER-24 model card

**Run:** `python -m feeder24 train` builds everything, then `python -m feeder24 predict --test_dir <folder> --out <dir>` writes all three submission files. The UI is `python run.py feeder-app` (Streamlit).

**Footprint:** the bundle (`artifacts/feeder24/bundle.joblib`) is 14.8 MB. Training takes about 14 min on 24 cores (10 min of that is tuning the Task C margin). Prediction for 15 windows takes about 20 s, and repeated runs give byte-identical output.

## Data preparation
- **Units:** meter `ts` is UTC and is converted to PKT (+5 h). Per-feeder peak hours match the weather, so no meter has a shifted clock. 7 feeders (F04, F05, F13, F15, F24, F26, F33) logged **kW for months**; any reading over 50 is divided by 1000.
- **Bad meter rows:**
  - 2,273 duplicate rows are dropped.
  - **Frozen meters** (the link dropped and the same load and voltage repeat for 6–36 h) are marked missing: 4,958 rows in train and 1,150 in test.
  - Readings above 1.5× rated capacity are marked missing.
- **Off hours:** load or voltage of 0, plus every hour that overlaps a logged shed or trip, plus the 2 hours of pick-up after it, are excluded from the demand target. Shed intervals ending 00:00 cross midnight, and dates are day-first.
- **Rearranged feeders:** F40 (commissioned Feb 2026) took about 40% of F12's load. All load features are relative to the feeder's own last 7 days (level L = mean of its 24 h profile), and the transition week is excluded.
- **Complaints leakage:** in the archive, `complaints_24h` at (D, b) counts the 24 h ending at the end of block b, so it includes the trip being predicted. The test value is a 00:00 snapshot. Training therefore uses (D−1, block 3), which covers the same window.

## Validation
- Features use only the 7 days before the target day plus the target-day weather, which is what the test windows provide.
- 6-fold month-grouped CV: months are assigned round-robin so every fold mixes seasons, and 7 days are purged after each validation month.
- Jul–Oct 2025 is reported separately because the test target days are Jul–Oct 2026.
- The 5-window scoreboard was never used for tuning.

| Task | Model | CV result | Jul–Oct 2025 | Baseline |
|---|---|---|---|---|
| B demand | LightGBM (95 leaves, Huber α 0.3), 3 seeds; predicts the residual vs the 7-day hourly profile, weighted L² so the loss is in MW; adds peer features (same-category and same-station average profile and yesterday's load, same day-type profile, imputed-lag flag; feeders with no data in the week, e.g. F40 before commissioning, are left out of the averages) | RMSE **0.2798 MW**, R² 0.971, MSE 0.078, MAE 0.178, station-total RMSE 0.77 | 0.2897 | 7-day profile: 0.716 |
| A trip risk | LightGBM (7 leaves, 800 trees, feeder / category / station as categorical), 3 seeds, averaged with a depth-3 XGBoost; out-of-fold B forecasts and same-station block features as inputs; pre-Feb-2026 F12 treated as a separate feeder; storm, heat × load, age × load, ramp, voltage-stability and decayed-trip features | AUC **0.7775**, F1 0.293 (nested 0.293), PR-AUC 0.254, Brier 0.045, accuracy 0.901 | 0.7731 / 0.297 | feeder×block rate (out-of-fold): AUC 0.709 |
| C shedding | MILP per station-day (below) | mean cost **184.3** per station-day (stricter backtest, see below) | — | shed nothing: 863; previous setting: 185 |

- **Cut-off:** `trip_flag = trip_prob ≥ 0.135`. It maximises a smoothed F1 curve on out-of-fold predictions and was fixed before any test score. Probabilities are calibrated: mean prediction 0.052 against a 0.053 positive rate.
- **Each late change was kept only after a month-grouped CV win against the shipped model:** Task B peer features −0.0054 MW; Task A categorical ids + station features + F12 split + XGBoost +0.0034 AUC, +0.0009 F1 (Jul–Oct +0.0016 AUC, +0.0017 F1).
- **Forecast-error stress test (Task C):** 60 station-day cases planned on forecasts with 0/5/10/20% error and replayed against the truth. Cost per station-day for the final setting is 91 / 100 / 176 / 302, against 48 for a perfect-forecast oracle and 684 for shedding nothing. Our real station-level error is about 3–4%, closest to the 5% row, where the final setting is the best of the three shipped versions (100 vs 102 and 109). At 10%+ error a plain 8% margin is slightly better (169 vs 176).
- **Tried and dropped:** categorical XGBoost for Task A (F1 dropped), an upper-quantile σ for Task C (lost the backtest grid),  `feeder_id` as a numeric Task B feature, CatBoost for Task B (worse and 10 min slower), trip-cause and duration features, extra weather and analog-day features, season re-weighting, and blends with logistic regression or ExtraTrees (all within noise).

## Shedding plan (Task C)
For each station-day, a MILP is solved with scipy/HiGHS. It has:
- shed binaries, with critical feeders never shed;
- the exact pick-up term `1 + 0.12·min(k,3)` on the first hour back;
- the >2 h-run and >6 h/day penalties as exact linear slacks;
- an "accept overload" binary that makes the model always feasible and forbids pointless shedding in that hour.

The search stops on a node limit (300 at prediction, 30 during tuning), not a wall-clock limit, so results don't change from machine to machine. At 300 nodes the median optimality gap on the test station-days is about 0.1%. A greedy plan serves as a fallback, and the cheaper of the two is kept.

**Safety margin:** demand is planned at forecast × **1.04** plus **0.5 × σ(station, hour)**.
- **How it was chosen:** grid search over the margin (2–10%) and a per-hour station buffer (0–1×σ). Each candidate was scored on 450 backtest cases (30 days from Jun–Oct, 5 stations, 3 supply draws each), replaying the official rules against real demand.
- **σ estimate:** σ is the spread of the station's summed out-of-fold forecast error. It is measured on the station's clean feeders, scaled to the whole station when those feeders carry at least half its load, with feeders not yet commissioned counted as zero. That gives 69–126 days per hour. An earlier version required every feeder to be clean, which left 0–6 days for evening hours.
- **Masked hours in the backtest:** when a feeder was shed or tripped, its demand is not observed. Those hours get the error the station's clean feeders showed that hour, or a historical actual/forecast ratio, never zero.
- **Result:** with the improved forecasts, 4% + 0.5σ wins at 184.5 per station-day. The previous shipped setting (a plain 8% margin) scores 187.9 on the same cases, and neighbouring settings score 188–193, so the choice is not a lucky minimum. σ is about 1.2 MW per station.
- **Supply caveat:** supply for the backtest is synthetic, built from hourly supply/demand ratios in the test inputs with no labels used.

The F1 cut-off chosen on Jul–Oct rows alone (0.140) gives no better F1 there (0.2953 vs 0.2964 at the global cut-off), so the global 0.135 is kept.
