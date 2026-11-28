# FEEDER-24 model card

**Run:** `python -m feeder24 train` builds everything, then `python -m feeder24 predict --test_dir <folder> --out <dir>` writes all three submission files. The UI is `python run.py feeder-app` (Streamlit).

**Footprint:** the bundle (`artifacts/feeder24/bundle.joblib`) is 7.6 MB. Training takes about 9 min on 24 cores (7 min of that is tuning the Task C margin). Prediction for 15 windows takes about 17–20 s, and repeated runs give byte-identical output.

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
| B demand | LightGBM, Huber loss (α 0.3), 3 seeds; predicts the residual vs the 7-day hourly profile, weighted L² so the loss is in MW | RMSE **0.287 MW**, R² 0.970 | 0.297 | 7-day profile: 0.716 |
| A trip risk | LightGBM (7 leaves, lr 0.02, 800 trees), 3 seeds; uses out-of-fold B forecasts as features | AUC **0.774**, F1 0.291 | 0.771 / 0.295 | feeder×block rate: AUC 0.736 |
| C shedding | MILP per station-day (below) | mean cost **175** per station-day | — | shed nothing: 919 |

- **Cut-off:** `trip_flag = trip_prob ≥ 0.14`. It maximises a smoothed F1 curve on out-of-fold predictions and was fixed before any test score. Probabilities are calibrated: mean prediction 0.052 against a 0.053 positive rate.
- **Tried and dropped:** `feeder_id` as a feature (no gain, and risky when feeders are rearranged), trip-cause and duration features, extra weather and analog-day features, and blends with logistic regression or ExtraTrees (all within noise).

## Shedding plan (Task C)
For each station-day, a MILP is solved with scipy/HiGHS. It has:
- shed binaries, with critical feeders never shed;
- the exact pick-up term `1 + 0.12·min(k,3)` on the first hour back;
- the >2 h-run and >6 h/day penalties as exact linear slacks;
- an "accept overload" binary that makes the model always feasible and forbids pointless shedding in that hour.

The search stops on a node limit (300 at prediction, 30 during tuning), not a wall-clock limit, so results don't change from machine to machine. At 300 nodes the median optimality gap on the test station-days is about 0.1%. A greedy plan serves as a fallback, and the cheaper of the two is kept.

**Safety margin:** demand is planned at forecast × **1.04** plus a per-hour station buffer of **0.5 × σ(station, hour)**. Here σ is the spread of the station's summed out-of-fold forecast error in May–Oct, smoothed over 3 hours. Summing per station before taking σ keeps errors that hit every feeder at once (a day hotter than forecast). The two numbers were chosen together by grid search on 450 backtest cases: 30 days from Jun–Oct, 5 stations, and 3 supply draws each. Every plan was replayed with the official rules against *real* demand. On those same cases the buffer costs 175 per station-day, against 182 for a flat 4% margin. Supply for the backtest is synthetic: hourly supply/demand ratios taken from the test inputs, with no labels used. The F1 cut-off chosen on Jul–Oct rows alone (0.145) matched the global one, so the global 0.14 is kept.
