# FEEDER-24: next-day load, trip risk and shedding plan

Technoverse 5.0 · Machine Learning. Lahore Distribution Company (LDC) runs 40 feeders on 5 grid stations. For the next day, this tool:
- **Task B:** forecasts each feeder's demand, hour by hour.
- **Task A:** estimates which feeders are likely to trip, per 6-hour block.
- **Task C:** plans which feeders to switch off, and when, so each station stays within its available power.

Problem statement: `machine-learning.pdf`. Method, validation and results: [MODEL_CARD.md](MODEL_CARD.md).

## Run it
```powershell
python run.py train                                        # trains everything (about 9 min, 24 cores)
python run.py predict --test_dir data/test --output outputs  # writes submission_a/b/c.csv (about 20 s)
python run.py app                                          # control-room app on http://localhost:8503
python -m pytest tests -q                                  # tests (replay rules, planner, end-to-end predict)
```
- `predict` and the app work on any folder laid out like `data/test`. They load the trained models from `artifacts/feeder24/bundle.joblib` and never retrain.
- The same commands are available as `python -m feeder24 train|predict`.

## Layout
| Path | What it is |
|---|---|
| `feeder24/io.py` | Loads train or test folders and cleans them: kW→MW, UTC→PKT, duplicates, frozen meters, spikes, outage and pick-up masking, log parsing |
| `feeder24/features.py` | Features built only from the 7 days before the target day plus the target-day weather (Task B per hour, Task A per block) |
| `feeder24/planner.py` | Exact replay of the shedding rules, the MILP planner (scipy/HiGHS) and a greedy fallback |
| `feeder24/pipeline.py` | Training (month-grouped CV, threshold and margin tuning) and prediction |
| `app/feeder_app.py` | Streamlit UI: forecast vs supply, trip-risk heatmap, shedding plan, downloads |
| `tests/test_feeder24.py` | Tests |
| `artifacts/feeder24/` | Trained bundle, `metrics.json` and the training log (git-ignored, so include it in the code zip) |
| `outputs/` | Submission files |
