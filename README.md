# FEEDER-24: next-day load, trip risk and shedding plan

Technoverse 5.0 · Machine Learning. Lahore Distribution Company (LDC) runs 40 feeders on 5 grid stations. For the next day, this tool:
- **Task B:** forecasts each feeder's demand, hour by hour.
- **Task A:** estimates which feeders are likely to trip, per 6-hour block.
- **Task C:** plans which feeders to switch off, and when, so each station stays within its available power.

Problem statement: `machine-learning.pdf`. Method, validation and results: [MODEL_CARD.md](MODEL_CARD.md).

## Run it
```powershell
python run.py train                                        # trains everything (about 14 min, 24 cores)
python run.py predict --test_dir data/test --output outputs  # writes submission_a/b/c.csv (about 20 s)
python run.py web                                          # control-room website on http://localhost:8080
python run.py app                                          # simpler Streamlit app on http://localhost:8503
python -m pytest tests -q                                  # tests
```

## Control-room website (`python run.py web` or `launch_web.ps1`)
The website is fully automatic.
- **Watcher:** the server checks `FEEDER_INBOX` (default `data/test`) every 15 s. When files change, or a newer folder laid out like `data/test` appears inside it, the pipeline re-runs by itself: forecast → trip risk → shedding plan → alerts → health checks → reports.
- **Live updates:** open pages update themselves.
- **Offline:** it needs no internet; plotly.js is served from the installed Python package.
- **Responsive:** works on desktop and mobile, light theme by default with a dark toggle.

| Page | What it does |
|---|---|
| Overview | Single-line diagram of the five stations, KPIs, network demand vs supply, trip-risk and demand heatmaps, switch-offs per hour, plan cost |
| Stations | Per-feeder load vs supply, switching grid, headroom, trip risk and the feeder schedule |
| Alerts | Trip risk, supply shortage, station overload, broken switching rules, faulty meters and system problems, raised automatically; acknowledge, resolve or reopen each one |
| What-if | Change supply, demand or fail a feeder; the plan is re-optimised live and compared with today's |
| Assistant | Plain-English questions answered from the live results, including what-if questions; runs offline, no external AI service |
| Reports | Daily PDF and an Excel workbook of every result, written after each run; submission CSVs |
| System health | Model accuracy (training, CV, unseen months), drift (PSI), raw-data problems, prediction sanity, run history |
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
