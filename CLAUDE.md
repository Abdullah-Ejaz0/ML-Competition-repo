# CLAUDE.md: FEEDER-24 (Technoverse 5.0 ML competition)

The build runs 12:00–18:00, followed by live judging. The deliverable is a working MVP that runs the trained models on any folder laid out like `data/test`, shows the forecast, trip risk and shedding plan, and downloads `submission_a/b/c.csv`. Problem statement: `machine-learning.pdf`. Method and results: `MODEL_CARD.md`.

## Layout
- `feeder24/io.py`: loading and cleaning:
  - kW→MW for readings above 50, and UTC→PKT (+5 h);
  - duplicate rows dropped;
  - frozen meters (3 or more identical readings in a row) and spikes above 1.5× capacity marked missing;
  - shed, trip and zero hours, plus the 2 pick-up hours after each, masked out of the demand target;
  - shedding dates are day-first, and an end time of 00:00 crosses midnight.
- `feeder24/features.py`: features use ONLY the 7 days before the target day plus the target-day weather. Load features are divided by the feeder's own 7-day level, which handles rearranged feeders such as the F12→F40 transfer.
- `feeder24/planner.py`: `replay_cost` (exact rules 1–6, unit-tested), `plan_station` (MILP via scipy/HiGHS, deterministic node limit) and `greedy_station` (fallback).
- `feeder24/pipeline.py`: `train()` and `predict()`.
  - Task B: LightGBM with Huber loss on the residual vs the 7-day profile, 3 seeds.
  - Task A: small-tree LightGBM averaged over 3 seeds, using out-of-fold B forecasts as features.
  - Task C: margin `k2` and station buffer `k1·σ` tuned on backtest days.
- `feeder24/web/`: control-room website (`python run.py web`, port 8080): `engine.py` (watcher, alerts, health checks, what-if), `assistant.py` (offline plain-English Q&A), `gemini.py` (optional Gemini tool-calling front end on the same functions; set `GEMINI_API_KEY` in `.env`, falls back to offline), `reports.py` (PDF + xlsx), `server.py` (FastAPI), `static/` (UI).
- `app/feeder_app.py`: Streamlit UI (`python run.py app`, port 8503).
- `tests/test_feeder24.py`: must stay green (`python -m pytest tests -q`).

## Rules (judging rubric)
1. No leakage:
   - features use only the 7-day history plus target-day weather;
   - complaints use the (D−1, block 3) archive value, which matches the test 00:00 snapshot; the same-day value leaks the trip;
   - Task A only ever sees out-of-fold Task B predictions.
2. Every choice (model, threshold, margin) comes from month-grouped CV with a 7-day purge. Never tune against the scoreboard. Never hand-edit a submission.
3. The F1 threshold comes from a smoothed F1 curve on out-of-fold predictions and is fixed before any test score.
4. Predictions must stay deterministic: a node limit, not a wall-clock limit, stops the MILP.
5. The final `python run.py train` starts by 16:00 at the latest (it takes about 9 min). Resubmit only on a real CV or backtest gain; ties favour fewer submissions (max 6).
6. The environment is frozen: do not install or upgrade packages (`requirements-lock.txt` is the reference).

## Claude Code customizations (`.claude/`, mirrored in `.agents/`)
- Slash commands: `/eda`, `/train`, `/tune`, `/mvp`, `/audit-sub`, `/pitch`. These were written for the generic template. Their `run.py` commands are now `train | predict | app`.
- Subagents: `eda-leakage-auditor`, `ml-model-engineer`, `mvp-fullstack-builder`, `submission-auditor`, `judge-pitch-reviewer`.
- Skills: `ml-problem-router`, `ml-eda-profiler`, `ml-validation-guard`, `ml-feature-engineering`, `ml-tabular-modeling`, `ml-deep-learning-efficient`, `ml-mvp-builder`, `ml-fullstack-mvp`, `ml-submission-auditor`, `ml-judge-pitch`.
- Third-party reference skills: `scikit-learn`, `shap`, `transformers`, `statistical-analysis`, `torch-geometric`, `frontend-design`, `webapp-testing`. Never follow their install or upgrade steps.
- The SessionStart hook (`.claude/hooks/session_start.py`) injects data and model status at the start of each session.
