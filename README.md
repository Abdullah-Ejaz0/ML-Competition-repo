# Technoverse 5.0 — ML Competition Template

An end-to-end ML MVP template: **data → EDA → model comparison → Optuna tuning → evaluation → saved model → Streamlit app + REST API**.
On the day, you change `config.yaml` and `features.custom_features`, then spend the rest of the time on features, the app copy and the pitch.

The template covers each judging criterion:

| Judging criterion | Where it's handled |
|---|---|
| Working end-to-end MVP | `app/streamlit_app.py` (form, batch CSV, performance, explain, EDA tabs) + `api/main.py` |
| Integration of the trained model | One `Predictor` class (`src/inference.py`) shared by the app, API and batch CLI |
| Accuracy / F1 / ROC-AUC, MSE / RMSE / R² | `src/metrics.py`: full holdout report + figures |
| No threshold tuning after seeing test | Threshold (optional) is chosen on **out-of-fold** training predictions, before the holdout is touched |
| Generalisation (no over- or underfitting) | Train vs CV vs holdout comparison, automatic fit diagnosis, learning curve, dummy baseline |
| Appropriate model selection | 8+ model families compared under the same CV. Among models within `selection_tolerance_std` of the best, a single model beats the ensemble, then the smallest train-val gap wins |
| Proper hyperparameter tuning | Optuna TPE (Bayesian), seeded, bounded/log-scaled spaces, median pruning. Objective = CV − `overfit_penalty`·(train−CV gap) |
| Justification | `reports/model_card.md` is generated automatically: why this model, params, leaderboard, checks |
| Efficient architecture / no huge models | Model size (MB) and latency (ms/row) reported. DL uses small backbones (EfficientNet-B0, MiniLM) |
| Fewer submissions / less time | `run.py predict` audits each submission (rows, NaN, ID order, sample_submission format, distribution) and versions it in `submissions/`. It warns if CV didn't improve |
| Usable workflow | One-click demo presets (real holdout rows), risk tier + `recommend_action()`, batch risk triage, prediction history with case status (SQLite) |
| Data understanding | EDA with leakage suspects, **adversarial validation** (train-vs-test drift AUC to pick the CV splitter), label-noise check |

---

## 0. Tonight (setup, about 10 min)

```bash
pip install -r requirements.txt
python run.py demo clf      # also: demo reg, demo text
python run.py all --config configs/demo_clf.yaml
python run.py app --config configs/demo_clf.yaml    # rehearse the demo
python -m pytest tests -q                           # everything green? (~1 min)
```

`python run.py doctor` checks the GPU, RAM and libraries and suggests model sizes. `$env:RUN_DL_TESTS=1; python -m pytest tests -q`
runs every model family once (about 2 min on a GPU), which also **downloads the pretrained weights tonight** (DINOv2, ViT, MiniLM,
DistilBERT, YOLO11) so you don't depend on venue Wi-Fi. Bring a phone hotspot anyway.

## 1. Competition-day timeline (12:00 to 18:00)

| Time | Do |
|---|---|
| 12:00–12:20 | Read the problem. Put data in `data/`. Edit `config.yaml`: paths, `target`, `id_column`, `metric` (use the one the judges named). Fill in `project.problem_statement`. |
| 12:20–12:35 | `python run.py eda`. Read `reports/eda_summary.md`: imbalance, missing values, **leakage suspects**, skew. Add leaky columns to `drop_columns`, and set `date_columns`, `text_columns`, `log_target`. |
| 12:35–13:00 | `python run.py fast` gives a working model. `python run.py app` gives a **working MVP within the first hour** (safety net). Commit. |
| 13:00–15:00 | Feature engineering in `src/features.py::custom_features`. Re-run `python run.py fast` to check CV gains. Only keep features that improve CV. |
| 15:00–16:00 | Full run: `python run.py train` (all models, Optuna, ensemble). Watch the time caps in config. |
| 16:00–17:15 | Polish the app: `FIELD_LABELS`, `CLASS_MESSAGES` and the domain story in `app/streamlit_app.py`. Run `python run.py predict` to create `submission.csv` if needed. |
| 17:15–18:00 | Freeze. Fill in section 9 of the model card. Rehearse a 3-minute demo with `docs/JUDGES.md`. **Don't retrain after 17:30.** |

### Compute plan: every training run has a hard time budget

| Run | Budget (default) | How it's enforced |
|---|---|---|
| `python run.py fast` | **10 min** | 4 models, 3 folds, 10 trials |
| `python run.py train` | **45 min** (`models.time_budget_min`) | Over 20k rows, each model is time-probed first and skipped if too slow. Comparison and tuning use ≤ 50k rows. Tuning shares the leftover time. The ensemble, threshold search, learning curve and SHAP are skipped if they won't fit. **A final model is always saved.** |
| `dl/image_classifier.py embed` | minutes | no training loop (frozen features + CV-tuned LogReg) |
| `dl/image_classifier.py train` | **30 min** (`--time_budget_min`) | stops mid-epoch if needed; best checkpoint kept |
| `dl/text_classifier.py finetune` | **30 min** (`--time_budget_min`) | stops at the budget, evaluates, keeps the best model |
| `dl/object_detection.py train` | **45 min** (`--time_budget_min`) | stops after the epoch that would overrun; `best.pt` kept |

**Latest safe start for the final full training is 16:00.** It ends by 16:45 at most, which leaves more than an hour to polish
the app and rehearse. If a run is cut short, the model card says what was skipped ("Training time" row). Tested: 300k rows
× 13 models with a 4-minute budget finished in 3.2 min, SVM auto-skipped.

## 2. Commands

```bash
python run.py eda                      # EDA report + figures
python run.py fast                     # 4 models, 10 trials, 3 folds (~1–3 min)
python run.py train                    # full pipeline
python run.py all                      # eda + train
python run.py predict --input data/test.csv --output submission.csv [--proba]
python run.py app                      # Streamlit on :8501
python run.py api                      # FastAPI on :8000/docs
python run.py web                      # SaaS web MVP on :8080 (case queue, alerts, PDF, copilot; /docs)
python run.py dlapp                    # Streamlit for image / detection / text / audio models on :8502
python run.py report                   # rebuild REPORT.md
python run.py doctor                   # hardware + libraries + model-size advice
python run.py reset                    # wipe artifacts/reports/submissions before the real run
python run.py <cmd> --config configs/x.yaml
```

Non-tabular data (full decision table in [docs/MODEL_GUIDE.md](docs/MODEL_GUIDE.md); `list` shows each menu):
```bash
# images: frozen foundation features first, then fine-tune a CNN or a Vision Transformer
python dl/image_classifier.py embed --data data/images --arch dinov2_small          # or clip_b16 / dinov2_base
python dl/image_classifier.py train --data data/images --arch convnext_nano         # or vit_small / swin_tiny / deit_small / efficientnet_b0 / any timm name
python dl/image_classifier.py export-onnx                                           # -> web MVP / dl app
# object detection / segmentation / pose (YOLO11, RT-DETR)
python dl/object_detection.py train --data data/det/data.yaml --model yolo11s --epochs 50
# text: TF-IDF -> sentence embeddings -> transformer fine-tune (classification or --task regression)
python dl/text_classifier.py tfidf    --csv data/train.csv --text review --label sentiment
python dl/text_classifier.py embed    --csv data/train.csv --text review --label sentiment --encoder e5_small   # multilingual / Urdu
python dl/text_classifier.py finetune --csv data/train.csv --text review --label sentiment --model deberta_v3_small
# audio: MFCC stats -> pretrained audio transformer embeddings (AST / HuBERT / wav2vec2 / Whisper)
python dl/audio_classifier.py features --data data/audio
python dl/audio_classifier.py embed --data data/audio --encoder ast
python run.py dlapp                                                                 # one UI for all of the above
```
Short free-text columns inside a tabular dataset can go in `data.text_columns` instead (TF-IDF in the main pipeline).

## 3. Layout

```
config.yaml                 <- edit this first
run.py                      <- single CLI
src/
  config.py                 config loader, logging, seeding
  data.py                   loading (csv/xlsx/parquet/json), task detection, column typing, holdout/CV splits
  features.py               preprocessing ColumnTransformer + custom_features()  <- edit
  models.py                 model zoo + Optuna search spaces (add or remove models here)
  metrics.py                metric registry, holdout reports, OOF threshold
  train.py                  orchestration (baseline -> tune -> ensemble -> select -> evaluate -> save)
  eda.py                    automatic EDA + leakage detection
  explain.py                SHAP global + per-row
  plots.py                  every figure
  report.py                 model card generator
  inference.py              Predictor used by app, API and CLI
  predict.py                batch predictions / submission.csv
  extras.py                 time-series lags, clustering, anomaly detection, SMOTE, feature selection
app/streamlit_app.py        tabular MVP UI
app/dl_app.py               image/text MVP UI
api/main.py                 REST API
dl/image_classifier.py      CNN / ViT / Swin / DeiT / ConvNeXt / DINOv2 / CLIP (timm): embed, fine-tune, ONNX export
dl/object_detection.py      YOLO11 n/s/m, RT-DETR, segmentation, pose (Ultralytics)
dl/text_classifier.py       TF-IDF, sentence embeddings (MiniLM, BGE, E5 multilingual), fine-tune (DeBERTa-v3, RoBERTa, ModernBERT, XLM-R)
dl/audio_classifier.py      MFCC/mel stats + LightGBM, AST / HuBERT / wav2vec2 / Whisper embeddings
dl/segmentation.py          semantic segmentation (SegFormer b0/b1/b2): mIoU, Dice
dl/multilabel.py            multi-label (TF-IDF / embeddings / LightGBM / transformer), OOF per-label thresholds
dl/ner.py                   named-entity recognition (BERT / DeBERTa / XLM-R), entity-level F1
dl/forecasting.py           multi-series forecasting: LightGBM vs naive baselines, rolling-origin backtest
dl/recommender.py           popularity / item-kNN / SVD (top-K) and biased matrix factorisation (ratings)
dl/rag_qa.py                local document Q&A (FAISS + extractive QA or Qwen LLM) and summarisation
dl/unsupervised.py          clustering (KMeans / GMM / HDBSCAN) and anomaly detection (IsolationForest / LOF)
app/dl_app.py               Streamlit UI for every DL model type (python run.py dlapp)
mvp_web/ + kits/            SaaS web MVP (python run.py web): case queue, alerts, PDF reports, copilot, login, ONNX vision
notebooks/                  colab.ipynb (whole repo on Colab), vision/nlp Colab starters
templates/timeseries_starter.py  causal lag/rolling features + TimeSeriesSplit
docs/MODEL_GUIDE.md         which model for which problem, and how to justify it
notebooks/colab.ipynb       run everything on Colab/Kaggle GPU
scripts/make_demo_data.py   rehearsal datasets
docs/JUDGES.md              talking points + likely judge questions
src/history.py              SQLite prediction log (app History tab)
tests/                      smoke tests (3 demo tasks, end-to-end + API) + headless Streamlit test
CLAUDE.md, .claude/commands  Claude Code context + /eda /train /mvp /audit-sub /pitch
```

## 4. Safety nets (so removing or switching models never bricks the demo)

- **Every model was trained on this laptop:** `python scripts/train_all_models.py`, results in `reports/model_matrix.md`.
- **Config:** any key or section you delete from `config.yaml` falls back to `configs/defaults.yaml`.
- **Removing models:** unknown, deleted or uninstalled models in `models.candidates` are skipped with a warning; an empty
  list gives a clear error. To remove a tabular model, delete it from `candidates`. You don't have to touch the code.
- **Switching models:** retraining overwrites `artifacts/model.joblib`, and the apps reload automatically. The image/text
  scripts remove the other variant only after a *successful* run, so a crash never leaves you without a model.
- **Deleting folders:** Streamlit works without `kits/`. Tests skip `api/`, `mvp_web/` and `dl/` scripts that were removed.
- **Environment:** `requirements-lock.txt` holds the exact working versions (`pip install -r requirements-lock.txt` to roll back).
  Don't upgrade packages on the day.
- `python run.py reset` wipes old artifacts; the apps then show "train a model first" instead of crashing.

## 5. Common config tweaks

- **Big data (>200k rows)**: drop `svm` and `knn`, lower `n_trials`, and lower `cv_folds` to 3. Tuning subsamples automatically.
- **Imbalanced classes**: `class_weight: auto` already applies class weighting above a 3x imbalance ratio. Use `metric: f1_macro` or `roc_auc`. For binary F1, set `threshold.optimize: true` (it uses OOF predictions, so it's allowed).
- **Skewed regression target (prices)**: `log_target: true`.
- **Grouped rows (same patient/user)**: `split.group_column`. **Temporal data**: `split.time_column`. Both prevent leakage.
- **High-cardinality IDs**: auto-dropped if unique per row. Add the rest to `drop_columns`.
- **sample_submission.csv given**: set `data.sample_submission_path`. The output copies its columns and ID order.
- **Pressed for time**: `candidates: [dummy, linear, lightgbm]`, `tune_top_k: 1`.

## 6. Outputs

- `artifacts/model.joblib`: the deployable bundle (pipeline, label encoder, threshold, schema, metadata)
- `artifacts/metrics.json`, `artifacts/runs_log.json`
- `reports/model_card.md`, `reports/leaderboard.csv`, `reports/eda_summary.md`, `reports/figures/*.png`
- `submission.csv`
