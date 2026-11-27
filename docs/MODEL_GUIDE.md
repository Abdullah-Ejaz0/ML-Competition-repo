# Model guide: which model for which problem

Rule of thumb for the rubric: **always run the fast baseline first**, then move up a tier only if validation improves
beyond its noise (CV std). Report params, size and latency, and say why the bigger model was worth it.
Run `python run.py doctor` first. It checks the GPU and RAM and suggests model sizes.

## 1. Tabular (CSV): classification and regression
`python run.py fast` then `python run.py train` (everything below is in `config.yaml → models.candidates`)

| Tier | Models | When |
|---|---|---|
| Floor | `dummy` | always (proves the model learns signal) |
| Baseline | `linear` (LogReg / Ridge) | always, interpretable |
| Strong | `lightgbm`, `catboost`, `xgboost`, `hist_gb` | **default winners on tabular data**. CatBoost suits many categoricals |
| Bagging | `random_forest`, `extra_trees` | robust, low tuning |
| Extras | `svm`, `knn` (< 20k rows), `mlp`, `naive_bayes`, `decision_tree` | small data / diversity for the ensemble |
| Ensemble | OOF-weighted blend of tuned models | only kept if it beats single models beyond `selection_tolerance_std` |

Tabular text columns go in `data.text_columns` (TF-IDF). Dates go in `data.date_columns`. Time series: `split.time_column`
plus `templates/timeseries_starter.py` / `src/extras.py::add_lag_features`. Clustering, anomaly detection and similarity: `src/extras.py`.

## 2. Image classification: `dl/image_classifier.py` (`list` shows the menu)
| Tier | Command | Notes |
|---|---|---|
| 1. Frozen features (start here) | `embed --arch dinov2_small` (or `clip_b16`, `dinov2_base`) | minutes, very strong, hard to overfit; LogReg C tuned by CV |
| 2. Fine-tune CNN | `train --arch efficientnet_b0` / `convnext_nano` / `convnext_tiny` / `efficientnetv2_s` | best for small or medium datasets |
| 3. Fine-tune Vision Transformer | `train --arch vit_small` / `deit_small` / `swin_tiny` (`vit_base` with GPU and lots of data) | needs more data or augmentation; IN-21k pretraining helps |
| Tiny / CPU | `mobilenetv3`, `vit_tiny` | live CPU demo |
**Measured on this laptop** (RTX 5060, 10-class real image benchmark, 480 train images, 2+6 epochs, default settings;
val macro-F1 / time):

| Backbone | F1 | time | | Backbone | F1 | time |
|---|---|---|---|---|---|---|
| `embed dinov2_small` | 0.94 | 7 s | | `vit_base` | 0.97 | 37 s |
| `embed clip_b16` | 0.93 | 7 s | | `convnext_tiny` | 0.97 | 29 s |
| `efficientnetv2_s` | **0.99** | 26 s | | `dinov2_base` | 0.96 | 44 s |
| `resnet50` | 0.96 | 20 s | | `clip_b16` | 0.96 | 46 s |
| `efficientnet_b0` | 0.95 | 21 s | | `deit_small` | 0.92 | 20 s |
| `convnext_nano` (default) | 0.95 | 24 s | | `vit_small` | 0.91 | 18 s |
| `mobilenetv3` | 0.90 | 22 s | | `swin_tiny` | 0.89 | 27 s |
| `dinov2_small` | 0.85–0.89 | 22 s | | `vit_tiny` | 0.86 | 12 s |

Suggested order: `embed dinov2_small` (minutes, safe floor), then `train efficientnetv2_s` or `convnext_tiny`. Only try
ViT-B / DINOv2-B / CLIP fine-tuning if there's time and data. Learning rates per family were tuned on this benchmark
(see `backbone_lr_mult` in the script). Any timm model name works for `--arch`. Deploy with `export-onnx`, which plugs into the web MVP and `app/dl_app.py`.

## 3. Object detection / segmentation / pose: `dl/object_detection.py`
| Model | Use |
|---|---|
| `yolo11n` / `yolo11s` / `yolo11m` | detection (default `yolo11s` on GPU, `yolo11n` on CPU) |
| `rtdetr_l` | transformer detector (DETR family), strong on GPU |
| `yolo11n_seg` / `yolo11s_seg` | instance segmentation |
| `yolo11n_pose` | keypoints |
Metrics are mAP50 and mAP50-95 (`val`). The data must be in YOLO format (Roboflow export "YOLO11").

## 4. Text (NLP): `dl/text_classifier.py` (`list` shows the menu). Classification or `--task regression`
| Tier | Command | Notes |
|---|---|---|
| 1. TF-IDF | `tfidf` | word and char n-grams + LogReg / Ridge, seconds; the floor to beat |
| 2. Sentence embeddings | `embed --encoder minilm` / `bge_small` / `mpnet`; **`e5_small` / `e5_base` / `labse` for Urdu, Roman Urdu or mixed languages** | minutes, CPU-friendly |
| 3. Fine-tuned transformer | `finetune --model deberta_v3_small` (best accuracy for its size) / `deberta_v3_base` / `roberta_base` / `modernbert_base` (long texts) / `distilbert` (fast) | GPU; 2–4 epochs, lr 2e-5, early stopping |
| Multilingual fine-tune | `xlm_roberta_base`, `mdeberta_v3_base` | Urdu / multilingual |

## 5. Audio: `dl/audio_classifier.py`
| Tier | Command | Notes |
|---|---|---|
| 1. Hand-crafted | `features` | MFCC / mel / spectral stats + LightGBM |
| 2. Pretrained transformer embeddings | `embed --encoder ast` (sounds / music), `hubert` / `wav2vec2` (speech, emotion), `whisper_tiny` (multilingual speech) | + LogReg tuned by CV |

## 6. Multi-label classification (several labels per row): `dl/multilabel.py`
| Tier | Command | Notes |
|---|---|---|
| 1 | `train --model tfidf` (text) / `--model logreg` (tabular) | one-vs-rest LogReg, C tuned on out-of-fold micro-F1 |
| 2 | `train --model embed --encoder minilm` / `--model lightgbm` | sentence embeddings / gradient boosting |
| 3 | `finetune --hf deberta_v3_small` | transformer with BCE loss (GPU) |
Per-label thresholds are tuned on **out-of-fold** predictions. Metrics: micro/macro/samples F1, Hamming loss, subset accuracy.

## 7. Named-entity recognition (token classification): `dl/ner.py`
`train --conll data.txt --model distilbert_cased` (or `bert_base_cased`, `deberta_v3_small`, `xlm_roberta_base` for Urdu).
CoNLL / JSONL / CSV input, BIO tags (plain tags auto-converted). Metric: **entity-level** precision, recall and F1 (exact span + type).

## 8. Semantic segmentation (class per pixel): `dl/segmentation.py`
`train --data data/seg --model segformer_b0|b1|b2` with images/ + masks/ (pixel = class id; 0/255 masks auto-binarised).
Metrics: mIoU, Dice, pixel accuracy, per-class IoU. For *instance* segmentation use `object_detection.py --model yolo11s_seg`.

## 9. Time-series forecasting: `dl/forecasting.py`
`train --csv sales.csv --date date --target sales --id store --horizon 14 [--exog promo holiday]`
Baselines (naive, seasonal naive, moving average) vs a global LightGBM with strictly causal lag/rolling/calendar features,
forecasting recursively. **Rolling-origin backtest** (never shuffled) picks the winner. Metrics: MAE, RMSE, sMAPE, MASE
(< 1 beats seasonal naive). Writes `artifacts/forecast.csv` for the future horizon.

## 10. Recommendation: `dl/recommender.py`
`train --csv ratings.csv --user user_id --item item_id [--rating r] [--time ts]` compares popularity vs item-kNN
(collaborative filtering) vs SVD on a per-user holdout (last interactions if timestamps exist). Metrics: Precision@K,
Recall@K, NDCG@K, HitRate@K, coverage. `--task rating` gives a bias baseline vs biased matrix factorisation (RMSE).
Cold-start users get the popularity list.

## 11. Document Q&A / RAG / summarisation: `dl/rag_qa.py` (fully local)
`index --docs data/docs` (txt/md/pdf/csv), then `ask --q "..." --mode extractive|generate`, `eval --qa qa.csv`,
`summarize --file x.txt`. Retrieval uses BGE or multilingual E5 embeddings with FAISS plus a keyword boost. Answers come from an extractive QA model
(quotes a span, can say "not found") or Qwen2.5-0.5B/1.5B-Instruct prompted **only** with the retrieved passages, with citations.
Metrics: retrieval hit@k, exact match, token F1.

## 12. Clustering / segmentation and anomaly detection: `dl/unsupervised.py`
`cluster --csv customers.csv --drop id` uses KMeans with k chosen by silhouette (also `--method gmm|hdbscan`). It reports cluster
profiles and a PCA map. `anomaly --csv tx.csv --contamination 0.02 [--label is_fraud]` compares IsolationForest, LOF and
robust z-scores. If labels exist they're used **only** to evaluate (ROC-AUC, PR-AUC, precision@k).

All of these have a UI in `python run.py dlapp` and are verified in `reports/model_matrix*.md`.

## 13. Common judge questions about model choice
- **Why not a bigger model?** Show the tier table: the next size up gained less than CV noise (std) at N× the size and latency.
- **Why a transformer and not TF-IDF/CNN?** Show both scores. The transformer beat the baseline by more than the fold-to-fold std.
- **Why frozen embeddings and not fine-tuning?** Small data: the linear probe has far fewer trainable parameters, generalises better
  (train vs val gap), and trains in minutes. Fine-tuning didn't beat it on validation.
- **Overfitting in DL?** Pretrained weights, augmentation, label smoothing, weight decay, early stopping on validation macro-F1,
  and the train vs val curves in `reports/figures/image_training.png`.
