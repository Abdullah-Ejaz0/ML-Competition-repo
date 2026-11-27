---
name: ml-problem-router
description: >-
  First step when the competition problem statement and data arrive. Identifies the problem type (tabular
  classification/regression, image, detection, segmentation, text, multi-label, NER, forecasting, recommendation,
  document Q&A/RAG, clustering, anomaly detection, audio) and gives the exact repo commands to get a working MVP fast.
---

# Problem router: statement → script → first 3 commands

1. Read the problem statement and inspect `data/` (file types, columns, a few rows). Decide the type from the table.
2. Run the "baseline" command FIRST so a working model exists within ~30 min, then the "strong" one if time allows.
3. Every script has a time budget, saves to `artifacts/`, and has a UI mode: `python run.py dlapp` (or `run.py app/web` for tabular).

| Signal in the data / statement | Type | Baseline (fast) | Strong | UI |
|---|---|---|---|---|
| CSV, one target column, categories/yes-no | tabular classification | `python run.py fast` | `python run.py train` | `run.py app` / `web` |
| CSV, numeric target (price, amount) | tabular regression | `python run.py fast` | `python run.py train` (+ `log_target`) | `run.py app` / `web` |
| folders of images per class / CSV of filenames + label | image classification | `dl/image_classifier.py embed --arch dinov2_small` | `train --arch efficientnetv2_s` or `convnext_tiny` | dlapp → Image |
| images + bounding boxes (YOLO/COCO) | object detection | `dl/object_detection.py train --model yolo11n` | `yolo11s` / `rtdetr_l` | dlapp → Object detection |
| images + per-pixel masks | semantic segmentation | `dl/segmentation.py train --model segformer_b0` | `segformer_b2` | dlapp → Segmentation |
| images + polygon/instance masks | instance segmentation | `dl/object_detection.py train --model yolo11n_seg` | `yolo11s_seg` | dlapp → Object detection |
| text + one label | text classification | `dl/text_classifier.py tfidf` | `embed` → `finetune --model deberta_v3_small` | dlapp → Text |
| text + several labels / tags per row | multi-label | `dl/multilabel.py train --model tfidf` | `--model embed` / `finetune` | dlapp → Multi-label |
| tokens with tags / "extract names, places, skills" | NER | `dl/ner.py train --model distilbert_cased` | `deberta_v3_small` / `xlm_roberta_base` | dlapp → Entities |
| dates + values, "predict next N days/weeks" | forecasting | `dl/forecasting.py train --horizon N` | add `--exog`, `--id` for many series | dlapp → Forecast |
| user, item (, rating) interactions | recommendation | `dl/recommender.py train` | `--task rating` if ratings matter | dlapp → Recommender |
| documents/PDFs + questions, "chatbot over docs" | RAG / QA | `dl/rag_qa.py index` + `ask --mode extractive` | `--mode generate --llm qwen_1.5b` | dlapp → Document Q&A |
| no target, "segment customers / find groups" | clustering | `dl/unsupervised.py cluster` | `--method hdbscan` / `gmm` | dlapp → Clusters |
| rare bad events, few/no labels (fraud, faults) | anomaly detection | `dl/unsupervised.py anomaly` | if labels are plentiful → tabular classification | dlapp → Clusters / anomalies |
| audio clips + label | audio classification | `dl/audio_classifier.py features` | `embed --encoder ast` | dlapp → Audio |
| text in, text out (summaries) | summarisation | `dl/rag_qa.py summarize --file x.txt` | `--llm qwen_1.5b` | dlapp → Document Q&A |

Mixed cases: tabular + one free-text column → tabular pipeline with `data.text_columns`. Time-ordered tabular
classification → tabular pipeline with `split.time_column`. Rows grouped by entity → `split.group_column`.
Details, metrics and justification: `docs/MODEL_GUIDE.md`. Never upgrade packages (see CLAUDE.md).
