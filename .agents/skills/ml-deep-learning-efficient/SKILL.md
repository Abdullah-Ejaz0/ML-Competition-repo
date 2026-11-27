---
name: ml-deep-learning-efficient
description: >-
  Select, train, and export efficient deep learning models for Computer Vision,
  NLP, or Audio problems using Colab/Kaggle GPUs and ONNX CPU inference,
  satisfying the rubric requirements for efficient architecture design.
---

# Efficient Deep Learning Workflow (Vision / NLP / Audio)

Addresses the rubric items *Efficient architecture design* and *Avoid unnecessarily large models without performance gain*.

## Hardware rule
Run `python run.py doctor`. With a GPU (e.g. the RTX 5060 8 GB dev laptop) fine-tune ViT/ConvNeXt/DeBERTa locally. On a CPU-only
laptop use the embed modes and small models, and fine-tune on Colab/Kaggle (`notebooks/vision_colab_starter.ipynb`,
`notebooks/nlp_colab_starter.ipynb`, `notebooks/colab.ipynb`). Put exported artifacts in `artifacts/`.

## Scripts in this repo (all auto-use the GPU; `list` prints each menu; full table in `docs/MODEL_GUIDE.md`)
- Images: `python dl/image_classifier.py embed --arch dinov2_small` (frozen features + LogReg tuned by CV, start here), then
  `train --arch convnext_nano|efficientnet_b0|vit_small|deit_small|swin_tiny|convnext_tiny|...` (any timm name). Training is
  two-phase (head, then full network at a lower LR), AdamW + one-cycle, label smoothing, class weights, AMP, early stopping on
  val macro-F1. `export-onnx` gives `artifacts/model.onnx` for the web MVP.
- Detection / segmentation / pose: `python dl/object_detection.py train --data data.yaml --model yolo11n|yolo11s|yolo11m|rtdetr_l|yolo11s_seg`
  reports mAP50 and mAP50-95.
- Text: `python dl/text_classifier.py tfidf` (floor), `embed --encoder minilm|bge_small|e5_small (multilingual/Urdu)`,
  `finetune --model deberta_v3_small|deberta_v3_base|roberta_base|modernbert_base|xlm_roberta_base` (classification or `--task regression`).
- Audio: `python dl/audio_classifier.py features` (MFCC stats), `embed --encoder ast|hubert|wav2vec2|whisper_tiny`.
- UI for all of them: `python run.py dlapp`. Tests: `$env:RUN_DL_TESTS=1; python -m pytest tests/test_dl.py -q`.

## Architecture selection matrix (efficiency first)
| Domain | Baseline (fast floor) | Efficient backbone | Avoid unless proven better |
|---|---|---|---|
| Vision | colour/HOG stats + LightGBM | mobilenet_v3 (~2.5–5.5M), efficientnet_b0 (5.3M), convnext_tiny (28M) | ViT-L, ResNet-152 |
| NLP | TF-IDF (word+char) + LogReg (built into the main pipeline via `data.text_columns`) | MiniLM-L6 (22M), DistilBERT (66M), DeBERTa-v3-small (44M) | RoBERTa-L, 7B LLMs |
| Audio | MFCC / mel stats + LightGBM | mel-spectrogram + efficientnet_b0 / mobilenet | Wav2Vec2-L |
| Tabular | Ridge / LogReg | LightGBM / CatBoost / XGBoost | TabNet / transformers |

## Mandatory practices
1. Always compare against the fast classical baseline, so that the DL choice is justified.
2. Use a pretrained backbone with freeze/warm-up or differential LR, AdamW, cosine/one-cycle schedule, dropout, AMP on GPU, and early stopping.
3. Fill in an efficiency table for every DL run: params (M), artifact size (MB), val metric, train-val gap, CPU latency (ms/sample).
   `artifacts/image_metrics.json` and `vision_metadata.json` already store params and size.
4. Export the winner to ONNX (opset 17) for CPU inference under 50 ms in the live demo.
