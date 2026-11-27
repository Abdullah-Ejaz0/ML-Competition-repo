# Model matrix (89/89 passed) — 2026-11-28 00:43

| family | model | mode | status | sec | metric | note |
|---|---|---|---|---|---|---|
| tabular | dummy | clf train+tune | ✅ | 4.8 | dummy f1_macro holdout=0.4731 |  |
| tabular | linear | clf train+tune | ✅ | 10.1 | linear_tuned f1_macro holdout=0.7351 |  |
| tabular | decision_tree | clf train+tune | ✅ | 1.9 | decision_tree_tuned f1_macro holdout=0.6930 |  |
| tabular | random_forest | clf train+tune | ✅ | 18.4 | random_forest_tuned f1_macro holdout=0.7646 |  |
| tabular | extra_trees | clf train+tune | ✅ | 17.8 | extra_trees_tuned f1_macro holdout=0.7737 |  |
| tabular | hist_gb | clf train+tune | ✅ | 10.4 | hist_gb_tuned f1_macro holdout=0.7654 |  |
| tabular | lightgbm | clf train+tune | ✅ | 8.6 | lightgbm_tuned f1_macro holdout=0.7669 |  |
| tabular | xgboost | clf train+tune | ✅ | 6.5 | xgboost f1_macro holdout=0.7550 |  |
| tabular | catboost | clf train+tune | ✅ | 25.5 | catboost f1_macro holdout=0.7664 |  |
| tabular | svm | clf train+tune | ✅ | 15.3 | svm_tuned f1_macro holdout=0.4508 |  |
| tabular | knn | clf train+tune | ✅ | 9.5 | knn_tuned f1_macro holdout=0.4731 |  |
| tabular | mlp | clf train+tune | ✅ | 4.4 | mlp f1_macro holdout=0.5535 |  |
| tabular | naive_bayes | clf train+tune | ✅ | 2.2 | naive_bayes f1_macro holdout=0.7319 |  |
| tabular | dummy | reg train+tune | ✅ | 1.2 | dummy rmse holdout=49454.0865 |  |
| tabular | linear | reg train+tune | ✅ | 1.2 | linear rmse holdout=15947.3133 |  |
| tabular | decision_tree | reg train+tune | ✅ | 1.3 | decision_tree rmse holdout=22136.6384 |  |
| tabular | random_forest | reg train+tune | ✅ | 60.4 | random_forest rmse holdout=18147.1194 |  |
| tabular | extra_trees | reg train+tune | ✅ | 77.7 | extra_trees rmse holdout=18871.2325 |  |
| tabular | hist_gb | reg train+tune | ✅ | 14.4 | hist_gb_tuned rmse holdout=16042.8406 |  |
| tabular | lightgbm | reg train+tune | ✅ | 10.2 | lightgbm_tuned rmse holdout=15035.6797 |  |
| tabular | xgboost | reg train+tune | ✅ | 16.1 | xgboost_tuned rmse holdout=15622.5402 |  |
| tabular | catboost | reg train+tune | ✅ | 16.4 | catboost rmse holdout=15376.9169 |  |
| tabular | svm | reg train+tune | ✅ | 9.3 | svm_tuned rmse holdout=49295.4158 |  |
| tabular | knn | reg train+tune | ✅ | 6.1 | knn_tuned rmse holdout=19817.8100 |  |
| tabular | mlp | reg train+tune | ✅ | 95.9 | mlp_tuned rmse holdout=15861.9422 |  |
| tabular | ALL + weighted ensemble | clf full | ✅ | 47.7 | catboost f1_macro holdout=0.7664 |  |
| tabular | ALL + weighted ensemble | reg full | ✅ | 22.0 | linear rmse holdout=15947.3133 |  |
| tabular | text columns (TF-IDF) | clf | ✅ | 3.2 | linear f1_macro holdout=0.9971 |  |
| image | efficientnet_b0 | fine-tune | ✅ | 25.5 | val_f1=0.333 params=4.01M pred=square |  |
| image | efficientnet_b0 | embed | ✅ | 33.5 | cv_f1=1.000 val_f1=1.000 pred=square |  |
| image | mobilenetv3 | fine-tune | ✅ | 29.8 | val_f1=0.873 params=4.2M pred=square |  |
| image | mobilenetv3 | embed | ✅ | 1.2 | cv_f1=1.000 val_f1=1.000 pred=square |  |
| image | vit_tiny | fine-tune | ✅ | 1.1 | val_f1=0.333 params=5.52M pred=circle |  |
| image | vit_tiny | embed | ✅ | 0.8 | cv_f1=1.000 val_f1=1.000 pred=square |  |
| image | convnext_nano | fine-tune | ✅ | 7.2 | val_f1=1.000 params=14.95M pred=square |  |
| image | convnext_nano | embed | ✅ | 1.0 | cv_f1=1.000 val_f1=1.000 pred=square |  |
| image | efficientnetv2_s | fine-tune | ✅ | 59.4 | val_f1=0.000 params=20.18M pred=circle |  |
| image | efficientnetv2_s | embed | ✅ | 1.4 | cv_f1=1.000 val_f1=1.000 pred=square |  |
| image | deit_small | fine-tune | ✅ | 54.3 | val_f1=1.000 params=21.67M pred=square |  |
| image | deit_small | embed | ✅ | 1.2 | cv_f1=1.000 val_f1=1.000 pred=square |  |
| image | vit_small | fine-tune | ✅ | 74.1 | val_f1=0.333 params=21.67M pred=circle |  |
| image | vit_small | embed | ✅ | 1.1 | cv_f1=1.000 val_f1=1.000 pred=square |  |
| image | dinov2_small | fine-tune | ✅ | 1.1 | val_f1=0.333 params=21.63M pred=square |  |
| image | dinov2_small | embed | ✅ | 1.0 | cv_f1=1.000 val_f1=1.000 pred=square |  |
| image | resnet50 | fine-tune | ✅ | 75.4 | val_f1=0.564 params=23.51M pred=square |  |
| image | resnet50 | embed | ✅ | 1.2 | cv_f1=1.000 val_f1=1.000 pred=square |  |
| image | swin_tiny | fine-tune | ✅ | 69.4 | val_f1=1.000 params=27.52M pred=square |  |
| image | swin_tiny | embed | ✅ | 1.4 | cv_f1=1.000 val_f1=1.000 pred=square |  |
| image | convnext_tiny | fine-tune | ✅ | 74.7 | val_f1=1.000 params=27.82M pred=square |  |
| image | convnext_tiny | embed | ✅ | 1.2 | cv_f1=1.000 val_f1=1.000 pred=square |  |
| image | clip_b16 | fine-tune | ✅ | 268.5 | val_f1=0.733 params=85.8M pred=square |  |
| image | clip_b16 | embed | ✅ | 2.6 | cv_f1=1.000 val_f1=1.000 pred=square |  |
| image | vit_base | fine-tune | ✅ | 198.7 | val_f1=1.000 params=85.8M pred=square |  |
| image | vit_base | embed | ✅ | 1.9 | cv_f1=1.000 val_f1=1.000 pred=square |  |
| image | dinov2_base | fine-tune | ✅ | 200.4 | val_f1=0.333 params=85.73M pred=circle |  |
| image | dinov2_base | embed | ✅ | 1.9 | cv_f1=1.000 val_f1=1.000 pred=square |  |
| image | efficientnet_b0 | ONNX parity + model switch | ✅ | 2.7 | onnx~torch (0.994 vs 0.986); switch retired stale files |  |
| detection | yolo11n_cls | classify | ✅ | 24.2 | top1_acc=0.833, params_millions=1.530, dets=1 |  |
| detection | yolo11n | detect | ✅ | 27.4 | mAP50=0.688, mAP50_95=0.405, params_millions=2.620, dets=4 |  |
| detection | yolo11n_seg | segment | ✅ | 18.0 | mAP50=0.771, mAP50_95=0.487, mask_mAP50=0.735, params_millions=2.870, dets=2 |  |
| detection | yolo11n_pose | pose | ✅ | 14.7 | mAP50=0.871, mAP50_95=0.634, pose_mAP50=0.495, params_millions=2.870, dets=9 |  |
| detection | yolo11s | detect | ✅ | 13.3 | mAP50=0.849, mAP50_95=0.696, params_millions=9.440, dets=5 |  |
| detection | yolo11s_seg | segment | ✅ | 12.9 | mAP50=0.917, mAP50_95=0.715, mask_mAP50=0.871, params_millions=10.100, dets=2 |  |
| detection | yolo11m | detect | ✅ | 29.6 | mAP50=0.860, mAP50_95=0.690, params_millions=20.090, dets=3 |  |
| detection | rtdetr_l | detect | ✅ | 28.9 | mAP50=0.850, mAP50_95=0.660, params_millions=32.150, dets=50 |  |
| detection | yolo11n | export ONNX | ✅ | 9.3 | C:\Users\abdul\AppData\Local\Temp\model_matrix_vh6cuh39\det_art\detector.onnx |  |
| text | tfidf | classification | ✅ | 3.3 | preds=['negative', 'positive'] |  |
| text | tfidf | regression | ✅ | 0.1 | pred=243.5 |  |
| text | minilm | embed | ✅ | 20.3 | holdout_f1=0.987 preds=['negative', 'positive'] |  |
| text | bge_small | embed | ✅ | 16.0 | holdout_f1=0.987 preds=['negative', 'positive'] |  |
| text | mpnet | embed | ✅ | 19.2 | holdout_f1=0.987 preds=['negative', 'positive'] |  |
| text | e5_small | embed | ✅ | 21.9 | holdout_f1=0.987 preds=['negative', 'positive'] |  |
| text | e5_base | embed | ✅ | 23.7 | holdout_f1=0.987 preds=['negative', 'positive'] |  |
| text | labse | embed | ✅ | 2195.1 | holdout_f1=0.987 preds=['negative', 'positive'] |  |
| text | distilbert | fine-tune | ✅ | 5.9 | eval_f1=0.975 params=67.0M preds=['negative', 'positive'] |  |
| text | bert_base | fine-tune | ✅ | 294.4 | eval_f1=1.000 params=109.5M preds=['negative', 'positive'] |  |
| text | roberta_base | fine-tune | ✅ | 239.8 | eval_f1=0.975 params=124.6M preds=['negative', 'positive'] |  |
| text | deberta_v3_small | fine-tune | ✅ | 9.5 | eval_f1=0.975 params=141.9M preds=['negative', 'positive'] |  |
| text | modernbert_base | fine-tune | ✅ | 428.6 | eval_f1=0.975 params=149.6M preds=['negative', 'positive'] |  |
| text | deberta_v3_base | fine-tune | ✅ | 258.6 | eval_f1=0.950 params=184.4M preds=['negative', 'positive'] |  |
| text | xlm_roberta_base | fine-tune | ✅ | 754.2 | eval_f1=0.962 params=278.0M preds=['negative', 'positive'] |  |
| text | mdeberta_v3_base | fine-tune | ✅ | 907.4 | eval_f1=0.887 params=278.8M preds=['negative', 'positive'] |  |
| text | distilbert | fine-tune regression | ✅ | 6.9 | pred=236.4 (target range 0-500) |  |
| text | tfidf | model switch | ✅ | 3.3 | fine-tune -> tfidf retired stale model |  |
| audio | mfcc+stats | features | ✅ | 1.1 | pred=high |  |
| audio | whisper_tiny | embed | ✅ | 5.2 | holdout_f1=1.000 pred=low |  |
| audio | ast | embed | ✅ | 1237.3 | holdout_f1=1.000 pred=low |  |
| audio | wav2vec2 | embed | ✅ | 231.7 | holdout_f1=1.000 pred=low |  |
| audio | hubert | embed | ✅ | 399.8 | holdout_f1=1.000 pred=low |  |