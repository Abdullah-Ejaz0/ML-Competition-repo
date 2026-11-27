# Model matrix (13/13 passed) — 2026-11-27 23:28

| family | model | mode | status | sec | metric | note |
|---|---|---|---|---|---|---|
| unsupervised | kmeans | cluster | ✅ | 2.7 | k=4 silhouette=0.547 noise=0 assigned=[3, 2, 1, 3, 2] |  |
| unsupervised | hdbscan | cluster | ✅ | 0.2 | k=12 silhouette=0.556 noise=30 assigned=[8, 7, 5, 11, 1] |  |
| unsupervised | isoforest/lof/robust_z | anomaly | ✅ | 0.3 | best=lof ROC-AUC=1.000 PR-AUC=1.000 flagged=30 |  |
| multilabel | tfidf | train | ✅ | 3.4 | micro_f1=1.000 pred=['politics', 'sports'] |  |
| multilabel | embed | train | ✅ | 24.3 | micro_f1=1.000 pred=['politics', 'sports'] |  |
| multilabel | distilbert | fine-tune | ✅ | 8.6 | micro_f1=1.000 pred=['health', 'tech'] |  |
| segmentation | segformer_b0 | train | ✅ | 44.6 | mIoU=0.924 dice=0.960 frac={'background': 94.34, 'circle': 2.58, 'square': 3.08} |  |
| forecasting | lightgbm+baselines | backtest | ✅ | 4.7 | best=lightgbm MAE lgb=4.15 snaive=10.84 naive=16.38 MASE=0.444 |  |
| recommender | popularity/item_knn/svd | rank | ✅ | 0.2 | best=item_knn ndcg@10=0.380 vs pop=0.059 recs=['i41', 'i35', 'i29', 'i27', 'i37'] |  |
| recommender | biased MF | rating | ✅ | 0.2 | RMSE MF=1.194 vs bias baseline=1.286 |  |
| ner | distilbert_cased | fine-tune | ✅ | 13.2 | entity_f1=1.000 pred=[('PER', 'Sara Khan'), ('ORG', 'Engro'), ('LOC', 'Quetta')] |  |
| rag | bge_small + distilbert_squad | index+extractive eval | ✅ | 31.2 | hit@3=1.00 EM=1.00 F1=1.00 |  |
| rag | qwen_0.5b | generate+summarize | ✅ | 17.5 | answer='The warranty does not cover water damage.' | summary='The refund policy allows for a full refund within 30 days after purcha' |  |