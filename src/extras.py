"""Extra building blocks for less common problem types. Copy what you need into
`features.custom_features` or a notebook. Delete what you don't use.

- time series: lag / rolling / calendar features (forecasting as regression)
- recommender-ish / similarity: nearest neighbours lookup
- clustering / segmentation: KMeans with silhouette-based k selection
- anomaly detection: IsolationForest
- feature selection: drop low-importance features via permutation importance
- resampling for heavy imbalance: SMOTE inside an imblearn pipeline
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ------------------------------------------------------------------ time series
def add_lag_features(df: pd.DataFrame, target: str, time_col: str, group_col: str | None = None,
                     lags=(1, 2, 3, 7, 14), windows=(3, 7, 14)) -> pd.DataFrame:
    """Lagged target + rolling stats. Uses shift(1) so no future leakage. Set split.time_column in config."""
    df = df.sort_values([c for c in (group_col, time_col) if c]).copy()
    g = df.groupby(group_col)[target] if group_col else df[target]
    for l in lags:
        df[f"{target}_lag{l}"] = g.shift(l)
    for w in windows:
        s = g.shift(1)
        roll = (s.groupby(df[group_col]) if group_col else s).rolling(w, min_periods=1)
        df[f"{target}_roll_mean{w}"] = roll.mean().reset_index(level=0, drop=True) if group_col else roll.mean()
        df[f"{target}_roll_std{w}"] = roll.std().reset_index(level=0, drop=True) if group_col else roll.std()
    d = pd.to_datetime(df[time_col])
    df["dow"], df["month"], df["is_weekend"] = d.dt.dayofweek, d.dt.month, (d.dt.dayofweek >= 5).astype(int)
    return df


# ------------------------------------------------------------------ clustering / segmentation
def kmeans_auto(X: pd.DataFrame, k_range=range(2, 11), random_state=42):
    """Scale -> KMeans for each k -> pick best silhouette. Returns (model_pipeline, labels, scores)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    Xn = X.select_dtypes("number").fillna(X.median(numeric_only=True))
    scores = {}
    best = None
    for k in k_range:
        p = make_pipeline(StandardScaler(), KMeans(k, n_init=10, random_state=random_state)).fit(Xn)
        lab = p[-1].labels_
        scores[k] = silhouette_score(p[0].transform(Xn), lab, sample_size=min(5000, len(Xn)), random_state=random_state)
        if best is None or scores[k] > scores[best[0]]:
            best = (k, p, lab)
    return best[1], best[2], scores


# ------------------------------------------------------------------ anomaly detection
def isolation_forest(X: pd.DataFrame, contamination="auto", random_state=42):
    from sklearn.ensemble import IsolationForest
    Xn = X.select_dtypes("number").fillna(X.median(numeric_only=True))
    m = IsolationForest(n_estimators=300, contamination=contamination, random_state=random_state).fit(Xn)
    return m, -m.score_samples(Xn)  # higher = more anomalous


# ------------------------------------------------------------------ similarity / recommendation
def nearest_items(X: pd.DataFrame, query_idx: int, k=5, metric="cosine"):
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler
    Xn = StandardScaler().fit_transform(X.select_dtypes("number").fillna(0))
    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(Xn)
    d, i = nn.kneighbors(Xn[query_idx:query_idx + 1])
    return pd.DataFrame({"index": i[0][1:], "distance": d[0][1:]})


# ------------------------------------------------------------------ feature selection
def select_by_permutation(pipe, X, y, scoring, keep_frac=0.8, random_state=42) -> list[str]:
    """Return raw columns whose permutation importance is in the top `keep_frac` (and > 0)."""
    from sklearn.inspection import permutation_importance
    r = permutation_importance(pipe, X, y, scoring=scoring, n_repeats=5, random_state=random_state)
    imp = pd.Series(r.importances_mean, index=X.columns).sort_values(ascending=False)
    imp = imp[imp > 0]
    return imp.index[: max(1, int(len(imp) * keep_frac))].tolist()


# ------------------------------------------------------------------ imbalance
def smote_pipeline(preprocessor, model, random_state=42):
    """Preprocess -> SMOTE (train folds only) -> model. Use instead of class_weight if recall on the
    minority class is what matters. Requires imbalanced-learn."""
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    return ImbPipeline([("pre", preprocessor), ("smote", SMOTE(random_state=random_state)), ("model", model)])
