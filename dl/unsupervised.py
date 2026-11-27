"""Unsupervised: clustering / segmentation and anomaly / outlier detection on tabular data (mixed types OK).

  python dl/unsupervised.py cluster --csv data/customers.csv --drop customer_id          # k chosen by silhouette
  python dl/unsupervised.py cluster --csv ... --method hdbscan                            # density-based, finds noise
  python dl/unsupervised.py anomaly --csv data/transactions.csv --contamination 0.02 [--label is_fraud]
  python dl/unsupervised.py assign --csv new_rows.csv        # cluster id / anomaly score for new rows

Clustering: preprocessing (impute, scale, one-hot) -> KMeans for k=2..max_k on a sample, k picked by silhouette
(Davies-Bouldin + Calinski-Harabasz reported too); or HDBSCAN / GaussianMixture. Outputs cluster sizes, a profile
of each cluster (feature means / top categories vs overall), and a 2-D PCA map.
Anomaly: IsolationForest, LocalOutlierFactor and robust z-score; if a ground-truth --label exists, ROC-AUC / PR-AUC /
precision@k pick the best detector (label never used for fitting), else IsolationForest.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
ART = Path(__import__("os").environ.get("MVP_ARTIFACTS", ROOT / "artifacts"))  # override for tests
ART.mkdir(exist_ok=True)


def load(a):
    df = pd.read_csv(a.csv)
    label = df.pop(a.label) if getattr(a, "label", None) and a.label in df else None
    df = df.drop(columns=[c for c in (a.drop or []) if c in df])
    return df, label


def preprocessor(df):
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    cat = [c for c in df.columns if c not in num and df[c].nunique() <= 50]
    return ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
                              ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                                    OneHotEncoder(handle_unknown="ignore", sparse_output=False)), cat)]), num, cat


def profile(df, labels, num, cat) -> dict:
    out = {}
    for k in sorted(set(labels)):
        g = df[labels == k]
        p = {"size": int(len(g)), "share_%": round(100 * len(g) / len(df), 1)}
        for c in num[:12]:
            p[f"{c} (mean vs all)"] = f"{g[c].mean():.3g} vs {df[c].mean():.3g}"
        for c in cat[:6]:
            if len(g):
                p[f"{c} top"] = str(g[c].mode().iloc[0]) if g[c].notna().any() else "-"
        out[str(k)] = p
    return out


def plot_2d(X, labels, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    Z = PCA(2, random_state=42).fit_transform(X)
    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=labels, s=8, cmap="tab10", alpha=0.7)
    ax.set_title(title)
    fig.colorbar(sc, ax=ax)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=110)
    plt.close(fig)


def cluster(a):
    from sklearn.cluster import HDBSCAN, KMeans
    from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
    from sklearn.mixture import GaussianMixture
    t0 = time.time()
    df, _ = load(a)
    pre, num, cat = preprocessor(df)
    X = pre.fit_transform(df)
    rng = np.random.default_rng(42)
    samp = rng.choice(len(X), min(len(X), 5000), replace=False)
    scan = {}
    if a.method == "hdbscan":
        model = HDBSCAN(min_cluster_size=max(5, len(X) // 100)).fit(X)
        labels, k = model.labels_, len(set(model.labels_) - {-1})
    else:
        for kk in range(2, a.max_k + 1):
            m = (KMeans(kk, n_init=10, random_state=42) if a.method == "kmeans"
                 else GaussianMixture(kk, random_state=42)).fit(X[samp])
            lab = m.predict(X[samp])
            if len(set(lab)) > 1:
                scan[kk] = {"silhouette": float(silhouette_score(X[samp], lab)),
                            "davies_bouldin": float(davies_bouldin_score(X[samp], lab)),
                            "calinski_harabasz": float(calinski_harabasz_score(X[samp], lab))}
        k = a.k or max(scan, key=lambda kk: scan[kk]["silhouette"])
        model = (KMeans(k, n_init=10, random_state=42) if a.method == "kmeans" else GaussianMixture(k, random_state=42)).fit(X)
        labels = model.predict(X)
    mask = labels != -1
    sil = float(silhouette_score(X[mask][:5000], labels[mask][:5000])) if len(set(labels[mask])) > 1 else float("nan")
    print(f"{a.method}: k={k} silhouette={sil:.3f}" + ("" if not scan else "  | scan: " + ", ".join(
        f"k={kk}:{v['silhouette']:.3f}" for kk, v in scan.items())))
    prof = profile(df, labels, num, cat)
    plot_2d(X[samp], labels[samp], ROOT / "reports" / "figures" / "clusters_pca.png", f"{a.method} clusters (PCA)")
    df.assign(cluster=labels).to_csv(ART / "clusters.csv", index=False)
    assigner = None
    if not hasattr(model, "predict"):  # HDBSCAN: new rows get the label of their nearest clustered neighbours
        from sklearn.neighbors import KNeighborsClassifier
        assigner = KNeighborsClassifier(5).fit(X[mask], labels[mask])
    joblib.dump({"kind": "cluster", "pre": pre, "model": model, "assigner": assigner, "method": a.method},
                ART / "unsupervised.joblib")
    json.dump({"kind": "cluster", "method": a.method, "k": int(k), "silhouette": sil, "k_scan": scan, "profiles": prof,
               "noise_points": int((labels == -1).sum()), "train_minutes": round((time.time() - t0) / 60, 2)},
              open(ART / "unsupervised_metrics.json", "w"), indent=2, default=float)
    for c, p in prof.items():
        print(f"  cluster {c}: {p['size']} rows ({p['share_%']}%)")


def anomaly(a):
    from sklearn.ensemble import IsolationForest
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.neighbors import LocalOutlierFactor
    t0 = time.time()
    df, y = load(a)
    pre, num, cat = preprocessor(df)
    X = pre.fit_transform(df)
    cont = a.contamination
    dets = {"isolation_forest": IsolationForest(n_estimators=300, contamination=cont, random_state=42).fit(X),
            "lof": LocalOutlierFactor(n_neighbors=35, contamination=cont, novelty=True).fit(X)}
    scores = {n: -d.score_samples(X) for n, d in dets.items()}  # higher = more anomalous
    scores["robust_z"] = np.abs((X - np.median(X, 0)) / (np.percentile(X, 75, 0) - np.percentile(X, 25, 0) + 1e-9)).max(1)
    board = {}
    if y is not None:
        yb = (pd.Series(y).astype(str).str.lower().isin(["1", "true", "yes", "fraud", "anomaly"])).astype(int).to_numpy()
        n_top = max(1, int(yb.sum()))
        for n, s in scores.items():
            board[n] = {"roc_auc": float(roc_auc_score(yb, s)), "pr_auc": float(average_precision_score(yb, s)),
                        "precision@n_anomalies": float(yb[np.argsort(-s)[:n_top]].mean())}
            print(f"  {n:<17} ROC-AUC={board[n]['roc_auc']:.4f} PR-AUC={board[n]['pr_auc']:.4f} "
                  f"P@{n_top}={board[n]['precision@n_anomalies']:.4f}")
        best = max(board, key=lambda n: board[n]["pr_auc"])
    else:
        best = "isolation_forest"
    if best == "robust_z":
        best = "isolation_forest"  # robust_z is a reference score, not a saved model
    s = scores[best]
    thr = float(np.quantile(s, 1 - cont))
    flags = (s >= thr).astype(int)
    plot_2d(X[:5000], flags[:5000], ROOT / "reports" / "figures" / "anomalies_pca.png", f"{best}: flagged anomalies")
    df.assign(anomaly_score=s, is_anomaly=flags).sort_values("anomaly_score", ascending=False).to_csv(ART / "anomalies.csv", index=False)
    joblib.dump({"kind": "anomaly", "pre": pre, "model": dets[best], "method": best, "threshold": thr}, ART / "unsupervised.joblib")
    json.dump({"kind": "anomaly", "method": best, "contamination": cont, "threshold": thr, "n_flagged": int(flags.sum()),
               "eval_with_labels": board, "train_minutes": round((time.time() - t0) / 60, 2)},
              open(ART / "unsupervised_metrics.json", "w"), indent=2)
    print(f"SELECTED {best}: flagged {int(flags.sum())}/{len(df)} rows -> artifacts/anomalies.csv")


class UnsupervisedPredictor:
    def __init__(self):
        if not (ART / "unsupervised.joblib").exists():
            raise FileNotFoundError("No unsupervised model. Run: python dl/unsupervised.py cluster|anomaly ...")
        self.b = joblib.load(ART / "unsupervised.joblib")

    def assign(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self.b["pre"].transform(df)
        out = df.copy()
        if self.b["kind"] == "cluster":
            m = self.b["model"]
            out["cluster"] = m.predict(X) if hasattr(m, "predict") else self.b["assigner"].predict(X)
        else:
            s = -self.b["model"].score_samples(X)
            out["anomaly_score"], out["is_anomaly"] = s, (s >= self.b["threshold"]).astype(int)
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cluster", "anomaly", "assign"])
    ap.add_argument("--csv")
    ap.add_argument("--drop", nargs="*", default=None, help="ID / leakage columns to ignore")
    ap.add_argument("--label", default=None, help="anomaly: ground-truth column used ONLY for evaluation")
    ap.add_argument("--method", default="kmeans", choices=["kmeans", "gmm", "hdbscan"])
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--max_k", type=int, default=10)
    ap.add_argument("--contamination", type=float, default=0.02)
    a = ap.parse_args()
    if a.cmd == "cluster":
        cluster(a)
    elif a.cmd == "anomaly":
        anomaly(a)
    else:
        print(UnsupervisedPredictor().assign(pd.read_csv(a.csv)).head(20).to_string())
