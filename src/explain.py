"""SHAP explanations (global summary + per-row contributions for the app)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .features import feature_names  # noqa: E402


def _split(pipe):
    """Pipeline(features, pre, model) -> (transform fn, model). Unwraps TransformedTargetRegressor."""
    steps = dict(pipe.named_steps)
    model = steps["model"]
    if hasattr(model, "regressor_"):
        model = model.regressor_

    def transform(X):
        Z = steps["pre"].transform(steps["features"].transform(X))
        return Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z)
    return transform, model, feature_names(steps["pre"])


def _is_fast(model) -> bool:
    name = type(model).__name__.lower()
    return any(k in name for k in ("forest", "tree", "boost", "lgbm", "xgb", "catboost", "gradient",
                                   "logistic", "ridge", "linear"))


def _explainer(model, background):
    import shap
    name = type(model).__name__.lower()
    if any(k in name for k in ("forest", "tree", "boost", "lgbm", "xgb", "catboost", "gradient")):
        return shap.TreeExplainer(model)
    if any(k in name for k in ("logistic", "ridge", "linear")):
        return shap.LinearExplainer(model, background)
    f = model.predict_proba if hasattr(model, "predict_proba") else model.predict
    return shap.KernelExplainer(f, shap.kmeans(background, min(10, len(background))) if len(background) > 10 else background)


def _values(explainer, Z):
    """KernelExplainer (SVM / kNN / MLP / ensembles) is O(samples x features) model calls: cap the budget so it
    takes seconds, not an hour."""
    import shap
    if isinstance(explainer, shap.KernelExplainer):
        return explainer.shap_values(Z, nsamples=100, silent=True)
    return explainer.shap_values(Z)


def shap_summary(pipe, X: pd.DataFrame, path, n=500):
    import shap
    if not hasattr(pipe, "named_steps"):  # ensemble -> skip
        return None
    transform, model, names = _split(pipe)
    import logging
    logging.getLogger("shap").setLevel(logging.WARNING)
    _, _model, _ = _split(pipe)
    if not _is_fast(_model):
        n = min(n, 40)  # model-agnostic explainer: small sample keeps it to seconds
    Xs = X.sample(min(n, len(X)), random_state=0)
    Z = transform(Xs)
    sv = _values(_explainer(model, Z), Z)
    if isinstance(sv, list):  # older multiclass API
        sv = np.abs(np.stack(sv)).mean(0)
    elif sv.ndim == 3:
        sv = np.abs(sv).mean(2) if sv.shape[2] > 2 else sv[:, :, 1]
    plt.figure()
    shap.summary_plot(sv, Z, feature_names=names or None, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight", dpi=110)
    plt.close("all")
    return str(path)


def explain_row(pipe, row: pd.DataFrame, background: pd.DataFrame | None = None, class_idx: int | None = None,
                top=12) -> pd.DataFrame:
    """Per-feature contribution for one prediction (used in the Streamlit 'why?' panel)."""
    transform, model, names = _split(pipe)
    Z = transform(row)
    bg = transform(background.sample(min(100, len(background)), random_state=0)) if background is not None else Z
    import logging
    logging.getLogger("shap").setLevel(logging.WARNING)
    sv = _values(_explainer(model, bg), Z)
    if isinstance(sv, list):
        sv = sv[class_idx or 0]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, class_idx if class_idx is not None else (1 if sv.shape[2] == 2 else 0)]
    vals = sv[0]
    names = names or [f"f{i}" for i in range(len(vals))]
    df = pd.DataFrame({"feature": names, "value": Z[0], "contribution": vals})
    return df.reindex(df.contribution.abs().sort_values(ascending=False).index).head(top)
