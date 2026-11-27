"""Metric registry + full evaluation reports."""
from __future__ import annotations

import numpy as np
from sklearn import metrics as M
from sklearn.metrics import get_scorer

# name -> (sklearn scoring string, sign to convert scorer value back to "human" value)
SCORING = {
    "accuracy": ("accuracy", 1), "balanced_accuracy": ("balanced_accuracy", 1),
    "f1": ("f1", 1), "f1_macro": ("f1_macro", 1), "f1_weighted": ("f1_weighted", 1),
    "precision": ("precision", 1), "recall": ("recall", 1),
    "roc_auc": ("roc_auc", 1), "roc_auc_ovr": ("roc_auc_ovr_weighted", 1),
    "log_loss": ("neg_log_loss", -1),
    "rmse": ("neg_root_mean_squared_error", -1), "mse": ("neg_mean_squared_error", -1),
    "mae": ("neg_mean_absolute_error", -1), "r2": ("r2", 1),
}
LOWER_IS_BETTER = {"log_loss", "rmse", "mse", "mae"}


def resolve_metric(metric: str, task: str, n_classes: int) -> str:
    if metric in (None, "auto"):
        metric = "f1_macro" if task == "classification" else "rmse"
    if task == "classification" and n_classes > 2 and metric in ("roc_auc", "f1", "precision", "recall"):
        metric = {"roc_auc": "roc_auc_ovr", "f1": "f1_macro", "precision": "f1_macro", "recall": "f1_macro"}[metric]
    if metric not in SCORING:
        raise ValueError(f"Unknown metric '{metric}'. Options: {list(SCORING)}")
    return metric


def scorer(metric: str):
    """Returns (callable(est, X, y) -> greater-is-better score, sign)."""
    s, sign = SCORING[metric]
    return get_scorer(s), sign


def human(score: float, metric: str) -> float:
    """Convert greater-is-better scorer output back into the metric's natural value."""
    return float(score * SCORING[metric][1])


# ------------------------------------------------------------------ full reports
def classification_report_dict(y_true, y_pred, proba=None, labels=None) -> dict:
    out = {
        "accuracy": M.accuracy_score(y_true, y_pred),
        "balanced_accuracy": M.balanced_accuracy_score(y_true, y_pred),
        "f1_macro": M.f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": M.f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "precision_macro": M.precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": M.recall_score(y_true, y_pred, average="macro", zero_division=0),
        "mcc": M.matthews_corrcoef(y_true, y_pred),
        "cohen_kappa": M.cohen_kappa_score(y_true, y_pred),
    }
    n_classes = len(np.unique(y_true))
    if n_classes == 2:
        out["f1"] = M.f1_score(y_true, y_pred, zero_division=0)
        out["precision"] = M.precision_score(y_true, y_pred, zero_division=0)
        out["recall"] = M.recall_score(y_true, y_pred, zero_division=0)
    if proba is not None:
        try:
            if proba.shape[1] == 2:
                out["roc_auc"] = M.roc_auc_score(y_true, proba[:, 1])
                out["pr_auc"] = M.average_precision_score(y_true, proba[:, 1])
                out["brier"] = M.brier_score_loss(y_true, proba[:, 1])
            else:
                out["roc_auc_ovr"] = M.roc_auc_score(y_true, proba, multi_class="ovr", average="weighted",
                                                     labels=list(range(proba.shape[1])))
            out["log_loss"] = M.log_loss(y_true, proba, labels=list(range(proba.shape[1])))
        except ValueError:
            pass
    out["confusion_matrix"] = M.confusion_matrix(y_true, y_pred).tolist()
    out["per_class"] = M.classification_report(y_true, y_pred, target_names=labels, output_dict=True, zero_division=0)
    return {k: (float(v) if isinstance(v, (np.floating, float, int)) else v) for k, v in out.items()}


def regression_report_dict(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    out = {
        "rmse": M.root_mean_squared_error(y_true, y_pred),
        "mse": M.mean_squared_error(y_true, y_pred),
        "mae": M.mean_absolute_error(y_true, y_pred),
        "r2": M.r2_score(y_true, y_pred),
        "median_ae": M.median_absolute_error(y_true, y_pred),
        "explained_variance": M.explained_variance_score(y_true, y_pred),
    }
    if np.all(y_true != 0):
        out["mape"] = M.mean_absolute_percentage_error(y_true, y_pred)
    if np.all(y_true >= 0) and np.all(y_pred >= 0):
        out["rmsle"] = float(np.sqrt(M.mean_squared_log_error(y_true, y_pred)))
    return {k: float(v) for k, v in out.items()}


def best_threshold(y_true, proba_pos, metric: str = "f1") -> tuple[float, float]:
    """Pick the binary threshold maximising F1 (or chosen metric) on OUT-OF-FOLD predictions."""
    grid = np.linspace(0.05, 0.95, 91)
    fn = {"f1": M.f1_score, "f1_macro": lambda a, b: M.f1_score(a, b, average="macro"),
          "accuracy": M.accuracy_score, "balanced_accuracy": M.balanced_accuracy_score}.get(metric, M.f1_score)
    scores = [fn(y_true, (proba_pos >= t).astype(int)) for t in grid]
    i = int(np.argmax(scores))
    return float(grid[i]), float(scores[i])
