"""All figures (saved as PNG into reports/figures). Matplotlib only -> works headless."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn import metrics as M  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})
C1, C2 = "#4C5FD5", "#E0703A"


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def leaderboard(df: pd.DataFrame, metric: str, path):
    d = df.sort_values("cv_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(7, 0.4 * len(d) + 1.2))
    ax.barh(d["model"], d["cv_mean"], xerr=d["cv_std"], color=C1, alpha=0.85, label="CV (val)")
    if "train_mean" in d:
        ax.scatter(d["train_mean"], d["model"], color=C2, zorder=3, label="train")
    ax.set_xlabel(metric)
    ax.set_title("Model comparison (cross-validation)")
    ax.legend()
    return _save(fig, path)


def confusion(y_true, y_pred, labels, path, normalize=True):
    cm = M.confusion_matrix(y_true, y_pred, normalize="true" if normalize else None)
    n = len(labels)
    fig, ax = plt.subplots(figsize=(max(4, 0.6 * n + 2), max(3.5, 0.6 * n + 1.5)))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(n), labels, rotation=45, ha="right")
    ax.set_yticks(range(n), labels)
    ax.grid(False)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{cm[i, j]:.2f}" if normalize else int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix (holdout, row-normalised)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    return _save(fig, path)


def roc_pr(y_true, proba, labels, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    if proba.shape[1] == 2:
        fpr, tpr, _ = M.roc_curve(y_true, proba[:, 1])
        axes[0].plot(fpr, tpr, color=C1, label=f"AUC={M.auc(fpr, tpr):.3f}")
        p, r, _ = M.precision_recall_curve(y_true, proba[:, 1])
        axes[1].plot(r, p, color=C1, label=f"AP={M.average_precision_score(y_true, proba[:, 1]):.3f}")
    else:
        for i, lab in enumerate(labels):
            yt = (np.asarray(y_true) == i).astype(int)
            if yt.sum() == 0:
                continue
            fpr, tpr, _ = M.roc_curve(yt, proba[:, i])
            axes[0].plot(fpr, tpr, label=f"{lab} ({M.auc(fpr, tpr):.2f})")
            p, r, _ = M.precision_recall_curve(yt, proba[:, i])
            axes[1].plot(r, p, label=str(lab))
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set(xlabel="FPR", ylabel="TPR", title="ROC curve")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall")
    for a in axes:
        a.legend(fontsize=7)
    return _save(fig, path)


def calibration(y_true, proba, path):
    from sklearn.calibration import calibration_curve
    fig, ax = plt.subplots(figsize=(4.5, 4))
    pt, pp = calibration_curve(y_true, proba[:, 1], n_bins=10, strategy="quantile")
    ax.plot(pp, pt, "o-", color=C1, label="model")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect")
    ax.set(xlabel="Predicted probability", ylabel="Observed frequency", title="Calibration")
    ax.legend()
    return _save(fig, path)


def regression_diag(y_true, y_pred, path):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    res = y_true - y_pred
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].scatter(y_true, y_pred, s=8, alpha=0.5, color=C1)
    lo, hi = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    axes[0].plot([lo, hi], [lo, hi], "k--", lw=0.8)
    axes[0].set(xlabel="Actual", ylabel="Predicted", title=f"Predicted vs actual (R²={M.r2_score(y_true, y_pred):.3f})")
    axes[1].scatter(y_pred, res, s=8, alpha=0.5, color=C1)
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set(xlabel="Predicted", ylabel="Residual", title="Residuals vs predicted")
    axes[2].hist(res, bins=40, color=C1, alpha=0.85)
    axes[2].set(xlabel="Residual", title="Residual distribution")
    return _save(fig, path)


def importance(names, values, path, title="Feature importance", top=25, err=None):
    idx = np.argsort(values)[::-1][:top][::-1]
    fig, ax = plt.subplots(figsize=(7, 0.3 * len(idx) + 1.2))
    ax.barh([names[i] for i in idx], [values[i] for i in idx], xerr=None if err is None else [err[i] for i in idx],
            color=C1, alpha=0.85)
    ax.set_title(title)
    return _save(fig, path)


def learning_curve_plot(sizes, train_scores, val_scores, metric, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    for s, lab, col in ((train_scores, "train", C2), (val_scores, "validation", C1)):
        m, sd = s.mean(1), s.std(1)
        ax.plot(sizes, m, "o-", color=col, label=lab)
        ax.fill_between(sizes, m - sd, m + sd, color=col, alpha=0.15)
    ax.set(xlabel="Training examples", ylabel=metric, title="Learning curve (generalisation check)")
    ax.legend()
    return _save(fig, path)


def optuna_history(trials_df: pd.DataFrame, metric: str, path, title):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    v = trials_df["value"].values
    ax.scatter(range(len(v)), v, s=12, color=C1, alpha=0.6, label="trial")
    ax.plot(range(len(v)), np.maximum.accumulate(np.nan_to_num(v, nan=-np.inf)), color=C2, label="best so far")
    ax.set(xlabel="Trial", ylabel=f"CV score ({metric}, higher=better)", title=title)
    ax.legend()
    return _save(fig, path)


def target_distribution(y, task, path):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    if task == "classification":
        vc = pd.Series(y).astype(str).value_counts()
        ax.bar(vc.index, vc.values, color=C1)
        ax.set_title(f"Class balance (imbalance ratio {vc.max() / max(vc.min(), 1):.1f}x)")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    else:
        ax.hist(pd.Series(y).astype(float), bins=50, color=C1, alpha=0.85)
        ax.set_title(f"Target distribution (skew {pd.Series(y).astype(float).skew():.2f})")
    return _save(fig, path)
