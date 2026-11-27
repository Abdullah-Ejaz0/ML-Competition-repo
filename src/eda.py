"""Automatic EDA: python run.py eda  -> reports/eda/*.png + reports/eda_summary.md/json.

Gives you the facts you need in the first 15 minutes: shape, dtypes, missingness, target balance,
leakage suspects, correlations, skew, cardinality.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import plots  # noqa: E402
from .config import Cfg, log, save_json  # noqa: E402
from .data import detect_task, load_test, load_train, split_columns  # noqa: E402
from .features import custom_features  # noqa: E402


def leakage_suspects(df: pd.DataFrame, target: str, task: str, num_cols: list) -> list[dict]:
    """Features that predict the target *too* well on their own (|corr|>0.95 or single-feature AUC>0.98)."""
    out = []
    y = df[target]
    if task == "regression":
        for c in num_cols:
            r = df[[c, target]].corr().iloc[0, 1]
            if pd.notna(r) and abs(r) > 0.95:
                out.append({"column": c, "reason": f"|corr| with target = {abs(r):.3f}"})
    else:
        from sklearn.metrics import roc_auc_score
        if y.nunique() == 2:
            yb = (y == y.unique()[0]).astype(int)
            for c in num_cols:
                x = df[c].fillna(df[c].median())
                try:
                    auc = roc_auc_score(yb, x)
                    auc = max(auc, 1 - auc)
                    if auc > 0.98:
                        out.append({"column": c, "reason": f"single-feature AUC = {auc:.3f}"})
                except ValueError:
                    pass
    return out


def adversarial_validation(train: pd.DataFrame, test: pd.DataFrame, exclude: list, rs=42) -> dict:
    """Can a model tell train rows from test rows? AUC~0.5 = same distribution (random KFold OK).
    AUC>0.7 = shift -> look at top features (time? group?) and use Time/GroupKFold or drop them."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score
    cols = [c for c in train.columns if c in test.columns and c not in exclude]
    if not cols:
        return {}
    a = train[cols].sample(min(len(train), 5000), random_state=rs)
    b = test[cols].sample(min(len(test), 5000), random_state=rs)
    X = pd.concat([a, b], ignore_index=True)
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    for c in X.columns:
        X[c] = X[c].fillna(X[c].median()) if pd.api.types.is_numeric_dtype(X[c]) else pd.factorize(X[c].astype(str))[0]
    clf = RandomForestClassifier(n_estimators=100, max_depth=8, n_jobs=-1, random_state=rs)
    auc = float(cross_val_score(clf, X, y, cv=3, scoring="roc_auc").mean())
    clf.fit(X, y)
    top = sorted(zip(cols, clf.feature_importances_.round(4).tolist()), key=lambda t: -t[1])[:8]
    verdict = ("no shift: random (Stratified)KFold is fine" if auc < 0.6 else
               "mild shift: check top features" if auc < 0.7 else
               "SHIFT: consider TimeSeriesSplit / GroupKFold or dropping the top drifting features")
    return {"auc": round(auc, 4), "verdict": verdict, "top_drifting_features": top}


def run_eda(cfg: Cfg) -> dict:
    df = custom_features(load_train(cfg))
    tgt = cfg.data.target
    task = detect_task(df[tgt], cfg.task.type)
    cols = split_columns(df, cfg)
    out_dir = Path(cfg.paths.reports) / "eda"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "rows": len(df), "columns": df.shape[1], "task": task, "target": tgt,
        "n_numeric": len(cols["numeric"]), "n_categorical": len(cols["categorical"]),
        "n_text": len(cols["text"]), "n_date": len(cols["date"]), "auto_dropped": cols["dropped"],
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1e6, 2),
    }
    if task == "classification":
        vc = df[tgt].astype(str).value_counts()
        summary["class_counts"] = vc.to_dict()
        summary["imbalance_ratio"] = round(float(vc.max() / vc.min()), 2)
    else:
        summary["target_stats"] = df[tgt].describe().round(4).to_dict()
        summary["target_skew"] = round(float(df[tgt].skew()), 3)

    miss = df.isna().mean().sort_values(ascending=False)
    summary["missing_pct"] = {k: round(v * 100, 2) for k, v in miss[miss > 0].items()}
    summary["cardinality"] = {c: int(df[c].nunique()) for c in cols["categorical"]}
    summary["skewed_numeric"] = {c: round(float(df[c].skew()), 2) for c in cols["numeric"]
                                 if abs(df[c].skew()) > 2}
    summary["leakage_suspects"] = leakage_suspects(df, tgt, task, cols["numeric"])
    summary["duplicate_feature_rows_conflicting_target"] = int(
        df.drop(columns=[tgt]).duplicated(keep=False).sum() - df.duplicated(keep=False).sum())
    try:
        test = load_test(cfg)
        if test is not None:
            excl = [tgt] + [c for c in (cfg.data.get("id_column"),) if c] + list(cfg.data.get("drop_columns") or [])
            summary["adversarial_validation"] = adversarial_validation(df, custom_features(test), excl)
    except Exception as e:
        log.warning(f"adversarial validation skipped: {e}")
    if task == "regression" or df[tgt].dtype.kind in "iuf":
        corr = df[cols["numeric"] + [tgt]].corr(numeric_only=True)[tgt].drop(tgt, errors="ignore")
        summary["top_target_correlations"] = corr.abs().sort_values(ascending=False).head(15).round(3).to_dict()

    # ---------------- figures
    figs = {"target": plots.target_distribution(df[tgt], task, out_dir / "target.png")}
    if summary["missing_pct"]:
        m = pd.Series(summary["missing_pct"]).head(30)
        fig, ax = plt.subplots(figsize=(7, 0.3 * len(m) + 1))
        ax.barh(m.index[::-1], m.values[::-1], color=plots.C2)
        ax.set(title="Missing values (%)", xlabel="%")
        figs["missing"] = plots._save(fig, out_dir / "missing.png")
    num = cols["numeric"][:24]
    if num:
        n = len(num)
        ncol = 4
        nrow = int(np.ceil(n / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.4 * nrow))
        for a, c in zip(np.ravel(axes), num):
            a.hist(df[c].dropna(), bins=30, color=plots.C1, alpha=0.85)
            a.set_title(c, fontsize=8)
        for a in np.ravel(axes)[n:]:
            a.axis("off")
        figs["numeric_hist"] = plots._save(fig, out_dir / "numeric_hist.png")
    if len(cols["numeric"]) >= 2:
        c = df[cols["numeric"][:30]].corr()
        fig, ax = plt.subplots(figsize=(0.35 * len(c) + 3, 0.35 * len(c) + 2.5))
        im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(c)), c.columns, rotation=90, fontsize=7)
        ax.set_yticks(range(len(c)), c.columns, fontsize=7)
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title("Correlation matrix")
        figs["corr"] = plots._save(fig, out_dir / "correlation.png")
        high = [(a, b, round(float(c.loc[a, b]), 3)) for i, a in enumerate(c.columns) for b in c.columns[i + 1:]
                if abs(c.loc[a, b]) > 0.9]
        summary["highly_correlated_pairs"] = high
    if task == "classification" and num:
        top = num[:8]
        fig, axes = plt.subplots(2, 4, figsize=(13, 5.5))
        for a, c in zip(np.ravel(axes), top):
            groups = [df.loc[df[tgt] == k, c].dropna().values for k in df[tgt].unique()[:10]]
            a.boxplot(groups, tick_labels=[str(k) for k in df[tgt].unique()[:10]], showfliers=False)
            a.set_title(c, fontsize=8)
        for a in np.ravel(axes)[len(top):]:
            a.axis("off")
        figs["feature_by_class"] = plots._save(fig, out_dir / "feature_by_class.png")
    summary["figures"] = figs

    save_json(summary, Path(cfg.paths.reports) / "eda_summary.json")
    _write_md(summary, Path(cfg.paths.reports) / "eda_summary.md", df)
    log.info(f"EDA written to {cfg.paths.reports}/eda_summary.md")
    _print(summary)
    return summary


def _write_md(s: dict, path: Path, df: pd.DataFrame):
    L = ["# EDA summary", "", f"- Rows: **{s['rows']}**, columns: **{s['columns']}**, task: **{s['task']}**",
         f"- Numeric: {s['n_numeric']}, categorical: {s['n_categorical']}, text: {s['n_text']}, date: {s['n_date']}",
         f"- Auto-dropped: {s['auto_dropped'] or 'none'}", ""]
    if "class_counts" in s:
        L += ["## Target balance", "", f"Imbalance ratio: **{s['imbalance_ratio']}x**", "",
              "| class | count |", "|---|---|"] + [f"| {k} | {v} |" for k, v in s["class_counts"].items()] + [""]
    else:
        L += ["## Target", "", f"Skew: {s['target_skew']} (consider `log_target: true` if > 1 and target > 0)", ""]
    if s.get("adversarial_validation"):
        av = s["adversarial_validation"]
        L += ["## Train vs test drift (adversarial validation)", "", f"AUC = **{av['auc']}** -> {av['verdict']}", "",
              "Top drifting features: " + ", ".join(f"`{k}` ({v})" for k, v in av["top_drifting_features"]), ""]
    if s.get("duplicate_feature_rows_conflicting_target"):
        L += [f"- {s['duplicate_feature_rows_conflicting_target']} rows share identical features but differ in target (label noise).", ""]
    if s["leakage_suspects"]:
        L += ["## ⚠ Leakage suspects", ""] + [f"- `{d['column']}`: {d['reason']}" for d in s["leakage_suspects"]] + [""]
    if s["missing_pct"]:
        L += ["## Missing values (%)", ""] + [f"- {k}: {v}" for k, v in list(s["missing_pct"].items())[:30]] + [""]
    if s.get("highly_correlated_pairs"):
        L += ["## Highly correlated pairs (|r|>0.9)", ""] + [f"- {a} ~ {b}: {r}" for a, b, r in s["highly_correlated_pairs"]] + [""]
    if s["skewed_numeric"]:
        L += ["## Skewed numeric features (|skew|>2)", ""] + [f"- {k}: {v}" for k, v in s["skewed_numeric"].items()] + [""]
    L += ["## Head", "", df.head(5).to_markdown(index=False) if _has_tabulate() else df.head(5).to_string(), ""]
    path.write_text("\n".join(L), encoding="utf-8")


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def _print(s):
    print("\n========== EDA ==========")
    for k in ("rows", "columns", "task", "n_numeric", "n_categorical", "n_text", "n_date", "auto_dropped",
              "imbalance_ratio", "target_skew", "leakage_suspects", "adversarial_validation"):
        if k in s:
            print(f"{k:>18}: {s[k]}")
    if s["missing_pct"]:
        print(f"{'missing (top 10)':>18}: {dict(list(s['missing_pct'].items())[:10])}")
    print("=========================\n")
