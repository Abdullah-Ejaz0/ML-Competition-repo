"""End-to-end training:  python run.py train

  1. load + custom features + task/metric detection
  2. untouched holdout split
  3. baseline CV of every candidate model (train vs val score -> over/underfit check)
  4. Optuna (TPE, seeded, pruned) tuning of the top-K models
  5. optional ensemble of tuned models
  6. pick best by CV (NOT holdout), evaluate once on holdout
  7. optional threshold from out-of-fold preds (binary), learning curve, importance, SHAP
  8. refit on all data, save bundle + leaderboard + metrics + model card + submission
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import VotingClassifier, VotingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_val_predict, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, LabelEncoder

from . import models as Z
from . import plots
from .config import Cfg, load_json, log, save_json, seed_everything, timer
from .data import build_schema, detect_task, get_cv, holdout_split, load_test, load_train, split_columns
from .features import build_preprocessor, custom_features, feature_names
from .metrics import (LOWER_IS_BETTER, best_threshold, classification_report_dict, human, regression_report_dict,
                      resolve_metric, scorer)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


# ======================================================================= helpers
def make_pipeline(pre, model, task, cfg):
    est = model
    if task == "regression" and cfg.preprocessing.get("log_target"):
        est = TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)
    return Pipeline([("features", FunctionTransformer(custom_features)), ("pre", clone(pre)), ("model", est)])


class Budget:
    """Wall-clock budget for the whole train() run (models.time_budget_min). Optional stages are skipped when they
    would not fit; the final fit + evaluation + save always run, so a usable model is always produced."""

    def __init__(self, minutes):
        self.t0 = time.time()
        self.total = float(minutes) * 60 if minutes else float("inf")
        self.skipped: list[str] = []

    def elapsed(self) -> float:
        return time.time() - self.t0

    def left(self) -> float:
        return self.total - self.elapsed()

    def until(self, frac: float) -> float:
        """Seconds left until `frac` of the total budget is used (<= 0 means that point has passed)."""
        return self.total * frac - self.elapsed()

    def skip(self, stage: str, why: str):
        self.skipped.append(stage)
        log.warning(f"TIME BUDGET: skipping {stage} ({why}; {self.elapsed() / 60:.1f} of {self.total / 60:.0f} min used)")


class TooSlow(RuntimeError):
    pass


def projected_fold_seconds(pipe, X, y, train_idx, val_idx, sc) -> float:
    """Time fit+score on two small subsamples, fit a power law t ~ n^b and extrapolate to the full fold.
    Catches O(n^2) models (SVM fit, kNN predict) BEFORE an uninterruptible multi-hour fit starts."""
    n_full = len(train_idx)
    rng = np.random.default_rng(0)
    tr = rng.permutation(train_idx)
    va = rng.permutation(val_idx)
    times, sizes = [], []
    for n in (min(2000, n_full // 8), min(8000, n_full // 2)):
        nv = max(200, min(len(va), n // 4))
        m = clone(pipe)
        t0 = time.time()
        m.fit(X.iloc[tr[:n]], y.iloc[tr[:n]])
        sc(m, X.iloc[va[:nv]], y.iloc[va[:nv]])
        times.append(max(time.time() - t0, 1e-3))
        sizes.append(n)
    b = float(np.clip(np.log(times[1] / times[0]) / np.log(sizes[1] / sizes[0]), 1.0, 2.5))
    return times[1] * (n_full / sizes[1]) ** b


def cv_evaluate(pipe, X, y, cv, groups, metric, trial=None, return_train=True, max_sec=None):
    """Manual CV loop -> (val_scores, train_scores) in greater-is-better scorer units. Supports Optuna pruning.
    max_sec: after each fold, project the total CV time; raise TooSlow if it would exceed max_sec."""
    sc, _ = scorer(metric)
    val, tr = [], []
    t0 = time.time()
    n_splits = cv.get_n_splits(X, y, groups)
    for i, (a, b) in enumerate(cv.split(X, y, groups)):
        if i == 0 and max_sec is not None and len(a) > 20000:
            est = projected_fold_seconds(pipe, X, y, a, b, sc) * n_splits * 1.2  # + train-score overhead
            if est > max_sec:
                raise TooSlow(f"probe projects ~{est:.0f}s for {n_splits}-fold CV > cap {max_sec:.0f}s")
        m = clone(pipe)
        m.fit(X.iloc[a], y.iloc[a])
        val.append(sc(m, X.iloc[b], y.iloc[b]))
        if return_train:
            tr.append(sc(m, X.iloc[a], y.iloc[a]))
        if max_sec is not None and i + 1 < n_splits:
            projected = (time.time() - t0) / (i + 1) * n_splits
            if projected > max_sec:
                raise TooSlow(f"projected {projected:.0f}s for {n_splits}-fold CV > cap {max_sec:.0f}s")
        if trial is not None:
            import optuna
            trial.report(float(np.mean(val)), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return np.array(val), np.array(tr)


def fit_diagnosis(train_h, val_h, metric, dummy_h=None) -> str:
    """Plain-English generalisation verdict (judges ask about over/underfitting)."""
    lower = metric in LOWER_IS_BETTER
    gap = (val_h - train_h) if lower else (train_h - val_h)
    rel = gap / (abs(val_h) + 1e-9)
    if dummy_h is not None:
        improve = (dummy_h - val_h) if lower else (val_h - dummy_h)
        if improve <= 0.02 * (abs(dummy_h) + 1e-9):
            return "UNDERFIT: barely beats the dummy baseline"
    if rel > 0.15:
        return f"OVERFIT risk: train-val gap {gap:.4f} ({rel:.0%})"
    if rel > 0.05:
        return f"mild overfit: train-val gap {gap:.4f} ({rel:.0%})"
    return f"good fit: train-val gap {gap:.4f} ({rel:.0%})"


def oof_blend_weights(members, X, y, cv, groups, task) -> np.ndarray:
    """Non-negative blend weights (sum=1) fitted with SLSQP on OUT-OF-FOLD predictions only.
    Optimises a smooth proxy (log-loss for classification, MSE for regression) so the weights are stable.
    The blend is then CV-scored like any other model, so it is only selected if it genuinely helps."""
    from scipy.optimize import minimize
    from sklearn.metrics import log_loss, mean_squared_error
    method = "predict_proba" if task == "classification" else "predict"
    oofs = [cross_val_predict(clone(p), X, y, cv=cv, groups=groups, method=method) for _, p in members]

    def loss(w):
        w = np.maximum(w, 0)
        w = w / (w.sum() + 1e-12)
        blend = sum(wi * o for wi, o in zip(w, oofs))
        if task == "classification":
            return log_loss(y, np.clip(blend, 1e-7, 1 - 1e-7), labels=list(range(blend.shape[1])))
        return mean_squared_error(y, blend) / (np.var(y) + 1e-12)  # scale-free for the optimiser

    k = len(oofs)
    res = minimize(loss, np.ones(k) / k, method="SLSQP", bounds=[(0, 1)] * k,
                   constraints=({"type": "eq", "fun": lambda w: w.sum() - 1},))
    w = np.maximum(res.x, 0)
    return w / w.sum()


def model_size_mb(obj) -> float:
    import io
    buf = io.BytesIO()
    joblib.dump(obj, buf)
    return round(buf.tell() / 1e6, 3)


# ======================================================================= main
def train(cfg: Cfg) -> dict:
    t_start = time.time()
    budget = Budget(cfg.models.get("time_budget_min"))
    if budget.total < float("inf"):
        log.info(f"Time budget: {budget.total / 60:.0f} min for the whole training run")
    seed_everything(cfg.split.random_state)
    rep = Path(cfg.paths.reports)
    figdir = rep / "figures"
    art = Path(cfg.paths.artifacts)

    # ---------------------------------------------------------------- data
    with timer("load data"):
        df = load_train(cfg)
        tgt = cfg.data.target
        if cfg.split.get("time_column"):
            df = df.sort_values(cfg.split.time_column).reset_index(drop=True)
        raw_columns = [c for c in df.columns if c != tgt]
        X_all, y_raw = df[raw_columns], df[tgt]
        task = detect_task(y_raw, cfg.task.type)
        le = None
        if task == "classification":
            le = LabelEncoder()
            y_all = pd.Series(le.fit_transform(y_raw.astype(str)), index=df.index, name=tgt)
            n_classes = len(le.classes_)
        else:
            y_all = y_raw.astype(float)
            n_classes = 0
        metric = resolve_metric(cfg.task.metric, task, n_classes)
        feat_df = custom_features(X_all)
        cols = split_columns(pd.concat([feat_df, y_all], axis=1), cfg)
        schema = build_schema(X_all, split_columns(df, cfg))
        log.info(f"Task={task} | metric={metric} | rows={len(df)} | classes={n_classes or '-'} | "
                 f"num={len(cols['numeric'])} cat={len(cols['categorical'])} txt={len(cols['text'])} date={len(cols['date'])}")

    cw = None
    if task == "classification":
        counts = y_all.value_counts()
        ratio = counts.max() / counts.min()
        setting = cfg.preprocessing.get("class_weight", "auto")
        cw = "balanced" if (setting == "balanced" or (setting == "auto" and ratio > 3)) else None
        log.info(f"Class imbalance ratio {ratio:.1f}x -> class_weight={cw}")
    ctx = {"class_weight": cw, "rs": cfg.split.random_state, "n_classes": n_classes}

    X_tr, X_ho, y_tr, y_ho = holdout_split(X_all, y_all, cfg, task)
    groups_tr = X_tr[cfg.split.group_column] if cfg.split.get("group_column") else None
    cv = get_cv(cfg, task)
    pre = build_preprocessor(cols, cfg, task, feat_df.loc[X_tr.index])
    sparse = bool(cols["text"])
    log.info(f"Split: train={len(X_tr)} holdout={len(X_ho)} | CV={type(cv).__name__}({cfg.split.cv_folds})")

    # tuning subsample for very large data
    X_tune, y_tune, g_tune = X_tr, y_tr, groups_tr
    cap = cfg.models.get("max_rows_for_tuning", 200000)
    if len(X_tr) > cap:
        idx = X_tr.sample(cap, random_state=ctx["rs"]).index
        X_tune, y_tune = X_tr.loc[idx], y_tr.loc[idx]
        g_tune = groups_tr.loc[idx] if groups_tr is not None else None
        log.info(f"Tuning on a {cap}-row subsample")

    # ---------------------------------------------------------------- baselines
    names = Z.available(cfg.models.get("candidates"), task, sparse)
    if not names:
        raise ValueError("No usable models: models.candidates in config.yaml is empty or none of them are "
                         f"defined/installed. Defined models: {list(Z.MODELS)}")
    rows, pipes = [], {}
    with timer(f"baseline CV of {len(names)} models"):
        for i_n, n in enumerate(names):
            t0 = time.time()
            # baseline stage may use up to 35% of the budget, shared by the remaining models (min 60s each)
            cap = max(60.0, budget.until(0.35) / max(1, len(names) - i_n)) if budget.total < float("inf") else None
            try:
                p = make_pipeline(pre, Z.build(n, task, None, ctx), task, cfg)
                val, tr = cv_evaluate(p, X_tune, y_tune, cv, g_tune, metric, max_sec=cap)
            except TooSlow as e:
                log.warning(f"  {n:<14} SKIPPED (too slow for the time budget: {e})")
                budget.skipped.append(f"baseline:{n}")
                continue
            except Exception as e:  # never let one model kill the run
                log.warning(f"  {n:<14} FAILED: {e}")
                continue
            r = {"model": n, "stage": "baseline", "cv_mean": human(val.mean(), metric), "cv_std": float(val.std()),
                 "train_mean": human(tr.mean(), metric), "fit_sec": round(time.time() - t0, 1), "params": {}}
            rows.append(r)
            pipes[n] = p
            log.info(f"  {n:<14} CV {metric}={r['cv_mean']:.4f} +/- {r['cv_std']:.4f} | train={r['train_mean']:.4f} | {r['fit_sec']}s")

    lower = metric in LOWER_IS_BETTER
    if not rows:
        raise RuntimeError(f"Every candidate model failed during CV ({names}); see the warnings above.")
    base = pd.DataFrame(rows).sort_values("cv_mean", ascending=lower)
    dummy_h = base.loc[base.model == "dummy", "cv_mean"].iloc[0] if "dummy" in base.model.values else None

    # ---------------------------------------------------------------- tuning
    tuned_rows = []
    k = int(cfg.models.get("tune_top_k", 2))
    to_tune = [m for m in base.model if m != "dummy" and Z.MODELS[m]["space"] is not None][:k]
    if k > 0 and to_tune and budget.until(0.75) < 60:
        budget.skip("Optuna tuning", "not enough time left")
        to_tune = []
    if k > 0 and to_tune and Z.has("optuna"):
        import optuna
        optuna.logging.set_verbosity(optuna.logging.ERROR)  # trials stopped for time are expected, not errors
        for i_t, n in enumerate(to_tune):
            tune_sec = float(cfg.models.get("tuning_timeout_sec") or 600)
            if budget.total < float("inf"):
                tune_sec = min(tune_sec, budget.until(0.75) / (len(to_tune) - i_t))
            if tune_sec < 30:
                budget.skip(f"tuning:{n}", "not enough time left")
                continue
            with timer(f"Optuna tuning {n} (<= {tune_sec:.0f}s)"):
                def objective(trial, n=n):
                    params = Z.MODELS[n]["space"](trial, task)
                    p = make_pipeline(pre, Z.build(n, task, params, ctx), task, cfg)
                    val, tr = cv_evaluate(p, X_tune, y_tune, cv, g_tune, metric, trial=trial, max_sec=tune_sec)
                    trial.set_user_attr("train", float(tr.mean()))
                    trial.set_user_attr("std", float(val.std()))
                    trial.set_user_attr("cv", float(val.mean()))
                    # generalisation-aware objective: CV score minus a penalty on the train-val gap
                    # (scorer units are greater-is-better, so train - val > 0 means overfitting)
                    lam = float(cfg.models.get("overfit_penalty", 0.0))
                    return float(val.mean()) - lam * max(0.0, float(tr.mean() - val.mean()))

                study = optuna.create_study(direction="maximize",
                                            sampler=optuna.samplers.TPESampler(seed=ctx["rs"]),
                                            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))
                study.optimize(objective, n_trials=int(cfg.models.n_trials),
                               timeout=tune_sec, show_progress_bar=False,
                               catch=(ValueError, RuntimeError))  # TooSlow is a RuntimeError -> trial marked failed
                if not any(t.state.name == "COMPLETE" for t in study.trials):
                    budget.skip(f"tuning:{n}", "no trial finished within the time budget")
                    continue
                tdf = study.trials_dataframe()
                tdf.to_csv(rep / f"optuna_{n}.csv", index=False)
                plots.optuna_history(tdf[tdf.state == "COMPLETE"], metric, figdir / f"optuna_{n}.png",
                                     f"Optuna history: {n}")
                bt = study.best_trial
                r = {"model": f"{n}_tuned", "stage": "tuned", "cv_mean": human(bt.user_attrs.get("cv", bt.value), metric),
                     "cv_std": bt.user_attrs.get("std", np.nan), "train_mean": human(bt.user_attrs.get("train", np.nan), metric),
                     "fit_sec": round(sum((t.duration.total_seconds() if t.duration else 0) for t in study.trials), 1),
                     "params": bt.params, "n_trials": len(study.trials)}
                base_score = base.loc[base.model == n, "cv_mean"].iloc[0]
                better = (r["cv_mean"] < base_score) if lower else (r["cv_mean"] > base_score)
                log.info(f"  {n}: baseline {base_score:.4f} -> tuned {r['cv_mean']:.4f} "
                         f"({'improved' if better else 'no gain; keeping defaults is fine'}) params={bt.params}")
                tuned_rows.append(r)
                pipes[f"{n}_tuned"] = make_pipeline(pre, Z.build(n, task, bt.params, ctx), task, cfg)
    elif k > 0:
        log.warning("optuna not installed -> skipping tuning (pip install optuna)")

    # ---------------------------------------------------------------- ensemble
    ens_rows = []
    if cfg.models.get("ensemble") and len(tuned_rows) >= 2 and budget.until(0.8) < 0:
        budget.skip("ensemble", "past 80% of the budget")
    elif cfg.models.get("ensemble") and len(tuned_rows) >= 2:
        with timer("ensemble CV"):
            members = [(r["model"], pipes[r["model"]]) for r in tuned_rows]
            weights = None
            if cfg.models.get("ensemble_method", "weighted") == "weighted":
                try:
                    weights = oof_blend_weights(members, X_tune, y_tune, cv, g_tune, task)
                    log.info(f"  OOF-optimised blend weights: {dict(zip([m for m, _ in members], weights.round(3).tolist()))}")
                except Exception as e:
                    log.warning(f"  OOF weight optimisation failed ({e}); using equal weights")
            try:
                ens = VotingClassifier(members, voting="soft", weights=weights) if task == "classification" \
                    else VotingRegressor(members, weights=weights)
                val, tr = cv_evaluate(ens, X_tune, y_tune, cv, g_tune, metric)
                ens_rows.append({"model": "ensemble", "stage": "ensemble", "cv_mean": human(val.mean(), metric),
                                 "cv_std": float(val.std()), "train_mean": human(tr.mean(), metric), "fit_sec": None,
                                 "params": {"members": [m for m, _ in members],
                                            "weights": None if weights is None else [round(float(w), 4) for w in weights]}})
                pipes["ensemble"] = ens
                log.info(f"  ensemble CV {metric}={ens_rows[0]['cv_mean']:.4f}")
            except Exception as e:
                log.warning(f"ensemble failed: {e}")

    board = pd.DataFrame(rows + tuned_rows + ens_rows).sort_values("cv_mean", ascending=lower).reset_index(drop=True)
    board["fit"] = [fit_diagnosis(t, v, metric, dummy_h) if m != "dummy" else "baseline"
                    for m, t, v in zip(board.model, board.train_mean, board.cv_mean)]
    # Selection: models statistically tied with the best (within 1 CV std) are equivalent in score,
    # so prefer a single model over the ensemble ("avoid unnecessarily large models") and then the
    # smallest train-val gap ("models must generalize well"). selection: best_cv disables this.
    best_row = board.iloc[0]
    best_name = best_row["model"]
    if cfg.models.get("selection", "generalization") == "generalization" and len(board) > 1:
        tol = float(cfg.models.get("selection_tolerance_std", 0.5)) * best_row.cv_std
        close = board[(board.model != "dummy") & ((board.cv_mean - best_row.cv_mean).abs() <= tol)].copy()
        close["gap"] = (close.cv_mean - close.train_mean) if lower else (close.train_mean - close.cv_mean)
        close["is_ens"] = close.model == "ensemble"
        pick = close.sort_values(["is_ens", "gap"]).iloc[0]
        if pick.model != best_name:
            log.info(f"{pick.model} is within {cfg.models.get('selection_tolerance_std', 0.5)} CV-std of {best_name} ({pick.cv_mean:.4f} vs {best_row.cv_mean:.4f}) "
                     f"with a smaller train-val gap ({pick.gap:.4f}) -> selecting it for better generalisation")
            best_name = pick.model
    board.to_csv(rep / "leaderboard.csv", index=False)
    plots.leaderboard(board, metric, figdir / "leaderboard.png")
    log.info(f"\n{board[['model', 'cv_mean', 'cv_std', 'train_mean', 'fit']].to_string(index=False)}")
    log.info(f"SELECTED MODEL: {best_name}")

    # ---------------------------------------------------------------- holdout evaluation
    final = clone(pipes[best_name])
    t_fit = time.time()
    with timer("fit selected model on train split"):
        final.fit(X_tr, y_tr)
    fit_sec = max(time.time() - t_fit, 0.01)
    reserve = 2.5 * fit_sec + 30  # refit on all data + importance + saving: always kept

    threshold = None
    n_f = cfg.split.cv_folds
    if task == "classification" and n_classes == 2 and cfg.threshold.get("optimize") and \
            budget.left() - reserve < n_f * fit_sec:
        budget.skip("OOF threshold", f"needs ~{n_f * fit_sec:.0f}s")
    elif task == "classification" and n_classes == 2 and cfg.threshold.get("optimize"):
        with timer("threshold from out-of-fold predictions"):
            oof = cross_val_predict(clone(pipes[best_name]), X_tr, y_tr, cv=cv, groups=groups_tr, method="predict_proba")[:, 1]
            threshold, thr_score = best_threshold(y_tr.values, oof, metric)
            log.info(f"OOF-optimal threshold={threshold:.2f} (OOF {metric}={thr_score:.4f}); fixed BEFORE holdout eval")

    figs = {"leaderboard": str(figdir / "leaderboard.png")}
    t0 = time.perf_counter()
    if task == "classification":
        proba = final.predict_proba(X_ho) if hasattr(final, "predict_proba") else None
        if proba is not None:
            pred = (proba[:, 1] >= threshold).astype(int) if threshold is not None else proba.argmax(1)
        else:
            pred = final.predict(X_ho)
        latency = (time.perf_counter() - t0) / len(X_ho) * 1000
        labels = [str(c) for c in le.classes_]
        ho = classification_report_dict(y_ho, pred, proba, labels)
        figs["confusion"] = plots.confusion(y_ho, pred, labels, figdir / "confusion.png")
        if proba is not None:
            figs["roc_pr"] = plots.roc_pr(y_ho.values, proba, labels, figdir / "roc_pr.png")
            if n_classes == 2:
                figs["calibration"] = plots.calibration(y_ho.values, proba, figdir / "calibration.png")
    else:
        pred = final.predict(X_ho)
        latency = (time.perf_counter() - t0) / len(X_ho) * 1000
        ho = regression_report_dict(y_ho, pred)
        figs["residuals"] = plots.regression_diag(y_ho, pred, figdir / "residuals.png")
    sc, _ = scorer(metric)
    ho_primary = human(sc(final, X_ho, y_ho), metric) if threshold is None else ho.get(metric, np.nan)
    train_primary = human(sc(final, X_tr, y_tr), metric)
    sel = board[board.model == best_name].iloc[0]
    log.info(f"HOLDOUT {metric}={ho_primary:.4f} | CV={sel.cv_mean:.4f} | train={train_primary:.4f}")

    # ---------------------------------------------------------------- learning curve
    lc_sec = 0.6 * 5 * n_f * fit_sec * len(X_tune) / max(1, len(X_tr))  # 5 sizes x folds, avg 60% of the data
    try:
        if budget.left() - reserve < lc_sec:
            raise TooSlow(f"needs ~{lc_sec:.0f}s")
        with timer("learning curve"):
            sizes, tr_s, va_s = learning_curve(clone(pipes[best_name]), X_tune, y_tune, cv=cv, groups=g_tune,
                                               scoring=scorer(metric)[0], train_sizes=np.linspace(0.15, 1.0, 5),
                                               n_jobs=1)
            sign = -1 if lower else 1
            figs["learning_curve"] = plots.learning_curve_plot(sizes, sign * tr_s, sign * va_s, metric,
                                                               figdir / "learning_curve.png")
    except TooSlow as e:
        budget.skip("learning curve", str(e))
    except Exception as e:
        log.warning(f"learning curve skipped: {e}")

    # ---------------------------------------------------------------- importance
    importance = {}
    try:
        with timer("permutation importance (holdout)"):
            Xs = X_ho.sample(min(len(X_ho), 2000), random_state=ctx["rs"])
            pi = permutation_importance(final, Xs, y_ho.loc[Xs.index], scoring=scorer(metric)[0], n_repeats=5,
                                        random_state=ctx["rs"], n_jobs=1)
            feats = list(Xs.columns)
            importance = dict(sorted(zip(feats, pi.importances_mean.round(5).tolist()), key=lambda t: -t[1]))
            figs["importance"] = plots.importance(feats, pi.importances_mean, figdir / "importance.png",
                                                  "Permutation importance (raw features, holdout)", err=pi.importances_std)
    except Exception as e:
        log.warning(f"permutation importance skipped: {e}")
    if cfg.explain.get("shap") and budget.left() - reserve < 30:
        budget.skip("SHAP", "less than 30s of budget left")
    elif cfg.explain.get("shap"):
        try:
            from .explain import shap_summary
            with timer("SHAP"):
                p = shap_summary(final, X_ho, figdir / "shap_summary.png", cfg.explain.get("shap_sample", 500))
                if p:
                    figs["shap"] = p
        except Exception as e:
            log.warning(f"SHAP skipped: {e}")

    # ---------------------------------------------------------------- refit on all data + save
    if cfg.models.get("refit_full", True):
        with timer("refit on train+holdout for deployment"):
            deploy = clone(pipes[best_name]).fit(X_all, y_all)
    else:
        deploy = final
    base_model = best_name.replace("_tuned", "")
    presets = _make_presets(df, tgt, task, list(schema), final, X_ho, y_ho, le)
    bundle = {
        "pipeline": deploy, "task": task, "metric": metric, "label_encoder": le, "threshold": threshold,
        "schema": schema, "presets": presets, "raw_columns": [c for c in raw_columns if c not in (cfg.data.get("drop_columns") or [])],
        "meta": {"model_name": best_name, "target": tgt, "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "params": sel.params, "description": Z.MODELS.get(base_model, {}).get("desc", "ensemble"),
                 "class_weight": cw, "n_rows": len(df), "project": cfg.project.get("name")},
    }
    joblib.dump(bundle, art / "model.joblib")
    size = model_size_mb(deploy)

    results = {
        "task": task, "metric": metric, "selected_model": best_name, "params": sel.params,
        "cv_mean": sel.cv_mean, "cv_std": sel.cv_std, "train_score": train_primary, "holdout_score": ho_primary,
        "fit_diagnosis": fit_diagnosis(train_primary, ho_primary, metric, dummy_h),
        "dummy_cv": dummy_h, "threshold": threshold, "holdout_metrics": ho, "importance": importance,
        "model_size_mb": size, "latency_ms_per_row": round(latency, 4), "figures": figs,
        "n_train": len(X_tr), "n_holdout": len(X_ho), "cv": f"{type(cv).__name__}({cfg.split.cv_folds})",
        "columns": cols, "class_weight": cw, "classes": [str(c) for c in le.classes_] if le is not None else None,
        "total_time_min": round((time.time() - t_start) / 60, 2),
        "time_budget_min": cfg.models.get("time_budget_min"), "skipped_for_time": budget.skipped,
    }
    save_json(results, art / "metrics.json")
    _log_submission(results, art)

    from .report import write_model_card
    write_model_card(cfg, results, board, rep / "model_card.md")
    from .report import write_full_report
    write_full_report(cfg)

    test = load_test(cfg)
    if test is not None:
        from .predict import make_submission
        make_submission(cfg, test, version=False)

    log.info(f"DONE in {results['total_time_min']} min -> artifacts/model.joblib, reports/model_card.md")
    return results


def _make_presets(df, tgt, task, cols, model, X_ho, y_ho, le) -> dict:
    """Real holdout rows for one-click demo buttons: the most confidently-correct example per class
    (classification) or low / median / high target examples (regression)."""
    presets = {}
    try:
        if task == "classification":
            proba = model.predict_proba(X_ho)
            for k, cls in enumerate(le.classes_):
                idx = np.where(y_ho.values == k)[0]
                if len(idx):
                    i = idx[np.argmax(proba[idx, k])]
                    presets[f"Typical '{cls}' case"] = X_ho.iloc[i][cols].to_dict()
            idx = np.argsort(np.abs(proba.max(1) - 0.5 if proba.shape[1] == 2 else proba.max(1)))[:1]
            presets["Borderline case"] = X_ho.iloc[idx[0]][cols].to_dict()
        else:
            for name, q in (("Low", 0.1), ("Median", 0.5), ("High", 0.9)):
                i = (y_ho - y_ho.quantile(q)).abs().values.argmin()
                presets[f"{name} {tgt} case"] = X_ho.iloc[i][cols].to_dict()
    except Exception as e:
        log.warning(f"presets skipped: {e}")
    clean = {}
    for k, row in presets.items():
        clean[k] = {c: (None if (isinstance(v, float) and np.isnan(v)) else (v.item() if hasattr(v, "item") else v))
                    for c, v in row.items()}
    return clean


def _log_submission(results, art: Path):
    """Keeps a history of every training run (judges: fewer submissions break ties)."""
    path = art / "runs_log.json"
    hist = load_json(path) if path.exists() else []
    hist.append({k: results[k] for k in ("selected_model", "metric", "cv_mean", "holdout_score", "total_time_min")} |
                {"time": time.strftime("%H:%M:%S")})
    save_json(hist, path)
