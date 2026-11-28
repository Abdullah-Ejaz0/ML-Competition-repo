"""FEEDER-24 train / predict.

  python -m feeder24 train   [--data data] [--fast]
  python -m feeder24 predict --test_dir data/test --out outputs/

Validation: month-grouped CV (6 folds, months assigned round-robin so every fold mixes seasons; July-Oct 2025
is reported separately as the "test-like season"), with a 7-day purge after each validation month so no training
row's history overlaps a validation target day. Every model / threshold / margin choice comes from that CV.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, f1_score, r2_score, roc_auc_score

from . import features as F
from .io import load_test, load_train
from .planner import greedy_station, plan_station, replay_cost

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts" / "feeder24"
N_FOLDS = 6
SEED = 42

B_PARAMS = dict(objective="huber", alpha=0.3, learning_rate=0.045, num_leaves=95, min_child_samples=60,
                feature_fraction=0.75, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
                n_estimators=950, verbose=-1, random_state=SEED, n_jobs=-1)
A_PARAMS = dict(objective="binary", learning_rate=0.02, num_leaves=7, min_child_samples=100,
                feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
                n_estimators=800, verbose=-1, random_state=SEED, n_jobs=-1)
A_SEEDS = (SEED, SEED + 1, SEED + 2)


# Chosen on month-grouped CV (AUC 0.7739 -> 0.7775, F1 0.2907 -> 0.2924, Jul-Oct AUC 0.7715 -> 0.7731, F1 0.2922 -> 0.2965)
A_CATS = ["feeder_num", "category", "station"]   # identifiers are labels, not quantities
A_XGB = True                                      # average with a depth-3 XGBoost
A_F12_SPLIT = True                                # F12 before the Feb-2026 load transfer is a different feeder
A_USE_STATION = True                              # same-station block features (features.A_STATION)
B_USE_PEER = True                                 # peer-category demand features (features.B_PEER)
B_USE_EXTRA = True                                # station-peer and day-type profiles (features.B_EXTRA)
A_USE_PHYS = True                                 # interaction / recency features (features.A_PHYS)
A_XGB_CAT = False                                 # XGBoost with ids as categories


class SeedBagA:
    """LightGBM classifiers with different seeds (ids treated as categories), averaged with a shallow XGBoost.
    Probabilities are averaged, so they stay calibrated."""

    def __init__(self, params, seeds=A_SEEDS, cats=None, xgb=False, xgb_cat=False):
        self.params, self.seeds, self.cats, self.xgb, self.xgb_cat = params, seeds, cats, xgb, xgb_cat

    def _xgb_X(self, X):
        if not getattr(self, "xgb_cat", False) or not self.cats:
            return X
        X = self._prep(X)
        for c in self.cats:
            X[c] = pd.Categorical(X[c], categories=list(range(0, 64)))
        return X

    def _prep(self, X):
        cats = getattr(self, "cats", None)
        if not cats:
            return X
        X = X.copy()
        for c in cats:
            X[c] = X[c].fillna(0).astype(int).clip(lower=0)
        return X

    def fit(self, X, y):
        Xc = self._prep(X)
        p = {**self.params, "cat_smooth": 20.0} if self.cats else self.params
        self.models = [lgb.LGBMClassifier(**{**p, "random_state": s}).fit(Xc, y, categorical_feature=self.cats or "auto")
                       for s in self.seeds]
        self.feature_importances_ = np.mean([m.feature_importances_ for m in self.models], axis=0)
        self.xgb_model = None
        if self.xgb:
            from xgboost import XGBClassifier
            self.xgb_model = XGBClassifier(n_estimators=700, learning_rate=0.02, max_depth=3, min_child_weight=80,
                                           subsample=0.8, colsample_bytree=0.7, reg_lambda=10.0, n_jobs=-1,
                                           random_state=SEED, tree_method="hist",
                                           enable_categorical=bool(self.xgb_cat)).fit(self._xgb_X(X), y)
        return self

    def predict_proba(self, X):
        p = np.mean([m.predict_proba(self._prep(X)) for m in self.models], axis=0)
        if getattr(self, "xgb_model", None) is not None:
            p = (p + self.xgb_model.predict_proba(self._xgb_X(X))) / 2
        return p


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------------------------- folds
def month_folds(dates: pd.Series):
    months = dates.dt.to_period("M")
    uniq = sorted(months.unique())
    fold_of = {m: i % N_FOLDS for i, m in enumerate(uniq)}
    f = months.map(fold_of).to_numpy()
    out = []
    for k in range(N_FOLDS):
        va = f == k
        va_months = [m for m in uniq if fold_of[m] == k]
        purge = np.zeros(len(dates), bool)
        for m in va_months:
            end = m.end_time.normalize()
            purge |= (dates > end).to_numpy() & (dates <= end + pd.Timedelta(days=7)).to_numpy()
        out.append((np.where(~va & ~purge)[0], np.where(va)[0]))
    return out


# ----------------------------------------------------------------------------------------------- task B
def build_b_train(panel, cal, static):
    rows = [F.day_features(panel, t, cal, static) for t in range(7, len(panel.dates))]
    return pd.concat(rows, ignore_index=True)


B_SEEDS = (SEED, 7, 11)


class ResidEnsemble:
    """Predicts the ratio y = demand / L as the 7-day profile + mean of residual models (each fit on y - prof).
    CV: residual target 0.3418 -> 0.3382 MW, + Huber(0.3) 0.3366, + 3-seed average ~0.3345."""

    def __init__(self, models):
        self.models = models

    def predict(self, X):
        return X["prof"].to_numpy() + np.mean([m.predict(X) for m in self.models], axis=0)


def fit_b(X, y, L, params=B_PARAMS):
    r = np.asarray(y) - X["prof"].to_numpy()
    w = np.asarray(L) ** 2                       # weighted loss ~ error in MW, not relative error
    return ResidEnsemble([lgb.LGBMRegressor(**{**params, "random_state": sd}).fit(X, r, sample_weight=w)
                          for sd in B_SEEDS])


def cv_b(df, cols, params=B_PARAMS):
    lab = df["y"].notna().to_numpy()
    oof = np.full(len(df), np.nan)
    for tr, va in month_folds(df["date"]):
        trl = tr[lab[tr]]
        m = fit_b(df.iloc[trl][cols], df["y"].iloc[trl], df["L"].iloc[trl], params)
        oof[va] = m.predict(df.iloc[va][cols])
    return oof


def b_metrics(df, pred_ratio, mask=None):
    ok = df["y"].notna().to_numpy() & ~np.isnan(pred_ratio)
    if mask is not None:
        ok &= mask
    yt = (df["y"] * df["L"]).to_numpy()[ok]
    yp = (pred_ratio * df["L"].to_numpy())[ok]
    return dict(rmse=float(np.sqrt(np.mean((yt - yp) ** 2))), r2=float(r2_score(yt, yp)), n=int(ok.sum()))


# ----------------------------------------------------------------------------------------------- task A
def complaints_proxy(labels: pd.DataFrame, panel) -> dict:
    """Test complaints = snapshot at 00:00 of the target day = 24 h before it.
    In the archive, complaints_24h at (D, block b) covers the 24 h ending at the end of block b (it includes the
    block being predicted -> leakage). The value that matches the test snapshot is (D-1, block 3)."""
    l3 = labels[labels["block"] == 3].set_index(["date", "feeder_id"])["complaints_24h"]
    out = {}
    for t, d in enumerate(panel.dates):
        prev = d - pd.Timedelta(days=1)
        out[t] = np.array([l3.get((prev, f), np.nan) for f in panel.feeders], float)
    return out


def build_a(panel, cal, static, t_list, pred_by_t, compl_by_t):
    return pd.concat([F.block_features(panel, t, cal, static, pred_by_t[t], compl_by_t[t]) for t in t_list],
                     ignore_index=True)


def a_cols(df):
    return [c for c in df.columns if c not in ("date", "feeder_id", "trip")]


def smoothed_f1_threshold(y, p):
    grid = np.linspace(0.02, 0.6, 117)
    f1 = np.array([f1_score(y, p >= g, zero_division=0) for g in grid])
    sm = np.convolve(f1, np.ones(7) / 7, mode="same")
    i = int(np.argmax(sm))
    return float(grid[i]), float(f1[i]), grid, f1


# ----------------------------------------------------------------------------------------------- task C
def plan_day(fc, avail, w, crit, margin, buffer_mw, time_limit=120.0, node_limit=300):
    """fc [n, 24] forecast for one station; best of MILP and greedy judged on the planning forecast."""
    p1 = plan_station(fc, avail, w, crit, margin, buffer_mw, time_limit, node_limit)
    p2 = greedy_station(fc, avail, w, crit, margin, buffer_mw)
    plan_dem = fc * (1 + margin)
    head = avail - np.broadcast_to(np.asarray(buffer_mw, float), (24,))
    c1, c2 = replay_cost(p1, plan_dem, head, w, crit), replay_cost(p2, plan_dem, head, w, crit)
    return p1 if c1 <= c2 else p2


def _bt_one(fc, true, avail, w, crit, margin, buf):
    p = plan_day(fc, avail, w, crit, margin, buf, node_limit=30)
    return replay_cost(p, true, avail, w, crit), replay_cost(np.zeros_like(p), true, avail, w, crit)


def supply_ratios(test_dir: Path | None, data_root: Path):
    """Distribution of available_mw / (7-day same-hour station demand) seen in the test inputs (no labels used)."""
    if test_dir is None or not (Path(test_dir) / "station_supply.csv").exists():
        return None
    feeders, cal, windows, _, _, supply = load_test(test_dir, data_root)
    st = feeders["grid_station"].to_numpy()
    out = []
    for wid, (panel, target) in windows.items():
        prof = np.nanmean(panel.clean[:7], axis=0)       # [24, nf]
        for s in np.unique(st):
            av = supply[(supply.window_id == wid) & (supply.grid_station == s)].sort_values("hour")["available_mw"].to_numpy()
            if len(av) == 24:
                out.append(av / np.nansum(prof[:, st == s], axis=1))
    return np.array(out)


# ----------------------------------------------------------------------------------------------- train
def train(data_root="data", fast=False, test_dir_for_supply="data/test"):
    t0 = time.time()
    ART.mkdir(parents=True, exist_ok=True)
    data_root = ROOT / data_root if not Path(data_root).is_absolute() else Path(data_root)
    log("loading train")
    feeders, cal, panel, labels = load_train(data_root)
    static = F.static_table(feeders)
    log("building task B rows")
    dfb = build_b_train(panel, cal, static)
    lab = dfb["y"].notna().to_numpy()
    # clip absurd targets (meter glitches) before learning
    dfb.loc[dfb["y"] > 4, "y"] = np.nan
    # F12 -> F40 load transfer (F40 commissioned 2026-02-01): the 7-day history straddles two regimes for a week
    trans = dfb["feeder_id"].isin(["F12", "F40"]) & dfb["date"].between("2026-01-31", "2026-02-08")
    dfb.loc[trans, "y"] = np.nan
    season = dfb["date"].dt.month.isin([7, 8, 9, 10]).to_numpy() & (dfb["date"].dt.year == 2025).to_numpy()
    metrics = {"n_rows_b": int(len(dfb)), "n_labelled_b": int(lab.sum())}
    base = b_metrics(dfb, dfb["prof"].to_numpy())
    metrics["b_baseline_7d_profile"] = base
    log("B baseline (7-day same-hour mean):", base)

    params = dict(B_PARAMS)
    if fast:
        params["n_estimators"] = 250
    results = {}
    for use_id in [False]:   # feeder_id was tested: no real CV gain, and worse when feeders get re-arranged
        cols = F.b_feature_cols(dfb, use_id)
        if not B_USE_PEER:
            cols = [c for c in cols if c not in F.B_PEER]
        if not B_USE_EXTRA:
            cols = [c for c in cols if c not in F.B_EXTRA]
        oof = cv_b(dfb, cols, params)
        results[use_id] = (oof, cols, b_metrics(dfb, oof))
        log(f"B CV feeder_id={use_id}:", results[use_id][2], "| Jul-Oct 2025:", b_metrics(dfb, oof, season))
    # feeder_id only if it clearly helps (>1% RMSE): without it the model follows each feeder's current week,
    # which is safer when feeders get re-arranged
    use_id = True if (True in results and results[True][2]["rmse"] < 0.99 * results[False][2]["rmse"]) else False
    oof_b, cols_b, mb = results[use_id]
    metrics["b_cv"] = mb
    metrics["b_cv_jul_oct_2025"] = b_metrics(dfb, oof_b, season)
    # extra rubric metrics: MSE / MAE per feeder-hour, and RMSE of the station totals (what Task C depends on)
    okm = dfb["y"].notna().to_numpy() & ~np.isnan(oof_b)
    err = ((dfb["y"] - oof_b) * dfb["L"]).to_numpy()[okm]
    st_map = dict(zip(feeders["feeder_id"], feeders["grid_station"]))
    se = pd.DataFrame({"date": dfb["date"].to_numpy()[okm], "hour": dfb["hour"].to_numpy()[okm],
                       "st": dfb["feeder_id"].map(st_map).to_numpy()[okm], "e": err}).groupby(["date", "hour", "st"])["e"].sum()
    mb.update(mse=float(np.mean(err ** 2)), mae=float(np.mean(np.abs(err))), station_rmse=float(np.sqrt(np.mean(se ** 2))))
    metrics["b_use_feeder_id"] = bool(use_id)
    metrics["b_cv_by_variant"] = {str(k): v[2] for k, v in results.items()}
    log("fitting final B")
    ok = dfb["y"].notna().to_numpy()
    model_b = fit_b(dfb.loc[ok, cols_b], dfb.loc[ok, "y"], dfb.loc[ok, "L"], params)

    # OOF B prediction in MW per day -> Task A feature (never in-sample)
    nf = len(panel.feeders)
    oof_mw = oof_b * dfb["L"].to_numpy()
    days = dfb["date"].to_numpy()
    tlist = list(range(7, len(panel.dates)))
    pred_by_t = {t: oof_mw[i * 24 * nf:(i + 1) * 24 * nf].reshape(24, nf) for i, t in enumerate(tlist)}

    log("building task A rows")
    compl = complaints_proxy(labels, panel)
    dfa = build_a(panel, cal, static, tlist, pred_by_t, compl)
    lab_a = labels.set_index(["date", "feeder_id", "block"])["trip"]
    dfa["trip"] = [lab_a.get((d, f, b), np.nan) for d, f, b in zip(dfa["date"], dfa["feeder_id"], dfa["block"])]
    dfa = dfa.dropna(subset=["trip"]).reset_index(drop=True)
    if A_F12_SPLIT:   # in training only: pre-transfer F12 gets its own id (at test time F12 is the post-transfer feeder)
        dfa.loc[(dfa.feeder_id == "F12") & (dfa.date < "2026-02-01"), "feeder_num"] = 41
    colsa = a_cols(dfa)
    if not A_USE_STATION:
        colsa = [c for c in colsa if c not in F.A_STATION]
    if not A_USE_PHYS:
        colsa = [c for c in colsa if c not in F.A_PHYS]
    ap = dict(A_PARAMS)
    if fast:
        ap["n_estimators"] = 400
    oof_a = np.full(len(dfa), np.nan)
    for tr, va in month_folds(dfa["date"]):
        m = SeedBagA(ap, cats=A_CATS, xgb=A_XGB, xgb_cat=A_XGB_CAT).fit(dfa.iloc[tr][colsa], dfa["trip"].iloc[tr])
        oof_a[va] = m.predict_proba(dfa.iloc[va][colsa])[:, 1]
    ya = dfa["trip"].to_numpy().astype(int)
    thr, f1_at, _, _ = smoothed_f1_threshold(ya, oof_a)
    sea_a = dfa["date"].dt.month.isin([7, 8, 9, 10]).to_numpy() & (dfa["date"].dt.year == 2025).to_numpy()
    thr_sea, _, _, _ = smoothed_f1_threshold(ya[sea_a], oof_a[sea_a])
    log(f"A threshold check: all months {thr:.3f} | Jul-Oct 2025 only {thr_sea:.3f} | F1 on Jul-Oct at global "
        f"{f1_score(ya[sea_a], oof_a[sea_a] >= thr):.4f} vs at seasonal {f1_score(ya[sea_a], oof_a[sea_a] >= thr_sea):.4f}")
    metrics["a_threshold_jul_oct_2025"] = thr_sea
    # baseline: historical trip rate per feeder x block, computed out-of-fold (no validation labels)
    base_rate = np.full(len(dfa), ya.mean())
    folds_a = month_folds(dfa["date"])
    for tr, va in folds_a:
        rate = dfa.iloc[tr].groupby(["feeder_id", "block"])["trip"].mean()
        base_rate[va] = [rate.get((f_, b_), ya[tr].mean()) for f_, b_ in zip(dfa["feeder_id"].iloc[va], dfa["block"].iloc[va])]
    # nested F1: each fold scored with the cut-off chosen on the other folds only (an unbiased F1 estimate)
    nested = np.zeros(len(dfa), bool)
    for k, (tr, va) in enumerate(folds_a):
        others = np.concatenate([v for j, (_, v) in enumerate(folds_a) if j != k])
        nested[va] = oof_a[va] >= smoothed_f1_threshold(ya[others], oof_a[others])[0]
    pc = np.clip(oof_a, 1e-6, 1 - 1e-6)
    metrics["a_cv"] = dict(auc=float(roc_auc_score(ya, oof_a)), f1=float(f1_score(ya, oof_a >= thr)),
                           threshold=thr, pos_rate=float(ya.mean()),
                           auc_jul_oct_2025=float(roc_auc_score(ya[sea_a], oof_a[sea_a])),
                           f1_jul_oct_2025=float(f1_score(ya[sea_a], oof_a[sea_a] >= thr)),
                           f1_nested=float(f1_score(ya, nested)),
                           accuracy=float(((oof_a >= thr) == ya).mean()),
                           accuracy_at_0_5=float(((oof_a >= 0.5) == ya).mean()),
                           pr_auc=float(average_precision_score(ya, oof_a)),
                           brier=float(np.mean((oof_a - ya) ** 2)),
                           log_loss=float(-np.mean(ya * np.log(pc) + (1 - ya) * np.log(1 - pc))),
                           auc_feeder_block_rate_baseline=float(roc_auc_score(ya, base_rate)))
    log("A CV:", metrics["a_cv"])
    model_a = SeedBagA(ap, cats=A_CATS, xgb=A_XGB, xgb_cat=A_XGB_CAT).fit(dfa[colsa], dfa["trip"])
    imp_a = pd.Series(model_a.feature_importances_, colsa).sort_values(ascending=False).head(15).to_dict()

    # ------------------------------------------------------------------ Task C margin tuning
    log("tuning shedding margin on backtest days")
    ratios = supply_ratios(ROOT / test_dir_for_supply if test_dir_for_supply else None, data_root)
    rng = np.random.default_rng(SEED)
    st = feeders["grid_station"].to_numpy()
    w = feeders["priority_weight"].to_numpy(float)
    crit = feeders["critical"].to_numpy(int)
    stations = np.unique(st)
    commissioned = pd.to_datetime(feeders["commissioned"]).to_numpy()

    def day_arrays(t):
        """Forecast and clean actuals [24, nf] for day t; feeders not yet commissioned count as 0 / 0."""
        fc = pred_by_t[t].copy()
        tr = panel.clean[t].copy()
        gone = commissioned > np.datetime64(panel.dates[t])
        fc[:, gone] = 0.0
        tr[:, gone] = 0.0
        return fc, tr

    # station-level forecast error per hour, summed over the station's feeders so errors that move together
    # (a day hotter than forecast) are not averaged away. Afternoon/evening hours are often masked for some
    # feeders (shed + pick-up), so the station error is measured on the feeders that are clean and scaled up to
    # the whole station, provided they carry >= 50% of its forecast load. Warm months only; 3-hour smoothing.
    warm = [i for i, t in enumerate(tlist) if panel.dates[t].month in (5, 6, 7, 8, 9, 10)]
    sigma, sigma_q85, coverage_days = {}, {}, {}
    ratio_pool = {}                    # per feeder-hour: actual / forecast on clean warm hours (for the backtest)
    for s in stations:
        sel = st == s
        E = []
        for i in warm:
            fc, tr = day_arrays(tlist[i])
            fc, tr = fc[:, sel], tr[:, sel]
            seen = ~np.isnan(tr)
            tot = fc.sum(axis=1)
            cov = np.where(tot > 0, (fc * seen).sum(axis=1) / np.maximum(tot, 1e-9), 0)
            err = np.where(seen, tr - fc, 0).sum(axis=1) / np.maximum(cov, 1e-9)
            E.append(np.where(cov >= 0.5, err, np.nan))
        E = np.array(E)
        coverage_days[s] = np.sum(~np.isnan(E), axis=0).tolist()
        sd = np.nanstd(E, axis=0)
        sd = np.where(np.isnan(sd), np.nanmean(sd), sd)
        sigma[s] = (np.roll(sd, 1) + sd + np.roll(sd, -1)) / 3
        # alternative: only under-forecasts cause overloads -> upper tail of the error (85th percentile, >= 0)
        q = np.clip(np.nanpercentile(E, 85, axis=0), 0, None)
        q = np.where(np.isnan(q), np.nanmean(q), q)
        sigma_q85[s] = (np.roll(q, 1) + q + np.roll(q, -1)) / 3
    for i in warm:
        fc, tr = day_arrays(tlist[i])
        seen = ~np.isnan(tr) & (fc > 0.05)
        for h, j in zip(*np.where(seen)):
            ratio_pool.setdefault((j, h), []).append(tr[h, j] / fc[h, j])
    metrics["c_station_sigma_mw"] = {s: [round(float(x), 3) for x in v] for s, v in sigma.items()}
    metrics["c_sigma_days_per_hour"] = coverage_days
    log("station error sigma (MW, mean over hours):", {s: round(float(v.mean()), 3) for s, v in sigma.items()})
    log("days used per hour (min):", {s: int(min(v)) for s, v in coverage_days.items()})

    cand = [i for i, t in enumerate(tlist) if panel.dates[t].month in (6, 7, 8, 9, 10)]
    pick = rng.choice(cand, size=min(12 if fast else 30, len(cand)), replace=False)
    n_draws = 2 if fast else 3        # several supply draws per station-day -> smoother cost curve
    cases = []
    for i in pick:
        t = tlist[i]
        fcd, trd = day_arrays(t)
        # real demand for masked (shed / tripped) hours is unknown: use the forecast times the error the clean
        # feeders of the same station showed that hour (keeps the station-wide error), or, if none were clean,
        # a historical actual/forecast ratio for that feeder and hour. Never zero error.
        true = trd.copy()
        for s in stations:
            sel = np.where(st == s)[0]
            for h in range(24):
                seen = ~np.isnan(trd[h, sel])
                miss = sel[~seen]
                if not len(miss):
                    continue
                fsum = fcd[h, sel[seen]].sum()
                if seen.any() and fsum > 0.5:
                    true[h, miss] = fcd[h, miss] * trd[h, sel[seen]].sum() / fsum
                else:
                    for j in miss:
                        pool = ratio_pool.get((j, h))
                        true[h, j] = fcd[h, j] * (pool[rng.integers(len(pool))] if pool else 1.0)
        fc, true = fcd.T, true.T
        prof = np.nanmean(panel.clean[t - 7:t], axis=0)
        for s in stations:
            sel = st == s
            for _ in range(n_draws):
                if ratios is not None and len(ratios):
                    r = ratios[rng.integers(len(ratios))]
                else:
                    r = rng.uniform(0.75, 1.0, 24)
                avail = r * np.nansum(prof[:, sel], axis=1)
                cases.append((s, (fc[sel], true[sel], avail, w[sel], crit[sel])))
    # planning load = forecast x (1 + k2) + k1 x sigma[station, hour]: only two numbers are tuned.
    # The setting currently in production (its own sigma) competes on the same cases, so a change must beat it.
    grid = [(k2, k1, "new") for k2 in [0.02, 0.04, 0.06, 0.08] for k1 in [0.0, 0.5, 1.0]] if not fast else \
        [(k2, k1, "new") for k2 in [0.0, 0.04] for k1 in [0.0, 1.0]]
    if not fast:
        grid += [(0.0, 1.0, "q85"), (0.02, 0.5, "q85"), (0.02, 1.0, "q85"), (0.04, 0.5, "q85")]
    sig_sets = {"new": sigma, "q85": sigma_q85}
    prev_path = ART / "bundle.joblib"
    if prev_path.exists():
        prev = joblib.load(prev_path)
        if "sigma" in prev:
            sig_sets["current"] = prev["sigma"]
            grid.append((float(prev["margin"]), float(prev["k_sigma"]), "current"))
    res = {}
    zero_cost = None
    for k2, k1, which in grid:
        sg = sig_sets[which]
        out = Parallel(n_jobs=-1)(delayed(_bt_one)(*c, k2, k1 * np.asarray(sg.get(s, np.zeros(24)))) for s, c in cases)
        res[(k2, k1, which)] = float(np.mean([o[0] for o in out]))
        zero_cost = float(np.mean([o[1] for o in out]))
        log(f"  {which:7s} margin={k2:.2f} k_sigma={k1:.1f}  mean cost/station-day={res[(k2, k1, which)]:.1f}  (shed-nothing {zero_cost:.1f})")
    best = min(res, key=res.get)
    sigma = sig_sets[best[2]]
    cur = [k for k in res if k[2] == "current"]
    metrics["c_backtest"] = dict(margin=best[0], k_sigma=best[1], sigma_source=best[2], mean_cost=res[best],
                                 current_setting_cost=res[cur[0]] if cur else None, shed_nothing_cost=zero_cost,
                                 n_station_days=len(cases), grid={f"{k[0]}|{k[1]}|{k[2]}": v for k, v in res.items()})
    log("C best:", best, res[best], "| current setting:", res[cur[0]] if cur else None, "| shed nothing:", zero_cost)
    best = best[:2]

    # ------------------------------------------------------------------ diagnostics for the "Model quality" page
    log("diagnostics: train fit, forward test, out-of-fold predictions")
    Lv = dfb["L"].to_numpy()
    st_of = dict(zip(feeders["feeder_id"], feeders["grid_station"]))
    diag_b = pd.DataFrame({
        "date": dfb["date"].to_numpy()[ok], "hour": dfb["hour"].to_numpy()[ok],
        "feeder_id": dfb["feeder_id"].to_numpy()[ok],
        "y_mw": (dfb["y"].to_numpy() * Lv)[ok].astype(np.float32),
        "pred_mw": (oof_b * Lv)[ok].astype(np.float32),
        "base_mw": (dfb["prof"].to_numpy() * Lv)[ok].astype(np.float32),
    })
    diag_b["station"] = diag_b["feeder_id"].map(st_of)
    diag_a = pd.DataFrame({"date": dfa["date"], "block": dfa["block"], "y": ya, "p": oof_a.astype(np.float32)})
    fit = {"b_train_rmse": b_metrics(dfb, model_b.predict(dfb[cols_b]), ok)["rmse"], "b_cv_rmse": mb["rmse"],
           "a_train_auc": float(roc_auc_score(ya, model_a.predict_proba(dfa[colsa])[:, 1])),
           "a_cv_auc": metrics["a_cv"]["auc"]}
    if not fast:   # forward test: train on data before Mar 2026, score Mar-Jun 2026 (how the real test works)
        cut = pd.Timestamp("2026-03-01")
        trb = (dfb["date"] < cut - pd.Timedelta(days=7)).to_numpy() & ok
        teb = (dfb["date"] >= cut).to_numpy()
        mf = fit_b(dfb.loc[trb, cols_b], dfb.loc[trb, "y"], dfb.loc[trb, "L"], params)
        pf = np.full(len(dfb), np.nan)
        pf[teb] = mf.predict(dfb.loc[teb, cols_b])
        fit["b_forward_rmse"] = b_metrics(dfb, pf, teb)["rmse"]
        fit["b_forward_baseline_rmse"] = b_metrics(dfb, dfb["prof"].to_numpy(), teb)["rmse"]
        tra = (dfa["date"] < cut - pd.Timedelta(days=7)).to_numpy()
        tea = (dfa["date"] >= cut).to_numpy()
        pa = SeedBagA(ap, cats=A_CATS, xgb=A_XGB, xgb_cat=A_XGB_CAT).fit(dfa.loc[tra, colsa], dfa.loc[tra, "trip"]).predict_proba(dfa.loc[tea, colsa])[:, 1]
        fit["a_forward_auc"] = float(roc_auc_score(ya[tea], pa))
        fit["a_forward_f1"] = float(f1_score(ya[tea], pa >= thr))
        fit["a_forward_mean_pred"], fit["a_forward_rate"] = float(pa.mean()), float(ya[tea].mean())
    metrics["fit_check"] = fit
    log("fit check:", {k: round(v, 4) for k, v in fit.items()})
    joblib.dump(dict(b=diag_b, a=diag_a, fit=fit, c_grid={f"{k[0]}|{k[1]}": v for k, v in res.items() if k[2] == "new"},
                     c_best=best, c_zero=zero_cost, sigma=sigma, threshold=thr,
                     a_importance=pd.Series(model_a.feature_importances_, colsa).sort_values(ascending=False)),
                ART / "diagnostics.joblib", compress=3)

    bundle = dict(model_b=model_b, cols_b=cols_b, model_a=model_a, cols_a=colsa, threshold=thr,
                  margin=best[0], k_sigma=best[1], sigma=sigma, trained_at=time.strftime("%Y-%m-%d %H:%M"))
    joblib.dump(bundle, ART / "bundle.joblib", compress=3)
    metrics["model_size_mb"] = round(os.path.getsize(ART / "bundle.joblib") / 1e6, 2)
    metrics["train_time_sec"] = round(time.time() - t0, 1)
    metrics["a_top_features"] = {k: int(v) for k, v in imp_a.items()}
    (ART / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log("saved", ART / "bundle.joblib", metrics["model_size_mb"], "MB in", metrics["train_time_sec"], "s")
    return metrics


# ----------------------------------------------------------------------------------------------- predict
def predict(test_dir="data/test", out_dir="outputs", data_root="data", bundle=None, write=True):
    t0 = time.time()
    test_dir, data_root = Path(test_dir), Path(data_root)
    if not data_root.is_absolute() and not data_root.exists():
        data_root = ROOT / data_root
    bundle = bundle or joblib.load(ART / "bundle.joblib")
    feeders, cal, windows, a_rows, b_rows, supply = load_test(test_dir, data_root)
    static = F.static_table(feeders)
    fids = feeders["feeder_id"].tolist()
    nf = len(fids)
    st = feeders["grid_station"].to_numpy()
    w = feeders["priority_weight"].to_numpy(float)
    crit = feeders["critical"].to_numpy(int)
    b_out, a_out, c_out, detail = [], [], [], {}
    jobs = []
    for wid, (panel, target) in windows.items():
        dfb = F.day_features(panel, 7, cal, static)
        pred = np.clip(bundle["model_b"].predict(dfb[bundle["cols_b"]]), 0, None) * dfb["L"].to_numpy()
        pred24 = pred.reshape(24, nf)
        bdf = pd.DataFrame({"window_id": wid, "feeder_id": dfb["feeder_id"], "date": target,
                            "hour": dfb["hour"], "demand_mw": pred})
        b_out.append(bdf)
        ar = a_rows[a_rows.window_id == wid]
        cmap = ar.groupby("feeder_id")["complaints_24h"].first()
        compl = np.array([cmap.get(f, np.nan) for f in fids], float)
        dfa = F.block_features(panel, 7, cal, static, pred24, compl)
        prob = bundle["model_a"].predict_proba(dfa[bundle["cols_a"]])[:, 1]
        a_out.append(pd.DataFrame({"window_id": wid, "feeder_id": dfa["feeder_id"], "date": target,
                                   "block": dfa["block"], "trip_prob": prob}))
        for s in np.unique(st):
            sel = np.where(st == s)[0]
            if supply is not None:
                sv = supply[(supply.window_id == wid) & (supply.grid_station == s)].set_index("hour")["available_mw"]
                avail = sv.reindex(range(24)).ffill().bfill().to_numpy(float)
            else:
                avail = np.full(24, np.inf)
            jobs.append((wid, target, s, sel, pred24[:, sel].T, avail))
    def station_buffer(s):
        if "sigma" in bundle:                                   # per-hour buffer k1 x sigma[station, hour]
            return bundle["k_sigma"] * np.asarray(bundle["sigma"].get(s, np.zeros(24)))
        return bundle.get("buffer_mw", 0.0)                     # older bundles: flat MW buffer

    plans = Parallel(n_jobs=-1)(delayed(plan_day)(fc, av, w[sel], crit[sel], bundle["margin"], station_buffer(s))
                                for (_, _, s, sel, fc, av) in jobs)
    for (wid, target, s, sel, fc, av), p in zip(jobs, plans):
        for jj, j in enumerate(sel):
            c_out.append(pd.DataFrame({"window_id": wid, "feeder_id": fids[j], "date": target,
                                       "hour": range(24), "shed": p[jj]}))
        exp = replay_cost(p, fc, av, w[sel], crit[sel], detail=True)
        detail[(wid, s)] = dict(feeders=[fids[j] for j in sel], forecast=fc, avail=av, plan=p,
                                expected=exp, zero=replay_cost(np.zeros_like(p), fc, av, w[sel], crit[sel]))
    B = pd.concat(b_out)
    A = pd.concat(a_out)
    C = pd.concat(c_out)
    keys_b = ["window_id", "feeder_id", "date", "hour"]
    sub_b = b_rows.merge(B, on=keys_b, how="left")[["row_id", "demand_mw"]]
    sub_c = b_rows.merge(C, on=keys_b, how="left")[["row_id", "shed"]]
    sub_a = a_rows.merge(A, on=["window_id", "feeder_id", "date", "block"], how="left")[["row_id", "trip_prob"]]
    # safety: any row we could not score gets a sensible default instead of NaN
    sub_b["demand_mw"] = sub_b["demand_mw"].fillna(B["demand_mw"].median()).round(4)
    sub_a["trip_prob"] = sub_a["trip_prob"].fillna(A["trip_prob"].mean()).round(5)
    sub_a["trip_flag"] = (sub_a["trip_prob"] >= bundle["threshold"]).astype(int)
    sub_c["shed"] = sub_c["shed"].fillna(0).astype(int)
    assert len(sub_a) == len(a_rows) and len(sub_b) == len(b_rows) and len(sub_c) == len(b_rows)
    runtime = time.time() - t0
    if write:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        sub_a.to_csv(out / "submission_a.csv", index=False)
        sub_b.to_csv(out / "submission_b.csv", index=False)
        sub_c.to_csv(out / "submission_c.csv", index=False)
    return dict(sub_a=sub_a, sub_b=sub_b, sub_c=sub_c, A=A, B=B, C=C, detail=detail, feeders=feeders,
                runtime_sec=runtime, threshold=bundle["threshold"], margin=bundle["margin"],
                buffer_mw=float(bundle.get("k_sigma", bundle.get("buffer_mw", 0.0))),
                buffer_desc=(f"+ {bundle['k_sigma']:.1f} x station error sigma (per hour)" if "sigma" in bundle
                             else f"+ {bundle.get('buffer_mw', 0.0):.1f} MW"),
                windows={wid: target for wid, (_, target) in windows.items()})
