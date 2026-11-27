"""Time-series forecasting (sales, demand, energy, traffic, prices...) — one or many series, multi-step horizon.

CSV with a date column + target (+ optional series id column + optional known-in-advance features like promo/holiday):
  python dl/forecasting.py train --csv data/sales.csv --date date --target sales --id store --horizon 14
  python dl/forecasting.py train --csv data/energy.csv --date timestamp --target load --horizon 24 --freq h
  python dl/forecasting.py forecast            # -> artifacts/forecast.csv for the next `horizon` steps

Models compared with ROLLING-ORIGIN backtesting (the last `folds` x `horizon` periods, never shuffled):
  naive (last value), seasonal_naive (value one season ago), moving_average, and
  lightgbm: ONE global model over all series with strictly causal features (lags >= 1, rolling stats of the past,
            calendar, series id, exogenous) forecasting RECURSIVELY step by step.
The best by backtest MAE is refit on everything and used for the future forecast.
Metrics: MAE, RMSE, sMAPE, MASE (scaled by seasonal-naive error; < 1 beats the seasonal baseline).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ART = Path(__import__("os").environ.get("MVP_ARTIFACTS", ROOT / "artifacts"))  # override for tests
ART.mkdir(exist_ok=True)
SEASON = {"D": 7, "B": 5, "W": 52, "M": 12, "MS": 12, "Q": 4, "QS": 4, "H": 24, "h": 24, "min": 60, "T": 60}


# ------------------------------------------------------------------ data
def load(a) -> pd.DataFrame:
    df = pd.read_csv(a.csv)
    df[a.date] = pd.to_datetime(df[a.date])
    if not a.id:
        df["__series"] = "all"
        a.id = "__series"
    df = df.sort_values([a.id, a.date]).reset_index(drop=True)
    df[a.id] = df[a.id].astype(str)
    return df


def infer_freq(df, a) -> str:
    one = df[df[a.id] == df[a.id].iloc[0]][a.date]
    f = pd.infer_freq(one.iloc[: min(len(one), 50)])
    return f or "D"


def season_len(freq: str, override) -> int:
    if override:
        return int(override)
    return SEASON.get(freq.split("-")[0], SEASON.get(freq.rstrip("S"), 7))


# ------------------------------------------------------------------ features (strictly causal)
LAGS = (1, 2, 3, 7, 14, 28)
WINDOWS = (3, 7, 14, 28)


def make_features(hist: pd.DataFrame, a, s: int) -> pd.DataFrame:
    df = hist.copy()
    g = df.groupby(a.id)[a.target]
    lags = sorted(set(LAGS) | {s})
    for l in lags:
        df[f"lag_{l}"] = g.shift(l)
    sh = g.shift(1)
    for w in WINDOWS:
        roll = sh.groupby(df[a.id]).rolling(w, min_periods=1)
        df[f"rmean_{w}"] = roll.mean().reset_index(level=0, drop=True)
        df[f"rstd_{w}"] = roll.std().reset_index(level=0, drop=True)
    d = df[a.date]
    df["dow"], df["dom"], df["month"], df["doy"], df["hour"] = d.dt.dayofweek, d.dt.day, d.dt.month, d.dt.dayofyear, d.dt.hour
    df["t"] = (d - pd.Timestamp("2000-01-01")).dt.days  # absolute -> identical in training and recursion
    df["series_code"] = df[a.id].map(a.codes).fillna(-1).astype(int)
    return df


def tail_needed(a, s) -> int:
    return max(max(LAGS), s, max(WINDOWS)) + 2


def feature_cols(df, a):
    drop = {a.date, a.target, a.id}
    return [c for c in df.columns if c not in drop and pd.api.types.is_numeric_dtype(df[c])]


# ------------------------------------------------------------------ models
def fit_lgb(train_df, a, s):
    from lightgbm import LGBMRegressor
    f = make_features(train_df, a, s)
    cols = feature_cols(f, a)
    f = f.dropna(subset=["lag_1"])  # LightGBM handles the remaining NaN lags natively
    m = LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=20, subsample=0.8,
                      subsample_freq=1, colsample_bytree=0.8, objective="l1" if a.loss == "mae" else "l2",
                      verbose=-1, random_state=42)
    m.fit(f[cols], f[a.target])
    return m, cols


def recursive_forecast(model, cols, history, future_dates, a, s, exog=None) -> pd.DataFrame:
    """Step-by-step: each predicted value becomes the lag for the next step (no future leakage)."""
    hist = history.copy()
    out = []
    need = tail_needed(a, s)
    for step_dates in future_dates:  # list of DataFrames [id, date] per step
        rows = step_dates.copy()
        rows[a.target] = np.nan
        if exog is not None:
            rows = rows.merge(exog, on=[a.id, a.date], how="left")
        recent = hist.groupby(a.id).tail(need)  # only the window the features need -> fast
        tmp = pd.concat([recent, rows], ignore_index=True)
        f = make_features(tmp, a, s).iloc[len(recent):]
        yhat = model.predict(f[cols])
        rows[a.target] = yhat
        out.append(rows)
        hist = pd.concat([hist, rows[hist.columns.intersection(rows.columns)]], ignore_index=True)
    return pd.concat(out, ignore_index=True)


def baseline(kind, history, future, a, s) -> pd.DataFrame:
    res = []
    for sid, fut in future.groupby(a.id):
        y = history.loc[history[a.id] == sid, a.target].to_numpy()
        h = len(fut)
        if kind == "naive":
            p = np.repeat(y[-1], h)
        elif kind == "seasonal_naive":
            p = np.array([y[-s + (i % s)] if len(y) >= s else y[-1] for i in range(h)])
        else:
            p = np.repeat(y[-min(len(y), s):].mean(), h)
        res.append(fut.assign(**{a.target: p}))
    return pd.concat(res, ignore_index=True)


def metrics(y, p, scale) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = y - p
    return {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "sMAPE": float(np.mean(2 * np.abs(e) / (np.abs(y) + np.abs(p) + 1e-9)) * 100),
            "MASE": float(np.abs(e).mean() / (scale + 1e-9))}


def future_steps(last_dates: pd.DataFrame, a, freq, h) -> list[pd.DataFrame]:
    steps = []
    for k in range(1, h + 1):
        steps.append(pd.DataFrame({a.id: last_dates[a.id].values,
                                   a.date: [d + k * pd.tseries.frequencies.to_offset(freq) for d in last_dates[a.date]]}))
    return steps


# ------------------------------------------------------------------ train / backtest
def train(a):
    t0 = time.time()
    df = load(a)
    freq = a.freq or infer_freq(df, a)
    s = season_len(freq, a.season)
    exog_cols = [c for c in (a.exog or []) if c in df.columns]
    keep = [a.id, a.date, a.target] + exog_cols
    df = df[keep]
    dates = np.sort(df[a.date].unique())
    print(f"{df[a.id].nunique()} series | {len(dates)} periods | freq={freq} season={s} horizon={a.horizon}")
    results = {m: [] for m in ("naive", "seasonal_naive", "moving_average", "lightgbm")}
    a.codes = {sid: i for i, sid in enumerate(sorted(df[a.id].unique()))}
    if len(dates) < (a.folds + 2) * a.horizon:
        a.folds = max(1, len(dates) // a.horizon - 2)
        print(f"short history -> using {a.folds} backtest fold(s)")
    for k in range(a.folds, 0, -1):  # rolling origin: train on everything before the cut, test the next horizon
        ci = len(dates) - k * a.horizon - 1
        cut, window = dates[ci], dates[ci + 1: ci + 1 + a.horizon]
        hist = df[df[a.date] <= cut]
        fut = df[df[a.date].isin(window)]
        # MASE scale: in-sample seasonal-naive MAE on the training window
        scale = hist.groupby(a.id)[a.target].apply(lambda x: x.diff(s).abs().mean()).mean()
        for name in ("naive", "seasonal_naive", "moving_average"):
            p = baseline(name, hist, fut[[a.id, a.date]], a, s).merge(fut, on=[a.id, a.date], suffixes=("_p", ""))
            results[name].append(metrics(p[a.target], p[f"{a.target}_p"], scale))
        if time.time() - t0 < a.time_budget_min * 60:
            m, cols = fit_lgb(hist, a, s)
            last = hist.groupby(a.id).tail(1)[[a.id, a.date]]
            steps = future_steps(last, a, freq, a.horizon)
            exog = df[[a.id, a.date] + exog_cols] if exog_cols else None
            p = recursive_forecast(m, cols, hist, steps, a, s, exog)
            p = p.merge(fut, on=[a.id, a.date], suffixes=("_p", ""))
            if len(p):
                results["lightgbm"].append(metrics(p[a.target], p[f"{a.target}_p"], scale))
        print(f"  fold cut={pd.Timestamp(cut).date()} " + " | ".join(
            f"{n} MAE={r[-1]['MAE']:.3f}" for n, r in results.items() if r))
    board = {n: {k: float(np.mean([r[k] for r in rs])) for k in rs[0]} for n, rs in results.items() if rs}
    best = min(board, key=lambda n: board[n]["MAE"])
    print("\nBACKTEST (mean over folds):")
    for n, r in sorted(board.items(), key=lambda kv: kv[1]["MAE"]):
        print(f"  {n:<15} MAE={r['MAE']:.4f} RMSE={r['RMSE']:.4f} sMAPE={r['sMAPE']:.2f}% MASE={r['MASE']:.3f}")
    bundle = {"best": best, "freq": freq, "season": s,
              "args": {k: getattr(a, k) for k in ("date", "target", "id", "horizon", "loss", "codes")},
              "exog": exog_cols, "history": df}
    if best == "lightgbm":
        bundle["model"], bundle["cols"] = fit_lgb(df, a, s)
    joblib.dump(bundle, ART / "forecast_model.joblib")
    json.dump({"best": best, "backtest": board, "folds": a.folds, "horizon": a.horizon, "freq": freq, "season": s,
               "n_series": int(df[a.id].nunique()), "train_minutes": round((time.time() - t0) / 60, 2)},
              open(ART / "forecast_metrics.json", "w"), indent=2)
    print(f"SELECTED: {best} -> artifacts/forecast_model.joblib")
    ForecastPredictor().forecast().to_csv(ART / "forecast.csv", index=False)
    print("future forecast -> artifacts/forecast.csv")


class ForecastPredictor:
    def __init__(self):
        if not (ART / "forecast_model.joblib").exists():
            raise FileNotFoundError("No forecasting model. Run: python dl/forecasting.py train ...")
        self.b = joblib.load(ART / "forecast_model.joblib")
        self.a = argparse.Namespace(**self.b["args"])

    def forecast(self, horizon: int | None = None, history: pd.DataFrame | None = None) -> pd.DataFrame:
        a, b = self.a, self.b
        h = horizon or a.horizon
        hist = b["history"] if history is None else history
        last = hist.groupby(a.id).tail(1)[[a.id, a.date]]
        steps = future_steps(last, a, b["freq"], h)
        if b["best"] == "lightgbm":
            fc = recursive_forecast(b["model"], b["cols"], hist, steps, a, b["season"])
        else:
            fc = baseline(b["best"], hist, pd.concat(steps, ignore_index=True), a, b["season"])
        return fc[[a.id, a.date, a.target]].rename(columns={a.target: "forecast"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "forecast"])
    ap.add_argument("--csv")
    ap.add_argument("--date", default="date")
    ap.add_argument("--target", default="y")
    ap.add_argument("--id", default=None, help="series id column (multiple series)")
    ap.add_argument("--exog", nargs="*", default=None, help="known-in-advance numeric columns (promo, holiday...)")
    ap.add_argument("--horizon", type=int, default=14)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--freq", default=None, help="pandas freq (D, W, M, h...); inferred if omitted")
    ap.add_argument("--season", type=int, default=None)
    ap.add_argument("--loss", default="mae", choices=["mae", "mse"])
    ap.add_argument("--time_budget_min", type=float, default=20)
    ap.add_argument("--steps", type=int, default=None)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)
    else:
        print(ForecastPredictor().forecast(a.steps).to_string(index=False))
