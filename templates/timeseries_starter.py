"""Leak-Free Time-Series Forecasting Starter (TimeSeriesSplit + Strictly Causal Features).

Never uses future information! All lag and rolling window features are shifted by >= horizon.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit


def add_causal_time_features(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    group_col: str | None = None,
    lags: List[int] = [1, 2, 3, 7, 14],
    windows: List[int] = [3, 7, 14],
    horizon: int = 1,
) -> pd.DataFrame:
    """Create strictly causal calendar, lag, and rolling features (zero future leakage)."""
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    sort_cols = [group_col, date_col] if group_col else [date_col]
    out = out.sort_values(sort_cols).reset_index(drop=True)

    # Calendar cyclical features
    dt = out[date_col].dt
    out["ts_dayofweek"] = dt.dayofweek
    out["ts_day"] = dt.day
    out["ts_month"] = dt.month
    out["ts_is_weekend"] = dt.dayofweek.isin([5, 6]).astype(int)
    out["ts_dow_sin"] = np.sin(2 * np.pi * dt.dayofweek / 7.0)
    out["ts_dow_cos"] = np.cos(2 * np.pi * dt.dayofweek / 7.0)
    out["ts_month_sin"] = np.sin(2 * np.pi * dt.month / 12.0)
    out["ts_month_cos"] = np.cos(2 * np.pi * dt.month / 12.0)

    grp = out.groupby(group_col)[target_col] if group_col else out[target_col]
    for lag in lags:
        shift_k = lag + horizon - 1
        out[f"lag_{lag}"] = grp.shift(shift_k)

    for w in windows:
        if group_col:
            out[f"roll_mean_{w}"] = grp.transform(lambda s: s.shift(horizon).rolling(w, min_periods=1).mean())
            out[f"roll_std_{w}"] = grp.transform(lambda s: s.shift(horizon).rolling(w, min_periods=2).std())
        else:
            shifted = out[target_col].shift(horizon)
            out[f"roll_mean_{w}"] = shifted.rolling(w, min_periods=1).mean()
            out[f"roll_std_{w}"] = shifted.rolling(w, min_periods=2).std()

    return out


def evaluate_timeseries_cv(
    df_feat: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    n_splits: int = 5,
) -> Tuple[dict, dict]:
    """Compare Ridge vs LightGBM using chronological TimeSeriesSplit."""
    clean = df_feat.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)
    X = clean[feature_cols].to_numpy(dtype=np.float32)
    y = clean[target_col].to_numpy(dtype=np.float64)

    tscv = TimeSeriesSplit(n_splits=n_splits)
    results = {}

    models = {"ridge": Ridge(alpha=1.0)}
    try:
        from lightgbm import LGBMRegressor
        models["lightgbm"] = LGBMRegressor(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1
        )
    except ImportError:
        pass

    for name, est in models.items():
        tr_rmses, va_rmses, va_r2s = [], [], []
        for tr, va in tscv.split(X):
            est.fit(X[tr], y[tr])
            tr_rmses.append(float(np.sqrt(mean_squared_error(y[tr], est.predict(X[tr])))))
            va_pred = est.predict(X[va])
            va_rmses.append(float(np.sqrt(mean_squared_error(y[va], va_pred))))
            va_r2s.append(float(r2_score(y[va], va_pred)))
        results[name] = {
            "train_rmse": round(float(np.mean(tr_rmses)), 4),
            "val_rmse": round(float(np.mean(va_rmses)), 4),
            "val_r2": round(float(np.mean(va_r2s)), 4),
        }
        print(f"[TimeSeries {name}] Train RMSE={results[name]['train_rmse']} | Val RMSE={results[name]['val_rmse']} | Val R2={results[name]['val_r2']}")
    return results, {"n_rows_evaluated": len(clean)}
