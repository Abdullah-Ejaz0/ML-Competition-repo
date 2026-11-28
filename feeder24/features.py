"""Features for one target day built ONLY from the 7 days before it + the target-day weather forecast.

The same function serves train (rolling over every day of the continuous panel) and test (day 7 of each window),
so the model never sees anything at train time that the control room would not have at 18:00 the evening before.
Load features are divided by the feeder's own 7-day level L, so re-arranged / re-metered feeders are handled by
their current week rather than their long-run history.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .io import WEATHER_COLS, Panel

warnings.filterwarnings("ignore", category=RuntimeWarning)  # nanmean of all-NaN slices -> handled below

CATS = {"residential": 0, "commercial": 1, "industrial": 2, "mixed": 3}
LOSS = {c: i for i, c in enumerate("ABCDE")}
T_IDX = WEATHER_COLS.index("temp_c")


def static_table(feeders: pd.DataFrame) -> pd.DataFrame:
    s = pd.DataFrame({
        "category": feeders["category"].map(CATS).fillna(-1).to_numpy(),
        "capacity_mw": feeders["capacity_mw"].to_numpy(float),
        "critical": feeders["critical"].to_numpy(int),
        "tx_age": feeders["transformer_age_years"].to_numpy(float),
        "loss_band": feeders["loss_band"].map(LOSS).fillna(-1).to_numpy(),
        "priority_weight": feeders["priority_weight"].to_numpy(float),
        "station": feeders["grid_station"].str.extract(r"(\d+)")[0].astype(float).to_numpy(),
        "feeder_num": feeders["feeder_id"].str.extract(r"(\d+)")[0].astype(float).to_numpy(),
    })
    return s


def _fill_profile(prof: np.ndarray, L: np.ndarray) -> np.ndarray:
    """prof [24, nf]; hours never seen clean in the week (shed every day at that hour) -> circular interpolation."""
    out = prof.copy()
    for j in range(out.shape[1]):
        col = out[:, j]
        ok = ~np.isnan(col)
        if ok.all():
            continue
        if ok.sum() == 0:
            out[:, j] = L[j]
            continue
        x = np.arange(24)
        out[:, j] = np.interp(x, np.concatenate([x[ok] - 24, x[ok], x[ok] + 24]), np.tile(col[ok], 3))
    return out


def day_features(panel: Panel, t: int, cal: pd.DataFrame, static: pd.DataFrame) -> pd.DataFrame:
    """Task B rows (24 * nf) for target day index t of the panel."""
    nf = len(panel.feeders)
    hist = panel.clean[t - 7:t]                                     # [7, 24, nf]
    cap = static["capacity_mw"].to_numpy()
    # level = mean of the hour-of-day profile (each hour weighted 1/24, so peak hours that were shed and masked
    # do not drag the level down); hours never clean in the week are interpolated around the 24 h ring
    L0 = np.nanmean(hist, axis=(0, 1))
    L0 = np.where(np.isnan(L0) | (L0 <= 0), 0.3 * cap, L0)
    prof = _fill_profile(np.nanmean(hist, axis=0), L0)             # [24, nf]
    L = np.nanmean(prof, axis=0)
    L = np.where(np.isnan(L) | (L <= 0), L0, L)
    H = hist / L                                                    # normalised history
    profn = prof / L
    # fill holes in history with the week profile so lags stay usable
    Hf = np.where(np.isnan(H), profn[None], H)

    W_t = panel.weather[t]                                          # [24, v]
    W_h = panel.weather[t - 7:t]                                    # [7, 24, v]
    temp_t, temp_h = W_t[:, T_IDX], W_h[:, :, T_IDX]
    temp_h_mean = np.nanmean(temp_h, axis=0)                        # [24]
    # within-week temperature sensitivity: anomaly of load vs anomaly of temperature
    x = (temp_h - temp_h_mean[None])[:, :, None]                    # [7, 24, 1]
    y = H - profn[None]
    msk = ~np.isnan(y)
    xx = np.where(msk, x, 0.0)
    slope = np.nansum(xx * np.where(msk, y, 0), axis=(0, 1)) / (np.sum(xx ** 2, axis=(0, 1)) + 1e-6)
    slope = np.clip(slope, -0.2, 0.2)
    dm = np.nanmean(Hf, axis=1)                                     # [7, nf] daily normalised means

    date = panel.dates[t]
    hol = lambda d: float(cal["is_holiday"].get(d, 0)) if d in cal.index else 0.0
    ram = lambda d: float(cal["ramadan"].get(d, 0)) if d in cal.index else 0.0

    hrs = np.repeat(np.arange(24), nf)
    fi = np.tile(np.arange(nf), 24)
    dtemp = (temp_t - temp_h_mean)[hrs]
    f = {
        "hour": hrs,
        "dow": np.full(24 * nf, date.dayofweek),
        "doy": np.full(24 * nf, date.dayofyear),
        "holiday": np.full(24 * nf, hol(date)),
        "holiday_prev": np.full(24 * nf, hol(date - pd.Timedelta(days=1))),
        "ramadan": np.full(24 * nf, ram(date)),
        "hist_holidays": np.full(24 * nf, sum(hol(date - pd.Timedelta(days=k)) for k in range(1, 8))),
        "L": L[fi],
        "L_cap": (L / cap)[fi],
        "prof": profn[hrs, fi],
        "prof_peak": np.nanmax(profn, axis=0)[fi],
        "prof_next": profn[(hrs + 1) % 24, fi],
        "prof_prev": profn[(hrs - 1) % 24, fi],
        "med7": np.nanmedian(H, axis=0)[hrs, fi],
        "std7": np.nanstd(H, axis=0)[hrs, fi],
        "min7": np.nanmin(Hf, axis=0)[hrs, fi],
        "max7": np.nanmax(Hf, axis=0)[hrs, fi],
        "n_clean": np.sum(~np.isnan(hist), axis=0)[hrs, fi],
        "dmean1": dm[-1][fi], "dmean2": dm[-2][fi],
        "dtrend": (dm[-3:].mean(axis=0) - dm[:4].mean(axis=0))[fi],
        "slope_t": slope[fi],
        "slope_adj": slope[fi] * dtemp,
        "dtemp": dtemp,
        "dtemp_day": np.full(24 * nf, np.nanmean(temp_t) - np.nanmean(temp_h)),
        "temp_max_t": np.full(24 * nf, np.nanmax(temp_t)),
        "temp_mean_t": np.full(24 * nf, np.nanmean(temp_t)),
        "fc_weather": np.full(24 * nf, float(panel.wx_forecast[t])),
        "off_hours7": panel.off[t - 7:t].sum(axis=(0, 1))[fi].astype(float),
    }
    for k in range(1, 8):
        f[f"lag{k}"] = Hf[7 - k][hrs, fi]
    for v, c in enumerate(WEATHER_COLS):
        f[c] = W_t[hrs, v]
    f["cdh"] = np.maximum(f["temp_c"] - 24, 0)
    f["temp_c_prev_h"] = W_t[(hrs - 1) % 24, T_IDX]
    for c in static.columns:
        f[c] = static[c].to_numpy()[fi]
    df = pd.DataFrame(f)
    df["date"] = date
    df["feeder_id"] = np.array(panel.feeders)[fi]
    df["y"] = (panel.clean[t] / L)[hrs, fi]        # NaN in test / masked hours
    # peer features within the same target day (same 7-day window, no leakage): the average shape of feeders of the
    # same category restores peaks that a feeder's own (heavily shed) week has flattened. CV: RMSE 0.2869 -> 0.2815
    # feeders with no meter data in the week (e.g. F40 before it was commissioned) carry a fake flat profile:
    # they are left out of the peer averages
    present = ~np.isnan(panel.raw[t - 7:t]).all(axis=(0, 1))
    pres = present[fi] if MASK_ABSENT else np.ones(len(df), bool)
    pp, pl = df["prof"].where(pres), df["lag1"].where(pres)
    for keys, a, b in ((["hour", "category"], "cat_prof", "cat_lag1"), (["hour", "station"], "st_prof", "st_lag1")):
        df[a] = pp.groupby([df[k] for k in keys]).transform("mean").fillna(df["prof"])
        df[b] = pl.groupby([df[k] for k in keys]).transform("mean").fillna(df["lag1"])
    df["prof_vs_cat"] = df["prof"] - df["cat_prof"]
    df["lag1_diff_prof"] = df["lag1"] - df["prof"]
    df["lag7_is_imp"] = (np.abs(df["lag7"] - df["prof"]) < 1e-6).astype(float)
    # same day-type profile: working days vs Sundays / holidays inside the 7-day window
    hist_dates = [date - pd.Timedelta(days=k) for k in range(7, 0, -1)]
    dtype_h = np.array([(d.dayofweek == 6) or hol(d) > 0 for d in hist_dates])
    same = dtype_h == ((date.dayofweek == 6) or hol(date) > 0)
    dprof = np.nanmean(Hf[same], axis=0) if same.any() else profn
    df["daytype_prof"] = dprof[hrs, fi]
    return df


MASK_ABSENT = True
B_PEER = ["cat_prof", "cat_lag1", "prof_vs_cat", "lag1_diff_prof", "lag7_is_imp"]
B_EXTRA = ["st_prof", "st_lag1", "daytype_prof"]
A_STATION = ["st_pred_blk_cap", "st_trips7_blk", "st_v_min7", "complaints_cap"]
A_PHYS = ["storm_b", "heat_load_b", "age_load_b", "ramp_b", "hours_pred_over85", "v_std7", "v_drop", "trips_decay",
          "st_complaints"]


B_META = ["date", "feeder_id", "y", "L"]


def b_feature_cols(df: pd.DataFrame, use_feeder_id: bool) -> list:
    drop = set(B_META) - {"L"}
    cols = [c for c in df.columns if c not in drop]
    if not use_feeder_id:
        cols = [c for c in cols if c != "feeder_num"]
    return cols


def block_features(panel: Panel, t: int, cal: pd.DataFrame, static: pd.DataFrame,
                   pred_mw: np.ndarray, complaints: np.ndarray) -> pd.DataFrame:
    """Task A rows (4 * nf) for target day t. pred_mw [24, nf] = Task B forecast (out-of-fold in training)."""
    nf = len(panel.feeders)
    cap = static["capacity_mw"].to_numpy()
    blk = np.repeat(np.arange(4), nf)
    fi = np.tile(np.arange(nf), 4)
    tr = panel.trips[t - 7:t]                                       # [7, 4, nf]
    any_trip_day = tr.sum(axis=1) > 0                               # [7, nf]
    since = np.full(nf, 8.0)
    for k in range(1, 8):
        since = np.where((since == 8) & any_trip_day[7 - k], k, since)
    v = panel.volt[t - 7:t]                                         # [7, 24, nf]
    raw = panel.raw[t - 7:t]
    pb = pred_mw.reshape(4, 6, nf)
    vb = v.reshape(7, 4, 6, nf)
    rb = raw.reshape(7, 4, 6, nf)
    offb = panel.off[t - 7:t].reshape(7, 4, 6, nf)
    W = panel.weather[t].reshape(4, 6, -1)
    Wh = panel.weather[t - 7:t, :, T_IDX]
    # impedance proxy: how much voltage drops per MW of load in the week
    lv = raw.reshape(-1, nf)
    vv = v.reshape(-1, nf)
    ok = ~np.isnan(lv) & ~np.isnan(vv) & (lv > 0)
    lm = np.nanmean(np.where(ok, lv, np.nan), axis=0)
    vm = np.nanmean(np.where(ok, vv, np.nan), axis=0)
    cov = np.nansum(np.where(ok, (lv - lm) * (vv - vm), 0), axis=0)
    var = np.nansum(np.where(ok, (lv - lm) ** 2, 0), axis=0) + 1e-6
    date = panel.dates[t]
    f = {
        "block": blk,
        "dow": np.full(4 * nf, date.dayofweek),
        "doy": np.full(4 * nf, date.dayofyear),
        "holiday": np.full(4 * nf, float(cal["is_holiday"].get(date, 0)) if date in cal.index else 0.0),
        "ramadan": np.full(4 * nf, float(cal["ramadan"].get(date, 0)) if date in cal.index else 0.0),
        "complaints": complaints[fi].astype(float),
        "trips7": tr.sum(axis=(0, 1))[fi],
        "trips1": tr[-1].sum(axis=0)[fi],
        "trips7_blk": tr[:, :, :].sum(axis=0)[blk, fi],
        "trip_prev_blk3": tr[-1, 3][fi],
        "days_since_trip": since[fi],
        "pred_blk_mean": pb.mean(axis=1)[blk, fi],
        "pred_blk_max": pb.max(axis=1)[blk, fi],
        "pred_blk_cap": (pb.max(axis=1) / cap)[blk, fi],
        "pred_day_cap": (pred_mw.max(axis=0) / cap)[fi],
        "raw_max_cap7": (np.nanmax(raw, axis=(0, 1)) / cap)[fi],
        "raw_blk_max_cap7": (np.nanmax(rb, axis=(0, 2)) / cap)[blk, fi],
        "hours_over80": np.nansum(raw > 0.8 * cap, axis=(0, 1))[fi].astype(float),
        "v_min7": np.nanmin(v, axis=(0, 1))[fi],
        "v_mean7": np.nanmean(v, axis=(0, 1))[fi],
        "v_blk_mean7": np.nanmean(vb, axis=(0, 2))[blk, fi],
        "v_blk_min7": np.nanmin(vb, axis=(0, 2))[blk, fi],
        "v_low_hours": np.nansum(v < 10.5, axis=(0, 1))[fi].astype(float),
        "v_last_day": np.nanmean(v[-1], axis=0)[fi],
        "dvdl": (cov / var)[fi],
        "off_hours7": panel.off[t - 7:t].sum(axis=(0, 1))[fi].astype(float),
        "off_blk7": offb.sum(axis=(0, 2))[blk, fi].astype(float),
        "temp_max_b": np.nanmax(W[:, :, T_IDX], axis=1)[blk],
        "temp_mean_b": np.nanmean(W[:, :, T_IDX], axis=1)[blk],
        "dtemp_b": (np.nanmean(W[:, :, T_IDX], axis=1) - np.nanmean(Wh.reshape(7, 4, 6), axis=(0, 2)))[blk],
        "hum_b": np.nanmean(W[:, :, WEATHER_COLS.index("humidity")], axis=1)[blk],
        "wind_max_b": np.nanmax(W[:, :, WEATHER_COLS.index("wind_kmh")], axis=1)[blk],
        "rain_b": np.nansum(W[:, :, WEATHER_COLS.index("rain_mm")], axis=1)[blk],
        "cloud_b": np.nanmean(W[:, :, WEATHER_COLS.index("cloud_pct")], axis=1)[blk],
        "rain_day": np.full(4 * nf, np.nansum(panel.weather[t, :, WEATHER_COLS.index("rain_mm")])),
        "wind_max_day": np.full(4 * nf, np.nanmax(panel.weather[t, :, WEATHER_COLS.index("wind_kmh")])),
        "fc_weather": np.full(4 * nf, float(panel.wx_forecast[t])),
    }
    for c in static.columns:
        f[c] = static[c].to_numpy()[fi]
    df = pd.DataFrame(f)
    # interactions shallow trees cannot build on their own
    df["storm_b"] = df["wind_max_b"] * np.log1p(df["rain_b"])
    df["heat_load_b"] = df["temp_max_b"] * df["pred_blk_cap"]
    df["age_load_b"] = df["tx_age"] * df["pred_blk_cap"]
    df["ramp_b"] = (np.max(np.diff(pb, axis=1), axis=1) / cap)[blk, fi]
    df["hours_pred_over85"] = (pb > 0.85 * cap).sum(axis=1)[blk, fi].astype(float)
    df["v_std7"] = np.nanstd(v, axis=(0, 1))[fi]
    df["v_drop"] = df["v_last_day"] - df["v_mean7"]
    decay = 0.7 ** np.arange(7, 0, -1)
    df["trips_decay"] = (tr.sum(axis=1) * decay[:, None]).sum(axis=0)[fi]
    # same-station context in the same block: a stressed substation trips feeders together
    present = ~np.isnan(raw).all(axis=(0, 1))
    pres = present[fi] if MASK_ABSENT else np.ones(len(df), bool)
    g = df.groupby(["station", "block"])
    df["st_complaints"] = g["complaints"].transform("sum")
    df["st_pred_blk_cap"] = df["pred_blk_cap"].where(pres).groupby([df["station"], df["block"]]).transform("mean").fillna(df["pred_blk_cap"])
    df["st_trips7_blk"] = g["trips7_blk"].transform("sum")
    df["st_v_min7"] = g["v_min7"].transform("min")
    df["complaints_cap"] = df["complaints"] / df["capacity_mw"]
    df["date"] = date
    df["feeder_id"] = np.array(panel.feeders)[fi]
    return df


A_META = ["date", "feeder_id", "trip"]
