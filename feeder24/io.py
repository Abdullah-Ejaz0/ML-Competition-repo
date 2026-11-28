"""Load a FEEDER-24 folder (train layout or test layout) and turn it into clean hourly panels.

Data issues handled here (found in EDA, see MODEL_CARD.md):
  * meter `ts` is UTC -> converted to PKT (+5 h); rows are unsorted; ~2.3k exact duplicate rows.
  * 7 feeders (F04 F05 F13 F15 F24 F26 F33) logged kW instead of MW for months -> load > 50 is divided by 1000.
  * load == 0 / voltage == 0 means the feeder was off (shed or tripped); the first hours back carry pick-up load.
    Those hours do not show demand, so they are masked (NaN) in the "clean demand" panel.
  * shedding log uses dd/mm/yyyy, half-hour starts, and end 00:00 for intervals that cross midnight.
  * F40 was commissioned Feb 2026 and took load from F12 -> all load features are relative to the feeder's own
    last 7 days, so a re-arranged feeder is handled by the 7-day history rather than its long-run level.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

PKT_OFFSET = pd.Timedelta(hours=5)
KW_THRESHOLD = 50.0          # no feeder is anywhere near 50 MW; such readings are kW
POST_OUTAGE_MASK_H = 2       # hours after an outage still carrying pick-up load
WEATHER_COLS = ["temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct"]


def _read(folder: Path, name: str) -> pd.DataFrame | None:
    p = folder / name
    return pd.read_csv(p) if p.exists() else None


def load_static(data_root: Path):
    feeders = pd.read_csv(data_root / "feeders.csv").sort_values("feeder_id").reset_index(drop=True)
    cal = pd.read_csv(data_root / "calendar.csv")
    cal["date"] = pd.to_datetime(cal["date"]).dt.normalize()
    return feeders, cal.set_index("date")


FROZEN_MIN_RUN = 3          # >= 3 identical non-zero readings in a row = meter link dropped, value frozen
SPIKE_X_CAPACITY = 1.5      # readings above 1.5 x rated capacity are glitches


def clean_meters(m: pd.DataFrame, capacity: dict | None = None) -> pd.DataFrame:
    m = m.copy()
    m["ts"] = pd.to_datetime(m["ts"], format="mixed", errors="coerce") + PKT_OFFSET
    m = m.dropna(subset=["ts"])
    m["ts"] = m["ts"].dt.floor("h")
    m["load"] = pd.to_numeric(m["load"], errors="coerce")
    m["voltage_kv"] = pd.to_numeric(m["voltage_kv"], errors="coerce")
    big = m["load"] > KW_THRESHOLD
    m.loc[big, "load"] = m.loc[big, "load"] / 1000.0
    m.loc[m["load"] < 0, "load"] = np.nan
    keys = ["feeder_id", "ts"] + (["window_id"] if "window_id" in m else [])
    m = m.drop_duplicates(keys).sort_values(keys).reset_index(drop=True)
    # frozen meter: the link drops and the head-end repeats the last value (load AND voltage) for hours.
    # Keep the first reading of the run, mark the repeats missing (NOT zero: the feeder was on).
    gkeys = [k for k in keys if k != "ts"]
    prev = m.groupby(gkeys)["load"].shift(1)
    gap = m.groupby(gkeys)["ts"].diff() == pd.Timedelta(hours=1)
    same = (m["load"] == prev) & (m["load"] > 0) & gap
    run_id = (~same).cumsum()
    run_len = same.groupby(run_id).transform("sum") + 1
    frozen = same & (run_len >= FROZEN_MIN_RUN)
    m.loc[frozen, ["load", "voltage_kv"]] = np.nan
    if capacity:
        cap = m["feeder_id"].map(capacity)
        m.loc[m["load"] > SPIKE_X_CAPACITY * cap, ["load", "voltage_kv"]] = np.nan
    m.attrs["n_frozen"], m.attrs["n_spikes"] = int(frozen.sum()), int((m["load"].isna()).sum())
    return m


def _parse_times(date: pd.Series, t: pd.Series) -> pd.Series:
    d = pd.to_datetime(date, dayfirst=True, format="mixed", errors="coerce")
    return d + pd.to_timedelta(t.astype(str).str.strip() + ":00", errors="coerce")


def shedding_intervals(sh: pd.DataFrame) -> pd.DataFrame:
    sh = sh.copy()
    sh["s"] = _parse_times(sh["date"], sh["start_time"])
    sh["e"] = _parse_times(sh["date"], sh["end_time"])
    sh.loc[sh["e"] <= sh["s"], "e"] += pd.Timedelta(days=1)
    return sh.dropna(subset=["s", "e"])


def trip_intervals(tr: pd.DataFrame) -> pd.DataFrame:
    tr = tr.copy()
    tr["s"] = pd.to_datetime(tr["trip_time"], format="mixed", errors="coerce")
    tr["e"] = pd.to_datetime(tr["restored_time"], format="mixed", errors="coerce")
    tr.loc[tr["e"].isna() | (tr["e"] < tr["s"]), "e"] = tr["s"] + pd.Timedelta(hours=1)
    return tr.dropna(subset=["s"])


@dataclass
class Panel:
    """Hourly arrays indexed [day, hour, feeder] (or [day, block, feeder]) over a contiguous date range."""
    dates: pd.DatetimeIndex
    feeders: list
    raw: np.ndarray          # meter load in MW (NaN when missing)
    clean: np.ndarray        # demand estimate: NaN where the feeder was off or recovering
    volt: np.ndarray
    off: np.ndarray          # 1 if the hour overlapped a logged shed/trip or read zero
    trips: np.ndarray        # [day, block, feeder] count of unplanned trips starting in the block
    weather: np.ndarray      # [day, hour, var]
    wx_forecast: np.ndarray  # [day] 1 if the day's weather is a forecast
    extra: dict = field(default_factory=dict)


def _mark(arr: np.ndarray, iv: pd.DataFrame, start: pd.Timestamp, fidx: dict, post: int):
    """Mark hours overlapping [s, e) (+ `post` hours after) as 1 in arr[day*24+hour, feeder]."""
    n = arr.shape[0]
    s_h = ((iv["s"] - start) / pd.Timedelta(hours=1)).to_numpy()
    e_h = ((iv["e"] - start) / pd.Timedelta(hours=1)).to_numpy()
    f = iv["feeder_id"].map(fidx).to_numpy()
    for a, b, j in zip(s_h, e_h, f):
        if np.isnan(a) or np.isnan(b) or pd.isna(j):
            continue
        lo, hi = int(np.floor(a)), int(np.ceil(b)) + post
        lo, hi = max(lo, 0), min(hi, n)
        if lo < hi:
            arr[lo:hi, int(j)] = 1


def build_panel(meters, shed, trips, weather, feeders: list, start: pd.Timestamp, ndays: int) -> Panel:
    start = pd.Timestamp(start).normalize()
    dates = pd.date_range(start, periods=ndays, freq="D")
    hours = pd.date_range(start, periods=ndays * 24, freq="h")
    fidx = {f: i for i, f in enumerate(feeders)}
    nf = len(feeders)

    m = meters[meters["feeder_id"].isin(fidx)]
    raw = m.pivot_table(index="ts", columns="feeder_id", values="load", aggfunc="mean").reindex(index=hours, columns=feeders)
    volt = m.pivot_table(index="ts", columns="feeder_id", values="voltage_kv", aggfunc="mean").reindex(index=hours, columns=feeders)
    raw, volt = raw.to_numpy(float), volt.to_numpy(float)

    off_log = np.zeros((len(hours), nf), np.int8)
    contaminated = np.zeros((len(hours), nf), np.int8)
    if shed is not None and len(shed):
        iv = shedding_intervals(shed)
        _mark(off_log, iv, start, fidx, 0)
        _mark(contaminated, iv, start, fidx, POST_OUTAGE_MASK_H)
    trip_blocks = np.zeros((ndays, 4, nf), np.float32)
    if trips is not None and len(trips):
        iv = trip_intervals(trips)
        _mark(off_log, iv, start, fidx, 0)
        _mark(contaminated, iv, start, fidx, POST_OUTAGE_MASK_H)
        h = ((iv["s"] - start) / pd.Timedelta(hours=1)).to_numpy()
        f = iv["feeder_id"].map(fidx).to_numpy()
        for hh, j in zip(h, f):
            if np.isnan(hh) or pd.isna(j) or hh < 0 or hh >= len(hours):
                continue
            hh = int(hh)
            trip_blocks[hh // 24, (hh % 24) // 6, int(j)] += 1

    # zero readings = off even if nobody logged it; mask them and the recovery hours after
    zero = (raw == 0) | (volt == 0)
    zc = zero.astype(np.int8).copy()
    for k in range(1, POST_OUTAGE_MASK_H + 1):
        zc[k:] |= zero[:-k]
    clean = raw.copy()
    clean[(contaminated == 1) | (zc == 1)] = np.nan
    v = volt.copy()
    v[zero] = np.nan

    W = np.full((len(hours), len(WEATHER_COLS)), np.nan)
    fc = np.zeros(ndays, np.int8)
    if weather is not None and len(weather):
        w = weather.copy()
        w["ts"] = pd.to_datetime(w["ts_local"], format="mixed", errors="coerce").dt.floor("h")
        w = w.dropna(subset=["ts"]).drop_duplicates("ts", keep="last").set_index("ts")
        W = w[WEATHER_COLS].apply(pd.to_numeric, errors="coerce").reindex(hours)
        W = W.interpolate(limit_direction="both").to_numpy(float)
        if "source" in w:
            src = (w["source"].astype(str).str.lower() == "forecast").reindex(hours).fillna(False).to_numpy()
            fc = src.reshape(ndays, 24).any(axis=1).astype(np.int8)

    r = lambda a: a.reshape(ndays, 24, -1)
    return Panel(dates, list(feeders), r(raw), r(clean), r(v), r((off_log | zero).astype(np.int8)),
                 trip_blocks, r(W), fc)


def load_train(data_root: Path):
    data_root = Path(data_root)
    feeders, cal = load_static(data_root)
    tr = data_root / "train"
    m = clean_meters(pd.read_csv(tr / "meter_readings.csv"), dict(zip(feeders.feeder_id, feeders.capacity_mw)))
    start = m["ts"].min().normalize()
    ndays = (m["ts"].max().normalize() - start).days + 1
    panel = build_panel(m, _read(tr, "shedding_log.csv"), _read(tr, "trip_log.csv"), _read(tr, "weather.csv"),
                        feeders["feeder_id"].tolist(), start, ndays)
    labels = pd.read_csv(tr / "task_a_labels.csv")
    labels["date"] = pd.to_datetime(labels["date"]).dt.normalize()
    return feeders, cal, panel, labels


def load_test(test_dir: Path, data_root: Path):
    """Returns feeders, calendar, {window_id: (panel, target_date)}, task A rows, task B rows, station supply."""
    test_dir = Path(test_dir)
    feeders, cal = load_static(data_root)
    a_rows = pd.read_csv(test_dir / "task_a_rows.csv")
    b_rows = pd.read_csv(test_dir / "task_b_rows.csv")
    supply = _read(test_dir, "station_supply.csv")
    for df in (a_rows, b_rows) + ((supply,) if supply is not None else ()):
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    m = clean_meters(pd.read_csv(test_dir / "meter_readings.csv"), dict(zip(feeders.feeder_id, feeders.capacity_mw)))
    sh, tr, w = (_read(test_dir, n) for n in ("shedding_log.csv", "trip_log.csv", "weather.csv"))
    windows = {}
    for wid, target in b_rows.groupby("window_id")["date"].first().items():
        start = target - pd.Timedelta(days=7)
        sel = lambda df: None if df is None else df[df["window_id"] == wid]
        windows[wid] = (build_panel(sel(m), sel(sh), sel(tr), sel(w), feeders["feeder_id"].tolist(), start, 8), target)
    return feeders, cal, windows, a_rows, b_rows, supply
