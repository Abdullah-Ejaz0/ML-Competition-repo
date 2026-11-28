"""Tests for the FEEDER-24 package: replay rules, planner, end-to-end predict, meter cleaning."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from feeder24.io import clean_meters
from feeder24.planner import greedy_station, plan_station, replay_cost

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BUNDLE = ROOT / "artifacts" / "feeder24" / "bundle.joblib"
T = 24


def toy(avail=10.0):
    demand = np.ones((2, T))
    weight = np.array([1.0, 2.0])
    critical = np.array([0, 0])
    av = np.full(T, float(avail))
    return demand, av, weight, critical


def shed_at(n, rows):
    s = np.zeros((n, T), int)
    for j, hours in rows.items():
        s[j, list(hours)] = 1
    return s


# ------------------------------------------------------------------ replay_cost rules
def test_nothing_shed_no_overload_costs_zero():
    d, a, w, c = toy()
    assert replay_cost(np.zeros((2, T), int), d, a, w, c) == pytest.approx(0.0)


def test_rule1_unserved_cost():
    d, a, w, c = toy()
    assert replay_cost(shed_at(2, {0: [5]}), d, a, w, c) == pytest.approx(1.0)
    assert replay_cost(shed_at(2, {1: [5, 9]}), d, a, w, c) == pytest.approx(4.0)
    d2 = d.copy()
    d2[1, 5] = 2.5
    assert replay_cost(shed_at(2, {1: [5]}), d2, a, w, c) == pytest.approx(5.0)


def test_rule2_overload_charges_whole_station():
    d, a, w, c = toy()
    a[7] = 1.5  # both on -> 2 > 1.5
    det = replay_cost(np.zeros((2, T), int), d, a, w, c, detail=True)
    assert det["overload_hours"] == [7]
    assert det["total"] == pytest.approx(3.0)  # 1*1 + 1*2


def test_rule3_pickup_counts_toward_overload():
    d, a, w, c = toy()
    # one shed hour: back draw = 1.12 + 1 = 2.12
    a[1] = 2.1
    assert replay_cost(shed_at(2, {0: [0]}), d, a, w, c) == pytest.approx(1 + 3)
    a[1] = 2.13
    assert replay_cost(shed_at(2, {0: [0]}), d, a, w, c) == pytest.approx(1)
    det = replay_cost(shed_at(2, {0: [0]}), d, a, w, c, detail=True)
    assert det["drawn"][0, 1] == pytest.approx(1.12)
    assert det["drawn"][0, 2] == pytest.approx(1.0)


def test_rule3_pickup_capped_at_three_hours():
    d, a, w, c = toy()
    det = replay_cost(shed_at(2, {0: range(0, 5)}), d, a, w, c, detail=True)
    assert det["drawn"][0, 5] == pytest.approx(1.36)


def test_rule4_critical_shed_ignored_and_penalised():
    d, a, w, _ = toy()
    c = np.array([1, 0])
    det = replay_cost(shed_at(2, {0: [0, 1, 2, 3]}), d, a, w, c, detail=True)
    assert det["critical_pen"] == pytest.approx(120.0)
    assert det["unserved"] == 0 and det["run_pen"] == 0
    assert det["total"] == pytest.approx(120.0)
    # the critical feeder stays on: overload still happens if supply too low
    a[2] = 1.5
    assert replay_cost(shed_at(2, {0: [2]}), d, a, w, c) == pytest.approx(30 + 3)


def test_known_good_run_penalty():
    d, a, w, c = toy()
    assert replay_cost(shed_at(2, {0: range(0, 4)}), d, a, w, c) == pytest.approx(34.0)


def test_known_good_daily_penalty():
    d, a, w, c = toy()
    assert replay_cost(shed_at(2, {0: [0, 1, 3, 4, 6, 7, 9]}), d, a, w, c) == pytest.approx(22.0)


def test_known_good_pickup_overload():
    d, a, w, c = toy()
    a[3] = 2.3
    det = replay_cost(shed_at(2, {0: range(0, 3)}), d, a, w, c, detail=True)
    assert det["overload_hours"] == [3]
    assert det["total"] == pytest.approx(21.0)


# ------------------------------------------------------------------ planner
def random_case(seed, n=8):
    rng = np.random.default_rng(seed)
    base = rng.uniform(1.0, 5.0, n)
    shape = 1 + 0.3 * np.sin(np.linspace(0, 2 * np.pi, T))[None, :]
    demand = base[:, None] * shape * rng.uniform(0.9, 1.1, (n, T))
    avail = demand.sum(axis=0) * rng.uniform(0.8, 0.9, T)
    weight = rng.choice([1.0, 1.5, 2.0, 3.0], n)
    critical = np.zeros(n, int)
    critical[rng.choice(n, 2, replace=False)] = 1
    return demand, avail, weight, critical


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_plan_station_valid_and_beats_baselines(seed):
    d, a, w, c = random_case(seed)
    plan = plan_station(d, a, w, c, margin=0.0, buffer_mw=0.0, time_limit=1)
    assert plan.shape == d.shape
    assert set(np.unique(plan)) <= {0, 1}
    assert plan[c.astype(bool)].sum() == 0
    cost = replay_cost(plan, d, a, w, c)
    zero = replay_cost(np.zeros_like(plan), d, a, w, c)
    greedy = replay_cost(greedy_station(d, a, w, c, margin=0.0), d, a, w, c)
    assert cost <= zero + 1e-6
    assert cost <= greedy + 1e-6


# ------------------------------------------------------------------ end to end
@pytest.mark.skipif(not BUNDLE.exists(), reason="trained bundle missing")
def test_predict_end_to_end(tmp_path):
    from feeder24.pipeline import predict

    test_dir = tmp_path / "test"
    shutil.copytree(DATA / "test", test_dir)
    out = tmp_path / "out"
    predict(test_dir, out, data_root=DATA)

    a = pd.read_csv(out / "submission_a.csv")
    b = pd.read_csv(out / "submission_b.csv")
    c = pd.read_csv(out / "submission_c.csv")
    assert list(a.columns) == ["row_id", "trip_prob", "trip_flag"] and len(a) == 2400
    assert list(b.columns) == ["row_id", "demand_mw"] and len(b) == 14400
    assert list(c.columns) == ["row_id", "shed"] and len(c) == 14400
    for sub, name in ((a, "a"), (b, "b"), (c, "c")):
        sample = pd.read_csv(DATA / "test" / f"sample_submission_{name}.csv")
        assert sub["row_id"].tolist() == sample["row_id"].tolist()
        assert not sub.isna().any().any()
    assert a["trip_prob"].between(0, 1).all()
    assert set(a["trip_flag"].unique()) <= {0, 1}
    assert set(c["shed"].unique()) <= {0, 1}
    assert (b["demand_mw"] >= 0).all()

    rows = pd.read_csv(DATA / "test" / "task_b_rows.csv")
    feeders = pd.read_csv(DATA / "feeders.csv")
    crit = set(feeders.loc[feeders["critical"] == 1, "feeder_id"])
    m = c.merge(rows[["row_id", "feeder_id"]], on="row_id", how="left")
    assert m["feeder_id"].notna().all()
    assert m.loc[m["feeder_id"].isin(crit), "shed"].sum() == 0


# ------------------------------------------------------------------ io
def test_clean_meters():
    raw = pd.DataFrame({
        "window_id": [0, 0, 0, 0],
        "feeder_id": ["F01", "F01", "F02", "F01"],
        "ts": ["2026-07-01 00:00:00", "2026-07-01 20:00:00", "2026-07-01 03:00:00", "2026-07-01 00:00:00"],
        "load": [3.2, 4100.0, 2.5, 3.2],
        "voltage_kv": [11.0, 10.9, 11.1, 11.0],
    })
    out = clean_meters(raw)
    assert len(out) == 3  # exact duplicate dropped
    f1 = out[out.feeder_id == "F01"].set_index("ts")
    assert f1.loc[pd.Timestamp("2026-07-01 05:00:00"), "load"] == pytest.approx(3.2)
    assert f1.loc[pd.Timestamp("2026-07-02 01:00:00"), "load"] == pytest.approx(4.1)
    f2 = out[out.feeder_id == "F02"]
    assert f2["ts"].iloc[0] == pd.Timestamp("2026-07-01 08:00:00")
    assert (out["load"] <= 50).all()
