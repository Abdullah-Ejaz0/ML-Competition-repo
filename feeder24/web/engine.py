"""Control-room engine: runs the trained models automatically, raises alerts, checks system health,
answers what-if questions and natural-language queries. The web server (server.py) is a thin layer on top.

Fully automatic: a watcher thread polls the input folder; whenever its files change, the whole pipeline
re-runs (forecast -> trip risk -> shedding plan -> alerts -> health checks -> reports). Nothing is typed in.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..pipeline import ART, ROOT, plan_day, predict
from ..planner import DAILY_LIMIT, RUN_LIMIT, replay_cost

DB_PATH = ART / "control_room.sqlite"
OUT_DIR = ROOT / "outputs"          # one folder: the website writes the latest submissions here
TRIP_HIGH, TRIP_CRIT = 0.35, 0.60
SHORT_WARN, SHORT_CRIT = 0.10, 0.25


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _aid(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:12]


def folder_signature(folder: Path) -> str:
    if not folder.exists():
        return ""
    return "|".join(f"{f.name}:{f.stat().st_mtime_ns}:{f.stat().st_size}" for f in sorted(folder.glob("*.csv")))


def resolve_input(inbox: Path) -> Path | None:
    """The inbox can itself be a test-layout folder, or contain several; the newest complete one is used."""
    if (inbox / "task_b_rows.csv").exists():
        return inbox
    subs = [p for p in inbox.glob("*") if p.is_dir() and (p / "task_b_rows.csv").exists()]
    return max(subs, key=lambda p: p.stat().st_mtime) if subs else None


# ------------------------------------------------------------------------------------------- data quality
def data_quality(folder: Path, feeders: pd.DataFrame) -> pd.DataFrame:
    """Per window x feeder count of the raw-data problems the cleaning step fixed (or ignored)."""
    m = pd.read_csv(folder / "meter_readings.csv")
    cap = dict(zip(feeders.feeder_id, feeders.capacity_mw))
    if "window_id" not in m:
        m["window_id"] = 0
    m["ts"] = pd.to_datetime(m["ts"], format="mixed", errors="coerce")
    keys = ["window_id", "feeder_id", "ts"]
    m["dup"] = m.duplicated(keys).astype(int)
    dups = m.groupby(["window_id", "feeder_id"])["dup"].sum().rename("duplicates")
    m = m[m["dup"] == 0].sort_values(keys).copy()
    kw = m["load"] > 50
    m.loc[kw, "load"] = m.loc[kw, "load"] / 1000
    g = m.groupby(["window_id", "feeder_id"])
    same = (m["load"] == g["load"].shift(1)) & (m["load"] > 0) & (g["ts"].diff() == pd.Timedelta(hours=1))
    run = same.groupby((~same).cumsum()).transform("sum") + 1
    m["frozen"] = (same & (run >= 3)).astype(int)
    m["kw"] = kw.astype(int)
    m["spike"] = (m["load"] > 1.5 * m["feeder_id"].map(cap)).astype(int)
    m["zero"] = (m["load"] == 0).astype(int)
    q = m.groupby(["window_id", "feeder_id"]).agg(readings=("load", "size"), kw=("kw", "sum"), frozen=("frozen", "sum"),
                                                  spike=("spike", "sum"), zero=("zero", "sum"))
    q = q.join(dups).reset_index()
    q["duplicates"] = q["duplicates"].fillna(0).astype(int)
    q["missing"] = (168 - q["readings"]).clip(lower=0)
    return q


# ------------------------------------------------------------------------------------------- drift
def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) < 20 or len(cur) < 20:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref) + 1e-4
    c = np.histogram(cur, edges)[0] / len(cur) + 1e-4
    return float(np.sum((c - r) * np.log(c / r)))


class Engine:
    def __init__(self, inbox: Path, poll_sec: float = 15.0):
        self.inbox = Path(inbox)
        self.poll_sec = poll_sec
        self.lock = threading.RLock()
        self.R = None
        self.folder = None
        self.signature = ""
        self.status = {"state": "starting", "message": "Loading models", "last_run": None, "runtime_sec": None}
        self.dq = None
        self.health = None
        self.alerts = []
        self.reports = []
        self.metrics = json.loads((ART / "metrics.json").read_text()) if (ART / "metrics.json").exists() else {}
        self.diag = joblib.load(ART / "diagnostics.joblib") if (ART / "diagnostics.joblib").exists() else None
        self.bundle = joblib.load(ART / "bundle.joblib")
        self._init_db()
        self._ref = self._reference()
        self._stop = threading.Event()

    # ---------------------------------------------------------------- persistence
    def _db(self):
        con = sqlite3.connect(DB_PATH, check_same_thread=False)
        con.row_factory = sqlite3.Row
        return con

    def _init_db(self):
        with self._db() as con:
            con.execute("create table if not exists alert_state(id text primary key, status text, note text, updated text)")
            con.execute("create table if not exists runs(ts text, folder text, ok int, runtime real, rows_a int, rows_b int,"
                        " open_alerts int, health text, message text)")

    def run_history(self, n=30):
        with self._db() as con:
            rows = con.execute("select * from runs order by ts desc limit ?", (n,)).fetchall()
        return [dict(r) for r in rows][::-1]

    def set_alert(self, aid: str, status: str, note: str = ""):
        with self._db() as con:
            con.execute("insert into alert_state values(?,?,?,?) on conflict(id) do update set status=excluded.status,"
                        " note=excluded.note, updated=excluded.updated", (aid, status, note, _now()))
        with self.lock:
            for a in self.alerts:
                if a["id"] == aid:
                    a["status"], a["note"], a["updated"] = status, note, _now()

    # ---------------------------------------------------------------- reference distributions for drift
    def _reference(self):
        ref = {}
        if self.diag is not None:
            b = self.diag["b"]
            warm = b["date"].dt.month.isin([6, 7, 8, 9, 10])
            ref["demand"] = b.loc[warm, "pred_mw"].to_numpy()
            ref["trip_prob"] = self.diag["a"]["p"].to_numpy()
        w = ROOT / "data" / "train" / "weather.csv"
        if w.exists():
            wd = pd.read_csv(w)
            wd["ts"] = pd.to_datetime(wd["ts_local"], errors="coerce")
            ref["temp"] = wd.loc[wd["ts"].dt.month.isin([7, 8, 9, 10]), "temp_c"].to_numpy()
            ref["humidity"] = wd.loc[wd["ts"].dt.month.isin([7, 8, 9, 10]), "humidity"].to_numpy()
        return ref

    # ---------------------------------------------------------------- automation
    def start(self):
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self._stop.is_set():
            try:
                folder = resolve_input(self.inbox)
                if folder is None:
                    self.status.update(state="waiting", message=f"No input folder found in {self.inbox}")
                else:
                    sig = folder_signature(folder)
                    if sig != self.signature or folder != self.folder:
                        self.run(folder, sig)
            except Exception as e:  # never let the watcher die
                self.status.update(state="error", message=f"{type(e).__name__}: {e}")
                traceback.print_exc()
            self._stop.wait(self.poll_sec)

    def run(self, folder: Path, sig: str | None = None):
        t0 = time.time()
        self.status.update(state="running", message=f"New data in {folder.name}: running forecast, trip risk and shedding plan")
        try:
            R = predict(folder, out_dir=str(OUT_DIR), data_root=str(ROOT / "data"), bundle=self.bundle, write=True)
            dq = data_quality(folder, R["feeders"])
            with self.lock:
                self.R, self.folder, self.dq = R, folder, dq
                self.signature = sig or folder_signature(folder)
            health = self.check_health(time.time() - t0)
            alerts = self.build_alerts()
            with self.lock:
                self.health, self.alerts = health, alerts
            from .reports import generate_all
            reps = generate_all(self)
            with self.lock:
                self.reports = reps
            rt = time.time() - t0
            self.status.update(state="ready", message=f"Up to date with {folder.name}", last_run=_now(), runtime_sec=round(rt, 1))
            with self._db() as con:
                con.execute("insert into runs values(?,?,?,?,?,?,?,?,?)",
                            (_now(), str(folder), 1, rt, len(R["sub_a"]), len(R["sub_b"]),
                             sum(a["status"] == "open" for a in alerts), health["overall"], "ok"))
        except Exception as e:
            self.status.update(state="error", message=f"Run failed: {type(e).__name__}: {e}", last_run=_now())
            with self._db() as con:
                con.execute("insert into runs values(?,?,?,?,?,?,?,?,?)",
                            (_now(), str(folder), 0, time.time() - t0, 0, 0, 0, "fail", str(e)[:300]))
            traceback.print_exc()

    # ---------------------------------------------------------------- views of the results
    def days(self):
        R = self.R
        return [{"window": int(w), "date": d.strftime("%Y-%m-%d"), "label": d.strftime("%a %d %b %Y")}
                for w, d in sorted(R["windows"].items(), key=lambda x: x[1])]

    def stations(self):
        return sorted(self.R["feeders"]["grid_station"].unique())

    def station_view(self, wid: int, s: str) -> dict:
        R = self.R
        d = R["detail"][(wid, s)]
        fd = R["feeders"].set_index("feeder_id")
        fids = d["feeders"]
        A = R["A"]
        A = A[(A.window_id == wid) & A.feeder_id.isin(fids)].pivot(index="feeder_id", columns="block", values="trip_prob").reindex(fids)
        exp = d["expected"]
        plan = d["plan"]
        planned_load = exp["drawn"].sum(axis=0)
        return {
            "station": s, "window": wid, "feeders": fids,
            "critical": [int(fd.loc[f, "critical"]) for f in fids],
            "category": [fd.loc[f, "category"] for f in fids],
            "priority": [float(fd.loc[f, "priority_weight"]) for f in fids],
            "forecast": np.round(d["forecast"], 3).tolist(),
            "drawn": np.round(exp["drawn"], 3).tolist(),
            "supply": np.round(d["avail"], 2).tolist(),
            "plan": plan.astype(int).tolist(),
            "trip": np.round(A.to_numpy(), 4).tolist(),
            "cost": round(float(exp["total"]), 1), "cost_nothing": round(float(d["zero"]), 1),
            "overload_hours": exp["overload_hours"],
            "peak_forecast": round(float(d["forecast"].sum(axis=0).max()), 2),
            "short_hours": int((d["forecast"].sum(axis=0) > d["avail"]).sum()),
            "planned_peak": round(float(planned_load.max()), 2),
            "headroom_min": round(float((d["avail"] - planned_load).min()), 2),
        }

    def day_view(self, wid: int) -> dict:
        R = self.R
        st = self.stations()
        stations = [self.station_view(wid, s) for s in st]
        A = R["A"][R["A"].window_id == wid]
        fd = R["feeders"]
        heat = A.pivot(index="feeder_id", columns="block", values="trip_prob").reindex(fd.feeder_id)
        B = R["B"][R["B"].window_id == wid].pivot(index="feeder_id", columns="hour", values="demand_mw").reindex(fd.feeder_id)
        total_short = sum(s["short_hours"] for s in stations)
        shed_hours = sum(int(np.sum(s["plan"])) for s in stations)
        dq = self.dq[self.dq.window_id == wid] if self.dq is not None else None
        return {
            "window": wid, "date": R["windows"][wid].strftime("%Y-%m-%d"),
            "stations": stations,
            "feeders": fd.feeder_id.tolist(), "feeder_station": fd.grid_station.tolist(),
            "trip_heat": np.round(heat.to_numpy(), 4).tolist(),
            "demand_heat": np.round(B.to_numpy(), 3).tolist(),
            "threshold": R["threshold"],
            "kpi": {
                "peak_demand": round(float(B.sum(axis=0).max()), 1),
                "energy_mwh": round(float(B.to_numpy().sum()), 0),
                "flagged_blocks": int((A.trip_prob >= R["threshold"]).sum()),
                "high_risk_feeders": int((A.groupby("feeder_id").trip_prob.max() >= TRIP_HIGH).sum()),
                "short_hours": total_short, "shed_hours": shed_hours,
                "plan_cost": round(sum(s["cost"] for s in stations), 0),
                "cost_nothing": round(sum(s["cost_nothing"] for s in stations), 0),
                "overload_hours": sum(len(s["overload_hours"]) for s in stations),
                "meter_issues": int(((dq.frozen + dq.kw + dq.spike) > 0).sum()) if dq is not None else 0,
            },
            "data_quality": dq.to_dict("records") if dq is not None else [],
        }

    # ---------------------------------------------------------------- alerts
    def build_alerts(self) -> list:
        R = self.R
        out = []
        fd = R["feeders"].set_index("feeder_id")
        blk = ["00:00-06:00", "06:00-12:00", "12:00-18:00", "18:00-24:00"]
        for wid, date in R["windows"].items():
            ds = date.strftime("%Y-%m-%d")
            A = R["A"][R["A"].window_id == wid]
            for f, g in A.groupby("feeder_id"):
                i = g.trip_prob.idxmax()
                p = float(g.loc[i, "trip_prob"])
                if p >= TRIP_HIGH:
                    sev = "critical" if p >= TRIP_CRIT else "warning"
                    out.append(dict(id=_aid("trip", wid, f), severity=sev, category="Trip risk", window=int(wid), date=ds,
                                    station=fd.loc[f, "grid_station"], entity=f,
                                    title=f"{f} likely to trip {blk[int(g.loc[i, 'block'])]}",
                                    detail=f"Trip probability {p:.0%} in the {blk[int(g.loc[i, 'block'])]} block "
                                           f"({fd.loc[f, 'category']}, transformer {int(fd.loc[f, 'transformer_age_years'])} years). "
                                           "Have a crew on standby and check loading before the block starts.",
                                    value=round(p, 3)))
            for s in self.stations():
                d = R["detail"][(wid, s)]
                fc = d["forecast"].sum(axis=0)
                short = (fc - d["avail"]) / np.maximum(fc, 1e-6)
                worst = float(short.max())
                if worst >= SHORT_WARN:
                    hrs = np.where(short > 0)[0]
                    sev = "critical" if worst >= SHORT_CRIT else "warning"
                    out.append(dict(id=_aid("short", wid, s), severity=sev, category="Supply shortage", window=int(wid), date=ds,
                                    station=s, entity=s, title=f"{s} short of supply for {len(hrs)} h",
                                    detail=f"Forecast demand exceeds available supply by up to {worst:.0%} "
                                           f"({float((fc - d['avail']).max()):.1f} MW) between {hrs.min():02d}:00 and {hrs.max() + 1:02d}:00. "
                                           "The shedding plan covers the gap.", value=round(worst, 3)))
                ov = d["expected"]["overload_hours"]
                if ov:
                    out.append(dict(id=_aid("overload", wid, s), severity="critical", category="Station overload", window=int(wid),
                                    date=ds, station=s, entity=s, title=f"{s} breaker may open at {', '.join(f'{h:02d}:00' for h in ov)}",
                                    detail="Even after shedding every non-critical feeder the forecast exceeds supply in these hours. "
                                           "Ask the grid for more power or prepare for a station outage.", value=len(ov)))
                plan = d["plan"]
                crit = np.array([fd.loc[f, "critical"] for f in d["feeders"]], bool)
                for j, f in enumerate(d["feeders"]):
                    row = plan[j]
                    run = best = 0
                    for v in row:
                        run = run + 1 if v else 0
                        best = max(best, run)
                    issues = []
                    if row.sum() > DAILY_LIMIT:
                        issues.append(f"{int(row.sum())} h off (limit {DAILY_LIMIT})")
                    if best > RUN_LIMIT:
                        issues.append(f"{best} h in a row (limit {RUN_LIMIT})")
                    if crit[j] and row.sum():
                        issues.append("critical feeder in plan")
                    if issues:
                        out.append(dict(id=_aid("plan", wid, f), severity="warning", category="Plan rule", window=int(wid), date=ds,
                                        station=s, entity=f, title=f"{f} plan breaks a switching rule",
                                        detail="; ".join(issues) + ". The planner judged the penalty cheaper than a breaker trip.",
                                        value=len(issues)))
            if self.dq is not None:
                q = self.dq[self.dq.window_id == wid]
                for r in q.itertuples():
                    parts = []
                    if r.frozen >= 6:
                        parts.append(f"meter froze for {r.frozen} h")
                    if r.kw > 0:
                        parts.append(f"{r.kw} readings in kW instead of MW")
                    if r.spike > 0:
                        parts.append(f"{r.spike} impossible spikes")
                    if r.missing >= 12:
                        parts.append(f"{r.missing} h missing")
                    if parts:
                        out.append(dict(id=_aid("meter", wid, r.feeder_id), severity="info", category="Meter data", window=int(wid),
                                        date=ds, station=fd.loc[r.feeder_id, "grid_station"], entity=r.feeder_id,
                                        title=f"{r.feeder_id} meter readings need attention",
                                        detail=", ".join(parts).capitalize() + " in the last 7 days. These readings were corrected or ignored "
                                               "automatically; ask the meter team to check the device.", value=int(r.frozen + r.kw + r.spike)))
        if self.health:
            for c in self.health["checks"]:
                if c["status"] in ("warn", "fail"):
                    out.append(dict(id=_aid("system", c["area"], c["name"]), severity="critical" if c["status"] == "fail" else "warning",
                                    category="System health", window=None, date=None, station=None, entity=c["area"],
                                    title=c["name"], detail=c["detail"], value=None))
        with self._db() as con:
            st = {r["id"]: dict(r) for r in con.execute("select * from alert_state").fetchall()}
        rank = {"critical": 0, "warning": 1, "info": 2}
        for a in out:
            s = st.get(a["id"])
            a["status"] = s["status"] if s else "open"
            a["note"] = s["note"] if s else ""
            a["updated"] = s["updated"] if s else None
        out.sort(key=lambda a: (a["status"] != "open", rank[a["severity"]], a["date"] or "", a["title"]))
        return out

    # ---------------------------------------------------------------- governance / health
    def check_health(self, runtime: float) -> dict:
        R, m, checks = self.R, self.metrics, []

        def add(area, name, status, detail, value=None):
            checks.append(dict(area=area, name=name, status=status, detail=detail, value=value))

        # model
        b, a, c = m.get("b_cv", {}), m.get("a_cv", {}), m.get("c_backtest", {})
        base = m.get("b_baseline_7d_profile", {}).get("rmse", np.nan)
        add("Model", "Demand model beats the 7-day baseline", "pass" if b.get("rmse", 9) < 0.7 * base else "warn",
            f"Cross-validated RMSE {b.get('rmse', np.nan):.3f} MW against {base:.3f} MW for the baseline.", b.get("rmse"))
        add("Model", "Trip model ranks risk well", "pass" if a.get("auc", 0) >= 0.7 else "warn",
            f"Cross-validated AUC {a.get('auc', np.nan):.3f}; trip-rate baseline {a.get('auc_feeder_block_rate_baseline', np.nan):.3f}.", a.get("auc"))
        fit = m.get("fit_check", {})
        if fit.get("b_forward_rmse"):
            gap = fit["b_forward_rmse"] / fit["b_cv_rmse"]
            add("Model", "Forecast holds up on unseen months", "pass" if gap < 1.3 else "warn",
                f"Forward-test RMSE {fit['b_forward_rmse']:.3f} MW vs cross-validated {fit['b_cv_rmse']:.3f} MW "
                f"({gap:.2f}x).", round(gap, 2))
        add("Model", "Shedding plan beats doing nothing", "pass" if c.get("mean_cost", 1e9) < 0.5 * c.get("shed_nothing_cost", 0) else "warn",
            f"Backtest cost {c.get('mean_cost', np.nan):.0f} per station-day vs {c.get('shed_nothing_cost', np.nan):.0f} when shedding nothing.")
        age_days = (time.time() - (ART / "bundle.joblib").stat().st_mtime) / 86400
        add("Model", "Model is recent", "pass" if age_days < 30 else "warn",
            f"Trained {age_days:.1f} days ago ({m.get('model_size_mb', '?')} MB).", round(age_days, 1))
        # data
        dq = self.dq
        n_read = int(dq.readings.sum())
        frozen_rate = dq.frozen.sum() / max(n_read, 1)
        add("Data", "Meter readings complete", "pass" if dq.missing.sum() / (168 * len(dq)) < 0.03 else "warn",
            f"{int(dq.missing.sum())} missing feeder-hours out of {168 * len(dq)}.", int(dq.missing.sum()))
        add("Data", "Frozen meters under control", "pass" if frozen_rate < 0.03 else "warn",
            f"{int(dq.frozen.sum())} frozen readings ({frozen_rate:.1%}) were detected and ignored.", round(frozen_rate, 4))
        add("Data", "Units consistent", "pass" if dq.kw.sum() == 0 else "warn",
            f"{int(dq.kw.sum())} readings arrived in kW and were converted to MW.", int(dq.kw.sum()))
        add("Data", "Supply schedule present for every station", "pass" if all(np.isfinite(d["avail"]).all() for d in R["detail"].values()) else "fail",
            "Available power is known for every station and hour.")
        # drift
        ref = self._ref
        cur_temp = []
        tw = pd.read_csv(self.folder / "weather.csv")
        if "source" in tw:
            cur_temp = tw.loc[tw["source"].astype(str).str.lower() == "forecast"]
        drift = {}
        if "temp" in ref and len(cur_temp):
            drift["Target-day temperature"] = psi(ref["temp"], cur_temp["temp_c"])
            drift["Target-day humidity"] = psi(ref["humidity"], cur_temp["humidity"])
        if "demand" in ref:
            drift["Forecast demand"] = psi(ref["demand"], R["B"]["demand_mw"])
        if "trip_prob" in ref:
            drift["Trip probability"] = psi(ref["trip_prob"], R["A"]["trip_prob"])
        for k, v in drift.items():
            st = "pass" if not np.isfinite(v) or v < 0.1 else ("warn" if v < 0.25 else "fail")
            add("Drift", f"{k} matches training", st,
                f"Population stability index {v:.3f} (below 0.10 is stable, above 0.25 needs retraining).", round(v, 3))
        # predictions
        B, A = R["sub_b"], R["sub_a"]
        cap = R["feeders"].set_index("feeder_id")["capacity_mw"]
        over = (R["B"]["demand_mw"] > 1.5 * R["B"]["feeder_id"].map(cap)).sum()
        add("Predictions", "Every row has a prediction", "pass" if B.demand_mw.notna().all() and A.trip_prob.notna().all() else "fail",
            f"{len(A)} trip-risk rows and {len(B)} demand rows, no gaps.")
        add("Predictions", "Forecasts within physical limits", "pass" if over == 0 and (B.demand_mw >= 0).all() else "warn",
            f"{int(over)} hourly forecasts exceed 1.5x feeder capacity.")
        add("Predictions", "Probabilities valid", "pass" if A.trip_prob.between(0, 1).all() else "fail",
            f"Trip probabilities range {A.trip_prob.min():.3f} to {A.trip_prob.max():.3f}.")
        crit_shed = sum(int(np.sum(np.asarray(d["plan"])[R["feeders"].set_index("feeder_id").loc[d["feeders"], "critical"].to_numpy() == 1]))
                        for d in R["detail"].values())
        add("Predictions", "No critical feeder switched off", "pass" if crit_shed == 0 else "fail",
            f"{crit_shed} critical feeder-hours in the plan.")
        # pipeline
        add("Pipeline", "Automatic run finished", "pass", f"Forecast, risk, plan and checks took {runtime:.1f} s.", round(runtime, 1))
        add("Pipeline", "Run time within budget", "pass" if runtime < 60 else "warn",
            f"{runtime:.1f} s against a 60 s budget.", round(runtime, 1))
        order = {"pass": 0, "warn": 1, "fail": 2}
        worst = max((order[c["status"]] for c in checks), default=0)
        overall = ["healthy", "attention", "failing"][worst]
        areas = {}
        for c in checks:
            areas[c["area"]] = max(areas.get(c["area"], 0), order[c["status"]])
        return dict(overall=overall, checks=checks, drift={k: (None if not np.isfinite(v) else round(v, 3)) for k, v in drift.items()},
                    areas={k: ["pass", "warn", "fail"][v] for k, v in areas.items()},
                    metrics=dict(b_cv=b, a_cv=a, c=c, fit=fit, baseline=base), checked=_now())

    # ---------------------------------------------------------------- what-if
    def what_if(self, wid: int, station: str, supply_pct: float = 0, demand_pct: float = 0, failed: str | None = None) -> dict:
        R, b = self.R, self.bundle
        fd = R["feeders"]
        d = R["detail"][(wid, station)]
        fids = d["feeders"]
        sel = fd.set_index("feeder_id").loc[fids]
        w, crit = sel["priority_weight"].to_numpy(float), sel["critical"].to_numpy(int)
        fc0, av0 = d["forecast"], d["avail"]
        fc = fc0 * (1 + demand_pct / 100)
        av = av0 * (1 + supply_pct / 100)
        failed_cost = 0.0
        if failed and failed in fids:
            j = fids.index(failed)
            failed_cost = float((fc[j] * w[j]).sum())
            fc = fc.copy()
            fc[j] = 0.0
        buf = b["k_sigma"] * np.asarray(b["sigma"].get(station, np.zeros(24))) if "sigma" in b else b.get("buffer_mw", 0)
        plan = plan_day(fc, av, w, crit, b["margin"], buf)
        exp = replay_cost(plan, fc, av, w, crit, detail=True)
        base = d["expected"]
        return {
            "station": station, "window": wid, "feeders": fids, "supply_pct": supply_pct, "demand_pct": demand_pct, "failed": failed,
            "base": {"plan": d["plan"].astype(int).tolist(), "load": np.round(base["drawn"].sum(axis=0), 2).tolist(),
                     "supply": np.round(av0, 2).tolist(), "demand": np.round(fc0.sum(axis=0), 2).tolist(),
                     "cost": round(float(base["total"]), 1), "shed_hours": int(d["plan"].sum()), "overload": base["overload_hours"]},
            "scenario": {"plan": plan.astype(int).tolist(), "load": np.round(exp["drawn"].sum(axis=0), 2).tolist(),
                         "supply": np.round(av, 2).tolist(), "demand": np.round(fc.sum(axis=0), 2).tolist(),
                         "cost": round(float(exp["total"]) + failed_cost, 1), "shed_hours": int(plan.sum()),
                         "overload": exp["overload_hours"], "failed_cost": round(failed_cost, 1)},
        }

    # ---------------------------------------------------------------- assistant
    def ask(self, q: str, wid: int | None = None, history: list | None = None) -> dict:
        """Gemini when GEMINI_API_KEY is set and reachable, otherwise the offline assistant (see gemini.py)."""
        from .gemini import ask
        return ask(self, q, wid, history)
