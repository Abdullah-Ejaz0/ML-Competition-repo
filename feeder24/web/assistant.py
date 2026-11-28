"""Control-room assistant: understands plain-English questions and answers them by calling the system's own
functions (forecast, trip risk, shedding plan, what-if simulator, alerts, health checks). This module runs fully
offline: no external AI service is needed, and every number in an answer comes from the live results.

gemini.py puts an optional Gemini front end on the same topic functions. When it is not available, this offline
parser answers instead."""
from __future__ import annotations

import re

import numpy as np

BLOCKS = ["00:00-06:00", "06:00-12:00", "12:00-18:00", "18:00-24:00"]
EXAMPLES = [
    "Which feeders have the highest trip risk?",
    "What happens if supply decreases by 10% at GS2?",
    "When is GS4 short of supply?",
    "Show the switching plan for F12",
    "What if F07 fails?",
    "Peak demand tomorrow",
    "Any critical alerts?",
    "Is the model healthy?",
]


def _station(q, eng):
    m = re.search(r"\bgs\s*-?\s*(\d)\b", q)
    if m and f"GS{m.group(1)}" in eng.stations():
        return f"GS{m.group(1)}"
    return None


def _feeder(q, eng):
    m = re.search(r"\bf\s*-?\s*0*(\d{1,2})\b", q)
    if m:
        f = f"F{int(m.group(1)):02d}"
        if f in set(eng.R["feeders"].feeder_id):
            return f
    return None


def _pct(q):
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent|per cent)", q)
    return float(m.group(1)) if m else None


def _day(q, eng, wid):
    days = eng.days()
    m = re.search(r"(\d{4}-\d{2}-\d{2})", q)
    if m:
        for d in days:
            if d["date"] == m.group(1):
                return d["window"]
    return wid if wid is not None else days[0]["window"]


def _hours(idx):
    idx = list(idx)
    if not idx:
        return "none"
    runs, start, prev = [], idx[0], idx[0]
    for h in idx[1:] + [None]:
        if h is None or h != prev + 1:
            runs.append(f"{start:02d}:00-{prev + 1:02d}:00")
            if h is not None:
                start = h
        if h is not None:
            prev = h
    return ", ".join(runs)


def _ctx(eng, wid):
    return eng.R["windows"][wid].strftime("%a %d %b %Y"), eng.R["feeders"].set_index("feeder_id")


# ------------------------------------------------------------------------------------------------ topic answers
# Each function answers one kind of question from the live results. The offline parser below and the Gemini
# assistant (gemini.py) both call these, so every number shown comes from the system, never from a language model.

def what_if(eng, wid, station=None, supply=0.0, demand=0.0, failed=None) -> dict:
    """Supply / demand change (in %) and/or a feeder failing for the whole day."""
    date, fd = _ctx(eng, wid)
    supply, demand = float(supply or 0), float(demand or 0)
    stations = [station] if station else ([fd.loc[failed, "grid_station"]] if failed else eng.stations())
    rows, base_c, scen_c, extra_shed, new_ov = [], 0, 0, 0, []
    for s in stations:
        r = eng.what_if(wid, s, supply, demand, failed if failed and fd.loc[failed, "grid_station"] == s else None)
        b, c = r["base"], r["scenario"]
        base_c += b["cost"]
        scen_c += c["cost"]
        extra_shed += c["shed_hours"] - b["shed_hours"]
        if c["overload"]:
            new_ov.append(f"{s} at {_hours(c['overload'])}")
        rows.append([s, b["shed_hours"], c["shed_hours"], b["cost"], c["cost"], len(c["overload"])])
    what = []
    if supply:
        what.append(f"supply {'drops' if supply < 0 else 'rises'} {abs(supply):g}%")
    if demand:
        what.append(f"demand {'falls' if demand < 0 else 'rises'} {abs(demand):g}%")
    if failed:
        what.append(f"{failed} fails for the day")
    if not what:
        return {"text": "Tell me what to change, for example \"what if supply drops 10% at GS2\", "
                        "\"what if demand rises 5%\" or \"what if F07 fails\"."}
    text = (f"If {' and '.join(what)} on {date}, the re-optimised plan sheds {extra_shed:+d} feeder-hours "
            f"and the expected cost goes from {base_c:,.0f} to {scen_c:,.0f}.")
    text += (" The breaker would still open at " + "; ".join(new_ov) + "." if new_ov
             else " No station breaker is expected to open.")
    return {"text": text, "table": {"columns": ["Station", "Shed h (now)", "Shed h (scenario)", "Cost (now)",
                                                "Cost (scenario)", "Overload h"], "rows": rows},
            "action": {"page": "whatif", "station": stations[0], "supply": supply, "demand": demand, "failed": failed}}


def trip_risk(eng, wid, station=None, feeder=None) -> dict:
    date, fd = _ctx(eng, wid)
    a = eng.R["A"][eng.R["A"].window_id == wid].copy()
    a["station"] = a.feeder_id.map(fd.grid_station)
    if feeder:
        g = a[a.feeder_id == feeder].sort_values("block")
        rows = [[BLOCKS[int(r.block)], f"{r.trip_prob:.0%}", "yes" if r.trip_prob >= eng.R["threshold"] else "no"]
                for r in g.itertuples()]
        return {"text": f"Trip risk for {feeder} on {date}: highest {g.trip_prob.max():.0%} in the "
                        f"{BLOCKS[int(g.loc[g.trip_prob.idxmax(), 'block'])]} block.",
                "table": {"columns": ["Block", "Probability", "Flagged"], "rows": rows}}
    if station:
        a = a[a.station == station]
    top = a.sort_values("trip_prob", ascending=False).drop_duplicates("feeder_id").head(6)
    rows = [[r.feeder_id, r.station, BLOCKS[int(r.block)], f"{r.trip_prob:.0%}"] for r in top.itertuples()]
    t = top.iloc[0]
    return {"text": f"On {date} the highest trip risk{' at ' + station if station else ''} is {t.feeder_id} "
                    f"({t.trip_prob:.0%} in the {BLOCKS[int(t.block)]} block). "
                    f"{int((a.trip_prob >= eng.R['threshold']).sum())} feeder-blocks are flagged in total.",
            "table": {"columns": ["Feeder", "Station", "Block", "Probability"], "rows": rows},
            "action": {"page": "overview"}}


def switching_plan(eng, wid, station=None, feeder=None) -> dict:
    date, fd = _ctx(eng, wid)
    if feeder:
        s = fd.loc[feeder, "grid_station"]
        d = eng.R["detail"][(wid, s)]
        j = d["feeders"].index(feeder)
        hrs = np.where(np.asarray(d["plan"])[j] == 1)[0]
        crit = " It is a critical feeder, so it is never switched off." if fd.loc[feeder, "critical"] else ""
        return {"text": f"{feeder} ({s}) on {date}: switch off {_hours(hrs)} ({len(hrs)} h).{crit}",
                "action": {"page": "stations", "station": s}}
    stations = [station] if station else eng.stations()
    rows = []
    for s in stations:
        v = eng.station_view(wid, s)
        off = [f"{f} {_hours(np.where(np.asarray(p) == 1)[0])}" for f, p in zip(v["feeders"], v["plan"]) if sum(p)]
        rows.append([s, int(np.sum(v["plan"])), v["cost"], "; ".join(off) or "nothing to shed"])
    return {"text": f"Switching plan for {date}{' at ' + station if station else ''}: "
                    f"{sum(r[1] for r in rows)} feeder-hours off.",
            "table": {"columns": ["Station", "Feeder-hours off", "Expected cost", "Switch off"], "rows": rows},
            "action": {"page": "stations", "station": stations[0]}}


def supply_shortage(eng, wid, station=None) -> dict:
    date, _ = _ctx(eng, wid)
    rows = []
    for s in ([station] if station else eng.stations()):
        d = eng.R["detail"][(wid, s)]
        gap = d["forecast"].sum(axis=0) - d["avail"]
        hrs = np.where(gap > 0)[0]
        rows.append([s, len(hrs), _hours(hrs), f"{max(gap.max(), 0):.1f}"])
    worst = max(rows, key=lambda r: float(r[3]))
    return {"text": f"On {date}, {sum(1 for r in rows if r[1])} of {len(rows)} stations are short of supply at some "
                    f"hour. The largest gap is at {worst[0]} ({worst[3]} MW).",
            "table": {"columns": ["Station", "Hours short", "When", "Largest gap (MW)"], "rows": rows}}


def demand_forecast(eng, wid, station=None, feeder=None) -> dict:
    date, fd = _ctx(eng, wid)
    B = eng.R["B"][eng.R["B"].window_id == wid].copy()
    B["station"] = B.feeder_id.map(fd.grid_station)
    if feeder:
        g = B[B.feeder_id == feeder].sort_values("hour")
        h = int(g.loc[g.demand_mw.idxmax(), "hour"])
        return {"text": f"{feeder} is forecast to peak at {g.demand_mw.max():.2f} MW at {h:02d}:00 on {date} "
                        f"({g.demand_mw.sum():.1f} MWh over the day, rated {fd.loc[feeder, 'capacity_mw']} MW)."}
    if station:
        B = B[B.station == station]
    tot = B.groupby("hour").demand_mw.sum()
    rows = [[s, f"{g.groupby('hour').demand_mw.sum().max():.1f}",
             f"{int(g.groupby('hour').demand_mw.sum().idxmax()):02d}:00"] for s, g in B.groupby("station")]
    return {"text": f"Forecast peak{' at ' + station if station else ' across all stations'} on {date}: "
                    f"{tot.max():.1f} MW at {int(tot.idxmax()):02d}:00, {tot.sum():,.0f} MWh for the day.",
            "table": {"columns": ["Station", "Peak MW", "Peak hour"], "rows": rows}}


def open_alerts(eng, wid) -> dict:
    date, _ = _ctx(eng, wid)
    al = [a for a in eng.alerts if a["status"] == "open" and (a["window"] in (None, wid))]
    crit = [a for a in al if a["severity"] == "critical"]
    rows = [[a["severity"], a["category"], a["title"]] for a in (crit or al)[:8]]
    return {"text": f"{len(al)} open alerts for {date}: {len(crit)} critical, "
                    f"{sum(a['severity'] == 'warning' for a in al)} warnings, "
                    f"{sum(a['severity'] == 'info' for a in al)} info.",
            "table": {"columns": ["Severity", "Type", "Alert"], "rows": rows}, "action": {"page": "alerts"}}


def system_health(eng, wid=None) -> dict:
    h = eng.health
    bad = [c for c in h["checks"] if c["status"] != "pass"]
    rows = [[c["area"], c["name"], c["status"]] for c in (bad or h["checks"][:6])]
    return {"text": f"System status: {h['overall']}. {len(h['checks']) - len(bad)} of {len(h['checks'])} checks pass"
                    + (f"; {len(bad)} need attention." if bad else "."),
            "table": {"columns": ["Area", "Check", "Status"], "rows": rows}, "action": {"page": "health"}}


def feeder_summary(eng, wid, feeder) -> dict:
    date, fd = _ctx(eng, wid)
    s = fd.loc[feeder, "grid_station"]
    B = eng.R["B"][(eng.R["B"].window_id == wid) & (eng.R["B"].feeder_id == feeder)]
    a = eng.R["A"][(eng.R["A"].window_id == wid) & (eng.R["A"].feeder_id == feeder)]
    d = eng.R["detail"][(wid, s)]
    hrs = np.where(np.asarray(d["plan"])[d["feeders"].index(feeder)] == 1)[0]
    return {"text": f"{feeder} on {date}: {fd.loc[feeder, 'category']} feeder at {s}, priority "
                    f"{fd.loc[feeder, 'priority_weight']:g}{', critical' if fd.loc[feeder, 'critical'] else ''}. "
                    f"Peak forecast {B.demand_mw.max():.2f} MW, highest trip risk {a.trip_prob.max():.0%}, "
                    f"switched off {_hours(hrs)}."}


HELP = {"text": "I can answer questions about the forecast, trip risk, switching plan, supply, alerts and system "
                "health, and run what-if scenarios. Try one of these:", "suggestions": EXAMPLES}


# ------------------------------------------------------------------------------------------------ offline parser
def answer(eng, question: str, wid: int | None = None) -> dict:
    """Offline assistant: keyword rules pick the topic, regexes pick the station / feeder / percentage / date."""
    q = question.lower().strip()
    if eng.R is None:
        return {"text": "The models are still running on the latest data. Ask again in a few seconds."}
    wid = _day(q, eng, wid)
    st, fe, pct = _station(q, eng), _feeder(q, eng), _pct(q)

    if re.search(r"what if|what happens|simulate|scenario|\bif\b.*(supply|demand|fail)", q) or "fail" in q:
        supply = demand = 0.0
        if pct is not None and "supply" in q:
            supply = -pct if re.search(r"decreas|drop|reduc|cut|less|lower|down|fall", q) else pct
        if pct is not None and "demand" in q:
            demand = -pct if re.search(r"decreas|drop|reduc|less|lower|down|fall", q) else pct
        failed = fe if re.search(r"fail|trip|outage|lost|down", q) else None
        return what_if(eng, wid, st, supply, demand, failed)
    if re.search(r"trip|risk|likely|fault", q):
        return trip_risk(eng, wid, st, fe)
    if re.search(r"shed|switch|plan|off|schedule|load.?shedding", q):
        return switching_plan(eng, wid, st, fe)
    if re.search(r"short|supply|deficit|enough power|capacity", q):
        return supply_shortage(eng, wid, st)
    if re.search(r"demand|load|peak|forecast|consum", q):
        return demand_forecast(eng, wid, st, fe)
    if re.search(r"alert|warning|critical|issue|problem|attention", q):
        return open_alerts(eng, wid)
    if re.search(r"health|model|drift|accura|reliab|govern|working|pipeline", q):
        return system_health(eng, wid)
    if fe:
        return feeder_summary(eng, wid, fe)
    return dict(HELP)
