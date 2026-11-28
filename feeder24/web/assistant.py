"""Control-room assistant: understands plain-English questions and answers them by calling the system's own
functions (forecast, trip risk, shedding plan, what-if simulator, alerts, health checks). It runs fully offline:
no external AI service is needed, and every number in an answer comes from the live results."""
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


def answer(eng, question: str, wid: int | None = None) -> dict:
    q = question.lower().strip()
    if eng.R is None:
        return {"text": "The models are still running on the latest data. Ask again in a few seconds."}
    wid = _day(q, eng, wid)
    date = eng.R["windows"][wid].strftime("%a %d %b %Y")
    st, fe, pct = _station(q, eng), _feeder(q, eng), _pct(q)
    fd = eng.R["feeders"].set_index("feeder_id")

    # what-if: supply / demand change or a feeder failure
    if re.search(r"what if|what happens|simulate|scenario|\bif\b.*(supply|demand|fail)", q) or "fail" in q:
        supply = demand = 0.0
        if pct is not None and "supply" in q:
            supply = -pct if re.search(r"decreas|drop|reduc|cut|less|lower|down|fall", q) else pct
        if pct is not None and "demand" in q:
            demand = -pct if re.search(r"decreas|drop|reduc|less|lower|down|fall", q) else pct
        failed = fe if re.search(r"fail|trip|outage|lost|down", q) else None
        stations = [st] if st else ([fd.loc[failed, "grid_station"]] if failed else eng.stations())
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

    A = eng.R["A"][eng.R["A"].window_id == wid]
    # trip risk ranking
    if re.search(r"trip|risk|likely|fault", q):
        a = A.copy()
        a["station"] = a.feeder_id.map(fd.grid_station)
        if st:
            a = a[a.station == st]
        if fe:
            g = a[a.feeder_id == fe].sort_values("block")
            rows = [[BLOCKS[int(r.block)], f"{r.trip_prob:.0%}", "yes" if r.trip_prob >= eng.R["threshold"] else "no"] for r in g.itertuples()]
            return {"text": f"Trip risk for {fe} on {date}: highest {g.trip_prob.max():.0%} in the "
                            f"{BLOCKS[int(g.loc[g.trip_prob.idxmax(), 'block'])]} block.",
                    "table": {"columns": ["Block", "Probability", "Flagged"], "rows": rows}}
        top = a.sort_values("trip_prob", ascending=False).drop_duplicates("feeder_id").head(6)
        rows = [[r.feeder_id, r.station, BLOCKS[int(r.block)], f"{r.trip_prob:.0%}"] for r in top.itertuples()]
        t = top.iloc[0]
        return {"text": f"On {date} the highest trip risk{' at ' + st if st else ''} is {t.feeder_id} "
                        f"({t.trip_prob:.0%} in the {BLOCKS[int(t.block)]} block). "
                        f"{int((a.trip_prob >= eng.R['threshold']).sum())} feeder-blocks are flagged in total.",
                "table": {"columns": ["Feeder", "Station", "Block", "Probability"], "rows": rows},
                "action": {"page": "overview"}}

    # switching / shedding plan
    if re.search(r"shed|switch|plan|off|schedule|load.?shedding", q):
        if fe:
            s = fd.loc[fe, "grid_station"]
            d = eng.R["detail"][(wid, s)]
            j = d["feeders"].index(fe)
            hrs = np.where(np.asarray(d["plan"])[j] == 1)[0]
            crit = " It is a critical feeder, so it is never switched off." if fd.loc[fe, "critical"] else ""
            return {"text": f"{fe} ({s}) on {date}: switch off {_hours(hrs)} ({len(hrs)} h).{crit}",
                    "action": {"page": "stations", "station": s}}
        stations = [st] if st else eng.stations()
        rows = []
        for s in stations:
            v = eng.station_view(wid, s)
            off = [f"{f} {_hours(np.where(np.asarray(p) == 1)[0])}" for f, p in zip(v["feeders"], v["plan"]) if sum(p)]
            rows.append([s, int(np.sum(v["plan"])), v["cost"], "; ".join(off) or "nothing to shed"])
        return {"text": f"Switching plan for {date}{' at ' + st if st else ''}: {sum(r[1] for r in rows)} feeder-hours off.",
                "table": {"columns": ["Station", "Feeder-hours off", "Expected cost", "Switch off"], "rows": rows},
                "action": {"page": "stations", "station": stations[0]}}

    # supply shortage
    if re.search(r"short|supply|deficit|enough power|capacity", q):
        rows = []
        for s in ([st] if st else eng.stations()):
            d = eng.R["detail"][(wid, s)]
            gap = d["forecast"].sum(axis=0) - d["avail"]
            hrs = np.where(gap > 0)[0]
            rows.append([s, len(hrs), _hours(hrs), f"{max(gap.max(), 0):.1f}"])
        worst = max(rows, key=lambda r: float(r[3]))
        return {"text": f"On {date}, {sum(1 for r in rows if r[1])} of {len(rows)} stations are short of supply at some hour. "
                        f"The largest gap is at {worst[0]} ({worst[3]} MW).",
                "table": {"columns": ["Station", "Hours short", "When", "Largest gap (MW)"], "rows": rows}}

    # demand
    if re.search(r"demand|load|peak|forecast|consum", q):
        B = eng.R["B"][eng.R["B"].window_id == wid].copy()
        B["station"] = B.feeder_id.map(fd.grid_station)
        if fe:
            g = B[B.feeder_id == fe].sort_values("hour")
            h = int(g.loc[g.demand_mw.idxmax(), "hour"])
            return {"text": f"{fe} is forecast to peak at {g.demand_mw.max():.2f} MW at {h:02d}:00 on {date} "
                            f"({g.demand_mw.sum():.1f} MWh over the day, rated {fd.loc[fe, 'capacity_mw']} MW)."}
        if st:
            B = B[B.station == st]
        tot = B.groupby("hour").demand_mw.sum()
        rows = [[s, f"{g.groupby('hour').demand_mw.sum().max():.1f}", f"{int(g.groupby('hour').demand_mw.sum().idxmax()):02d}:00"]
                for s, g in B.groupby("station")]
        return {"text": f"Forecast peak{' at ' + st if st else ' across all stations'} on {date}: {tot.max():.1f} MW at "
                        f"{int(tot.idxmax()):02d}:00, {tot.sum():,.0f} MWh for the day.",
                "table": {"columns": ["Station", "Peak MW", "Peak hour"], "rows": rows}}

    # alerts
    if re.search(r"alert|warning|critical|issue|problem|attention", q):
        al = [a for a in eng.alerts if a["status"] == "open" and (a["window"] in (None, wid))]
        crit = [a for a in al if a["severity"] == "critical"]
        rows = [[a["severity"], a["category"], a["title"]] for a in (crit or al)[:8]]
        return {"text": f"{len(al)} open alerts for {date}: {len(crit)} critical, "
                        f"{sum(a['severity'] == 'warning' for a in al)} warnings, {sum(a['severity'] == 'info' for a in al)} info.",
                "table": {"columns": ["Severity", "Type", "Alert"], "rows": rows}, "action": {"page": "alerts"}}

    # health / model
    if re.search(r"health|model|drift|accura|reliab|govern|working|pipeline", q):
        h = eng.health
        bad = [c for c in h["checks"] if c["status"] != "pass"]
        rows = [[c["area"], c["name"], c["status"]] for c in (bad or h["checks"][:6])]
        return {"text": f"System status: {h['overall']}. {len(h['checks']) - len(bad)} of {len(h['checks'])} checks pass"
                        + (f"; {len(bad)} need attention." if bad else "."),
                "table": {"columns": ["Area", "Check", "Status"], "rows": rows}, "action": {"page": "health"}}

    # feeder summary
    if fe:
        s = fd.loc[fe, "grid_station"]
        B = eng.R["B"][(eng.R["B"].window_id == wid) & (eng.R["B"].feeder_id == fe)]
        a = A[A.feeder_id == fe]
        d = eng.R["detail"][(wid, s)]
        hrs = np.where(np.asarray(d["plan"])[d["feeders"].index(fe)] == 1)[0]
        return {"text": f"{fe} on {date}: {fd.loc[fe, 'category']} feeder at {s}, priority {fd.loc[fe, 'priority_weight']:g}"
                        f"{', critical' if fd.loc[fe, 'critical'] else ''}. Peak forecast {B.demand_mw.max():.2f} MW, "
                        f"highest trip risk {a.trip_prob.max():.0%}, switched off {_hours(hrs)}."}

    return {"text": "I can answer questions about the forecast, trip risk, switching plan, supply, alerts and system health, "
                    "and run what-if scenarios. Try one of these:", "suggestions": EXAMPLES}
