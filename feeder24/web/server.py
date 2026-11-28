"""FEEDER-24 control-room website.

  python run.py web                      (http://localhost:8080)
  FEEDER_INBOX=path/to/folder python run.py web

The server watches FEEDER_INBOX (default data/test). Drop a new folder laid out like data/test there (or update
the files) and the forecast, trip risk, shedding plan, alerts, health checks and reports refresh by themselves.
"""
from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import plotly
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..pipeline import ROOT
from .engine import Engine
from .reports import REPORT_DIR, day_pdf, list_reports, workbook

STATIC = Path(__file__).parent / "static"
INBOX = Path(os.environ.get("FEEDER_INBOX", ROOT / "data" / "test"))

app = FastAPI(title="FEEDER-24 control room", docs_url="/docs")
engine = Engine(INBOX, poll_sec=float(os.environ.get("FEEDER_POLL_SEC", 15)))


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if hasattr(o, "isoformat"):
        return o.isoformat()
    return o


@app.on_event("startup")
def _start():
    engine.start()


def _ready():
    if engine.R is None:
        raise HTTPException(503, engine.status.get("message", "Models are still running"))


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC / "index.html").read_text(encoding="utf-8")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/vendor/plotly.min.js")
def plotly_js():
    return FileResponse(Path(plotly.__file__).parent / "package_data" / "plotly.min.js", media_type="application/javascript")


@app.get("/api/status")
def status():
    s = dict(engine.status)
    s["inbox"] = str(engine.inbox)
    s["folder"] = str(engine.folder) if engine.folder else None
    if engine.R is not None:
        s["days"] = engine.days()
        s["stations"] = engine.stations()
        s["open_alerts"] = {k: sum(1 for a in engine.alerts if a["status"] == "open" and a["severity"] == k)
                            for k in ("critical", "warning", "info")}
        s["health"] = engine.health["overall"] if engine.health else None
        s["threshold"] = engine.R["threshold"]
        s["margin"] = engine.bundle["margin"]
        s["model_mb"] = engine.metrics.get("model_size_mb")
    return _clean(s)


@app.get("/api/day/{wid}")
def day(wid: int):
    _ready()
    return _clean(engine.day_view(wid))


@app.get("/api/station/{wid}/{station}")
def station(wid: int, station: str):
    _ready()
    return _clean(engine.station_view(wid, station))


@app.get("/api/alerts")
def alerts():
    _ready()
    return _clean(engine.alerts)


class AlertUpdate(BaseModel):
    status: str
    note: str = ""


@app.post("/api/alerts/{aid}")
def update_alert(aid: str, body: AlertUpdate):
    if body.status not in ("open", "acknowledged", "resolved"):
        raise HTTPException(400, "status must be open, acknowledged or resolved")
    engine.set_alert(aid, body.status, body.note)
    return {"ok": True}


class WhatIf(BaseModel):
    window: int
    station: str
    supply_pct: float = 0
    demand_pct: float = 0
    failed: str | None = None


@app.post("/api/whatif")
def whatif(body: WhatIf):
    _ready()
    return _clean(engine.what_if(body.window, body.station, body.supply_pct, body.demand_pct, body.failed or None))


class Turn(BaseModel):
    role: str
    text: str


class Ask(BaseModel):
    question: str
    window: int | None = None
    history: list[Turn] = []


@app.post("/api/ask")
def ask(body: Ask):
    _ready()
    return _clean(engine.ask(body.question, body.window, [t.model_dump() for t in body.history]))


@app.get("/api/assistant")
def assistant_info():
    from .gemini import _models, enabled
    return {"mode": "gemini" if enabled() else "offline", "models": _models() if enabled() else []}


@app.get("/api/health")
def health():
    _ready()
    h = dict(engine.health)
    h["runs"] = engine.run_history()
    h["data_quality"] = engine.dq.groupby("window_id")[["kw", "frozen", "spike", "missing", "duplicates"]].sum().reset_index().to_dict("records")
    h["dates"] = {int(w): d.strftime("%d %b") for w, d in engine.R["windows"].items()}
    return _clean(h)


@app.get("/api/reports")
def reports():
    return list_reports()


@app.get("/api/report/day/{wid}.pdf")
def report_day(wid: int, download: int = 0):
    _ready()
    fname = f"daily_report_{engine.R['windows'][wid]:%Y-%m-%d}.pdf"
    disp = "attachment" if download else "inline"
    return FileResponse(day_pdf(engine, wid), media_type="application/pdf",
                        headers={"Content-Disposition": f'{disp}; filename="{fname}"'})


@app.get("/api/report/workbook.xlsx")
def report_xlsx():
    _ready()
    return FileResponse(workbook(engine), filename="feeder24_results.xlsx",
                        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


@app.get("/reports/{name}")
def report_file(name: str):
    p = (REPORT_DIR / name).resolve()
    if p.parent != REPORT_DIR.resolve() or not p.exists():
        raise HTTPException(404, "Report not found")
    return FileResponse(p, filename=p.name)


@app.get("/api/submission/{task}.csv")
def submission(task: str):
    _ready()
    key = {"a": "sub_a", "b": "sub_b", "c": "sub_c"}.get(task)
    if not key:
        raise HTTPException(404, "Use a, b or c")
    buf = io.StringIO()
    engine.R[key].to_csv(buf, index=False)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f"attachment; filename=submission_{task}.csv"})


@app.post("/api/run")
def run_now():
    """Force a re-run (normally not needed: the watcher picks up new files on its own)."""
    from .engine import resolve_input
    folder = resolve_input(engine.inbox)
    if folder is None:
        raise HTTPException(404, f"No input folder in {engine.inbox}")
    engine.signature = ""
    return {"ok": True, "message": "Re-run scheduled"}
