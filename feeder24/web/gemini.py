"""Gemini front end for the control-room assistant, with automatic fallback to the offline assistant.

Gemini reads the question (including follow-ups) and decides which of the system's own functions to call: trip
risk, switching plan, supply shortage, demand forecast, alerts, health or what-if. The functions run locally on the
live results and Gemini writes the explanation from what they return. It is told never to supply numbers of its own.

Setup: put GEMINI_API_KEY=... in a .env file at the repo root (see .env.example). Optional settings:
  GEMINI_MODEL        comma-separated models to try in order (default gemini-2.5-flash,gemini-3.8-flash)
  GEMINI_TIMEOUT      seconds to wait per request (default 20)
  FEEDER_ASSISTANT    "offline" forces the offline assistant
With no key, no internet or any error, the offline assistant in assistant.py answers instead, so the chat never
stops working. Calls go straight to the REST API through `requests`, so no extra package is needed.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import requests

from . import assistant as A

log = logging.getLogger("feeder24.assistant")
ROOT = Path(__file__).resolve().parents[2]
API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
DEFAULT_MODELS = "gemini-2.5-flash,gemini-3.8-flash"   # 2.5 first: 3.8 is often overloaded (503 / timeouts)
MAX_ROUNDS = 5          # tool-call rounds per question
MAX_HISTORY = 8         # earlier chat turns sent for follow-up questions

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:     # python-dotenv is in requirements; without it, real environment variables still work
    pass


class Unavailable(Exception):
    """Gemini cannot answer right now; the offline assistant takes over."""

    def __init__(self, msg, network=False):
        super().__init__(msg)
        self.network = network      # no connection at all: trying another model will not help


def _key():
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def _models():
    return [m.strip() for m in os.environ.get("GEMINI_MODEL", DEFAULT_MODELS).split(",") if m.strip()]


def enabled() -> bool:
    return bool(_key()) and os.environ.get("FEEDER_ASSISTANT", "").lower() != "offline"


# ------------------------------------------------------------------------------------------------ tools
_DATE = {"type": "string", "description": "Day as YYYY-MM-DD. Leave out for the day selected on screen."}
_ST = {"type": "string", "description": "Grid station id, e.g. GS2. Leave out for all stations."}
_FE = {"type": "string", "description": "Feeder id, e.g. F07."}


def _decl(name, desc, props, required=()):
    d = {"name": name, "description": desc, "parameters": {"type": "object", "properties": props}}
    if required:
        d["parameters"]["required"] = list(required)
    return d


TOOLS = [
    _decl("trip_risk", "Probability that feeders trip (fault) in each 6-hour block. Without a feeder: the riskiest "
          "feeders, optionally at one station. With a feeder: its risk per block.",
          {"date": _DATE, "station": _ST, "feeder": _FE}),
    _decl("switching_plan", "The optimised load-shedding (switching) plan: which feeders are switched off at which "
          "hours, with expected cost. Optionally for one station or one feeder.",
          {"date": _DATE, "station": _ST, "feeder": _FE}),
    _decl("supply_shortage", "Hours where forecast demand exceeds the station's available supply, and the largest "
          "gap in MW.", {"date": _DATE, "station": _ST}),
    _decl("demand_forecast", "Forecast demand (MW): peak, peak hour and daily energy for all stations, one station "
          "or one feeder.", {"date": _DATE, "station": _ST, "feeder": _FE}),
    _decl("open_alerts", "Open alerts (critical, warning, info) for the day.", {"date": _DATE}),
    _decl("system_health", "Health checks on the models, data, drift, predictions and pipeline.", {}),
    _decl("what_if", "Re-optimise the plan under a scenario and compare with the current plan. Use negative "
          "percentages for decreases. At least one of supply_pct, demand_pct or failed_feeder is needed.",
          {"date": _DATE, "station": _ST,
           "supply_pct": {"type": "number", "description": "Change in available supply, %, e.g. -10."},
           "demand_pct": {"type": "number", "description": "Change in demand, %, e.g. 5."},
           "failed_feeder": {"type": "string", "description": "Feeder that fails for the whole day, e.g. F07."}}),
    _decl("feeder_summary", "One feeder's profile for the day: category, station, priority, critical flag, peak "
          "forecast, highest trip risk and switch-off hours.", {"date": _DATE, "feeder": _FE}, required=["feeder"]),
]


def _norm_station(v, eng):
    if not v:
        return None
    s = A._station(str(v).lower(), eng)
    if not s:
        raise ValueError(f"unknown station {v!r}; valid stations: {', '.join(eng.stations())}")
    return s


def _norm_feeder(v, eng):
    if not v:
        return None
    f = A._feeder(str(v).lower(), eng)
    if not f:
        raise ValueError(f"unknown feeder {v!r}; feeders are F01-F{len(eng.R['feeders']):02d}")
    return f


def _window(v, eng, wid):
    if not v:
        return wid
    for d in eng.days():
        if d["date"] == str(v)[:10]:
            return d["window"]
    raise ValueError(f"no forecast for {v}; available days: {', '.join(d['date'] for d in eng.days())}")


def run_tool(eng, name: str, args: dict, wid: int) -> dict:
    """Run one tool call against the live results. Bad arguments come back as an error Gemini can correct."""
    args = args or {}
    w = _window(args.get("date"), eng, wid)
    st = _norm_station(args.get("station"), eng)
    fe = _norm_feeder(args.get("feeder"), eng)
    if name == "trip_risk":
        return A.trip_risk(eng, w, st, fe)
    if name == "switching_plan":
        return A.switching_plan(eng, w, st, fe)
    if name == "supply_shortage":
        return A.supply_shortage(eng, w, st)
    if name == "demand_forecast":
        return A.demand_forecast(eng, w, st, fe)
    if name == "open_alerts":
        return A.open_alerts(eng, w)
    if name == "system_health":
        return A.system_health(eng, w)
    if name == "what_if":
        return A.what_if(eng, w, st, args.get("supply_pct") or 0, args.get("demand_pct") or 0,
                         _norm_feeder(args.get("failed_feeder"), eng))
    if name == "feeder_summary":
        if not fe:
            raise ValueError("feeder is required")
        return A.feeder_summary(eng, w, fe)
    raise ValueError(f"unknown tool {name!r}")


# ------------------------------------------------------------------------------------------------ prompt
def _system(eng, wid) -> str:
    fd = eng.R["feeders"]
    feeders = "; ".join(f"{r.feeder_id} {r.grid_station} {r.category}{' critical' if r.critical else ''}"
                        for r in fd.itertuples())
    days = ", ".join(d["date"] for d in eng.days())
    shown = next((d["date"] for d in eng.days() if d["window"] == wid), "")
    return (
        "You are the assistant in FEEDER-24, a power-distribution control room. Operators ask about tomorrow's "
        "feeder demand forecast, trip (fault) risk, the load-shedding switching plan, station supply, alerts, "
        "system health and what-if scenarios.\n"
        "Rules:\n"
        "- Get every number from the tools. Never estimate, invent or recall figures yourself. If the tools cannot "
        "answer, say so and say what you can answer instead.\n"
        "- Call several tools if the question needs it. Resolve follow-ups (\"and GS3?\", \"what about that "
        "feeder?\") from the conversation.\n"
        "- Answer in 1-4 short plain sentences for a control-room operator: lead with the answer, then the key "
        "reason. A table with the details is shown under your reply, so do not repeat every row or use markdown.\n"
        "- Trip blocks: 00:00-06:00, 06:00-12:00, 12:00-18:00, 18:00-24:00. Times are Pakistan time. Critical "
        "feeders are never switched off.\n"
        f"Day selected on screen: {shown}. Days with forecasts: {days}.\n"
        f"Stations: {', '.join(eng.stations())}. Feeders (id, station, category): {feeders}."
    )


def _plain(o):
    """Make a tool result JSON-safe (numpy numbers, NaN) before sending it to Gemini."""
    return json.loads(json.dumps(o, default=lambda x: x.item() if hasattr(x, "item") else str(x)).replace("NaN", "null"))


def _post(model, body):
    try:
        r = requests.post(API.format(model=model), json=body, timeout=(4, float(os.environ.get("GEMINI_TIMEOUT", 20))),
                          headers={"x-goog-api-key": _key(), "Content-Type": "application/json"})
    except requests.ReadTimeout:
        # the server was reached but this model is slow (overloaded): try the next model, not offline straight away
        raise Unavailable(f"{model}: no reply in time (overloaded)") from None
    except requests.RequestException as e:
        raise Unavailable(f"cannot reach Gemini ({type(e).__name__})", network=True) from None
    if r.status_code != 200:
        try:
            msg = r.json()["error"]["message"]
        except Exception:
            msg = r.text[:200]
        raise Unavailable(f"{model}: HTTP {r.status_code} {msg}")
    return r.json()


# ------------------------------------------------------------------------------------------------ chat loop
def _converse(eng, question, wid, history, model):
    contents = []
    for t in (history or [])[-MAX_HISTORY:]:
        text = str(t.get("text", "")).strip()
        if text:
            contents.append({"role": "user" if t.get("role") == "user" else "model", "parts": [{"text": text[:2000]}]})
    contents.append({"role": "user", "parts": [{"text": question}]})
    body = {"systemInstruction": {"parts": [{"text": _system(eng, wid)}]},
            "tools": [{"functionDeclarations": TOOLS}], "contents": contents}
    shown = {}          # table / action from the tools, shown under the reply
    for _ in range(MAX_ROUNDS):
        data = _post(model, body)
        cand = (data.get("candidates") or [{}])[0]
        content = cand.get("content") or {}
        parts = content.get("parts") or []
        calls = [p["functionCall"] for p in parts if "functionCall" in p]
        if not calls:
            text = " ".join(p["text"] for p in parts if p.get("text") and not p.get("thought")).strip()
            if not text:
                raise Unavailable(f"{model}: empty reply ({cand.get('finishReason', 'no candidates')})")
            return {"text": text, **shown}
        contents.append(content)        # sent back as-is so Gemini 3 keeps its thought signatures
        replies = []
        for c in calls:
            try:
                r = run_tool(eng, c.get("name", ""), c.get("args") or {}, wid)
                for k in ("table", "action", "suggestions"):
                    if r.get(k):
                        shown[k] = r[k]
                out = {k: r[k] for k in ("text", "table") if k in r}
            except Exception as e:      # bad station / date etc.: let Gemini see the error and correct itself
                out = {"error": str(e)}
            fr = {"name": c.get("name", ""), "response": _plain(out)}
            if c.get("id"):
                fr["id"] = c["id"]
            replies.append({"functionResponse": fr})
        contents.append({"role": "user", "parts": replies})
    raise Unavailable(f"{model}: too many tool rounds")


def ask(eng, question: str, wid: int | None = None, history: list | None = None) -> dict:
    """Answer with Gemini when it is set up and reachable, otherwise with the offline assistant."""
    if eng.R is None or not enabled():
        return {**A.answer(eng, question, wid), "source": "offline"}
    w = A._day(question.lower(), eng, wid)
    reason = None
    for model in _models():
        try:
            return {**_converse(eng, question, w, history, model), "source": "gemini", "model": model}
        except Unavailable as e:
            reason = str(e)
            log.warning("Gemini unavailable, trying next option: %s", reason)
            if e.network:
                break
        except Exception as e:          # never let the chat break on an unexpected reply shape
            reason = f"{model}: {type(e).__name__}: {e}"
            log.exception("Gemini assistant failed")
    return {**A.answer(eng, question, wid), "source": "offline", "fallback_reason": reason}
