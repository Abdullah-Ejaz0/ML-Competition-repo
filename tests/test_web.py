"""Control-room website: the engine runs the full automatic pipeline on data/test and every feature answers."""
import os
import zipfile
from pathlib import Path

import pytest

os.environ["FEEDER_ASSISTANT"] = "offline"      # these tests check the offline assistant; test_gemini.py covers Gemini

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "artifacts" / "feeder24" / "bundle.joblib").exists(), reason="model not trained")


@pytest.fixture(scope="module")
def eng():
    from feeder24.web.engine import Engine
    e = Engine(ROOT / "data" / "test")
    e.run(ROOT / "data" / "test")
    assert e.status["state"] == "ready", e.status
    return e


def test_views(eng):
    d = eng.days()[0]["window"]
    v = eng.day_view(d)
    assert len(v["stations"]) == 5 and len(v["trip_heat"]) == 40
    s = v["stations"][0]
    assert len(s["supply"]) == 24 and len(s["plan"][0]) == 24


def test_alerts_and_lifecycle(eng):
    assert eng.alerts, "expected alerts on the test data"
    assert {a["severity"] for a in eng.alerts} <= {"critical", "warning", "info"}
    a = eng.alerts[0]
    eng.set_alert(a["id"], "acknowledged", "test")
    assert next(x for x in eng.build_alerts() if x["id"] == a["id"])["status"] == "acknowledged"
    eng.set_alert(a["id"], "open")


def test_health(eng):
    h = eng.health
    assert h["overall"] in ("healthy", "attention", "failing")
    assert {"Model", "Data", "Drift", "Predictions", "Pipeline"} <= set(h["areas"])


def test_what_if_less_supply_costs_more(eng):
    d = eng.days()[0]["window"]
    r = eng.what_if(d, "GS2", supply_pct=-20)
    assert r["scenario"]["cost"] >= r["base"]["cost"]
    assert sum(map(sum, r["scenario"]["plan"])) >= sum(map(sum, r["base"]["plan"]))


@pytest.mark.parametrize("q", ["Which feeders have the highest trip risk?", "What if supply drops 10% at GS1?",
                               "Show the switching plan for F12", "When is GS4 short of supply?", "Any critical alerts?",
                               "Is the model healthy?", "peak demand", "hello"])
def test_assistant(eng, q):
    r = eng.ask(q, eng.days()[0]["window"])
    assert r["text"]


def test_reports(eng):
    from feeder24.web.reports import REPORT_DIR
    assert any(p.suffix == ".pdf" for p in REPORT_DIR.glob("*"))
    x = REPORT_DIR / "feeder24_results.xlsx"
    with zipfile.ZipFile(x) as z:
        assert z.testzip() is None and "xl/workbook.xml" in z.namelist()
