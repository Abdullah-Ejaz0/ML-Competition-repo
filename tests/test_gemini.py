"""Gemini assistant: tool-calling loop and offline fallback, tested against a fake API (no key or internet needed)."""
from pathlib import Path

import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "artifacts" / "feeder24" / "bundle.joblib").exists(), reason="model not trained")


@pytest.fixture(scope="module")
def eng():
    from feeder24.web.engine import Engine
    e = Engine(ROOT / "data" / "test")
    e.run(ROOT / "data" / "test")
    assert e.status["state"] == "ready", e.status
    return e


class Resp:
    def __init__(self, data, status=200):
        self.status_code, self._data, self.text = status, data, str(data)

    def json(self):
        return self._data


@pytest.fixture
def gem(monkeypatch):
    from feeder24.web import gemini
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "model-a,model-b")
    monkeypatch.delenv("FEEDER_ASSISTANT", raising=False)
    return gemini


def test_tool_loop_uses_system_numbers(eng, gem, monkeypatch):
    sent = []

    def fake_post(url, json, timeout, headers):
        sent.append((url, json))
        if len(sent) == 1:      # first turn: Gemini asks for a what-if and the trip risk at GS2
            return Resp({"candidates": [{"content": {"role": "model", "parts": [
                {"functionCall": {"id": "c1", "name": "what_if", "args": {"station": "gs2", "supply_pct": -10}}},
                {"functionCall": {"id": "c2", "name": "trip_risk", "args": {"station": "GS2"}}}]}}]})
        return Resp({"candidates": [{"content": {"role": "model", "parts": [{"text": "Cutting GS2 supply costs more."}]}}]})

    monkeypatch.setattr(gem.requests, "post", fake_post)
    wid = eng.days()[0]["window"]
    r = eng.ask("what if gs2 loses a tenth of its supply, and which feeders there might trip?", wid,
                [{"role": "user", "text": "hi"}, {"role": "assistant", "text": "Hello"}])
    assert r["source"] == "gemini" and r["model"] == "model-a"
    assert r["text"] == "Cutting GS2 supply costs more."
    assert r["table"]["rows"]                       # the table comes from the system, not from Gemini
    fr = [p["functionResponse"] for p in sent[1][1]["contents"][-1]["parts"]]
    assert [f["id"] for f in fr] == ["c1", "c2"] and all("error" not in f["response"] for f in fr)
    expected = gem.A.what_if(eng, wid, "GS2", -10)["text"]
    assert fr[0]["response"]["text"] == expected
    # history (user, model), the question, Gemini's tool calls, then the tool results
    assert [c["role"] for c in sent[-1][1]["contents"]] == ["user", "model", "user", "model", "user"]


def test_bad_arguments_are_returned_to_gemini(eng, gem):
    with pytest.raises(ValueError, match="unknown station"):
        gem.run_tool(eng, "trip_risk", {"station": "GS9"}, eng.days()[0]["window"])
    with pytest.raises(ValueError, match="no forecast"):
        gem.run_tool(eng, "open_alerts", {"date": "1999-01-01"}, eng.days()[0]["window"])


def test_falls_back_to_next_model_then_offline(eng, gem, monkeypatch):
    urls = []

    def fake_post(url, json, timeout, headers):
        urls.append(url)
        return Resp({"error": {"message": "quota"}}, status=429)

    monkeypatch.setattr(gem.requests, "post", fake_post)
    r = eng.ask("Any critical alerts?", eng.days()[0]["window"])
    assert len(urls) == 2 and "model-b" in urls[1]
    assert r["source"] == "offline" and "429" in r["fallback_reason"] and r["text"]


def test_no_internet_goes_offline_at_once(eng, gem, monkeypatch):
    calls = []

    def fake_post(*a, **k):
        calls.append(1)
        raise requests.ConnectionError("down")

    monkeypatch.setattr(gem.requests, "post", fake_post)
    r = eng.ask("Is the model healthy?", eng.days()[0]["window"])
    assert len(calls) == 1 and r["source"] == "offline" and r["text"]


def test_no_key_is_offline(eng, gem, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(gem.requests, "post", lambda *a, **k: pytest.fail("should not call the API"))
    assert eng.ask("peak demand", eng.days()[0]["window"])["source"] == "offline"
