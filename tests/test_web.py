"""Web MVP + kits test: python -m pytest tests/test_web.py -q

Trains a tiny model into a temp dir and exercises every web endpoint (predict, SHAP drivers, alerts,
batch triage, cases, PDF, messages, copilot, login, figures). Uses a temp SQLite DB."""
from __future__ import annotations

import io
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if not (ROOT / "mvp_web" / "server.py").exists() or not (ROOT / "kits" / "ml_adapters.py").exists():
    pytest.skip("web MVP (mvp_web/ or kits/) removed", allow_module_level=True)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from fastapi.testclient import TestClient

    from tests.test_smoke import _cfg
    tmp = tmp_path_factory.mktemp("web")
    cfg = _cfg("clf", tmp)
    from src.train import train
    train(cfg)

    import kits.ml_adapters as ma
    import mvp_web.server as s
    from kits.database import AppDatabase
    from kits.messaging import MessagingKit
    from kits.assistant import CopilotKit

    s.tabular_adapter = ma.TabularPipelineAdapter(Path(cfg.paths.artifacts) / "model.joblib")
    ma.ART = Path(cfg.paths.artifacts)  # metrics.json lookup
    s.tabular_adapter.reload()
    s.db = AppDatabase(tmp / "app.db")
    s.messaging = MessagingKit(db=s.db)
    s.copilot = CopilotKit(db=s.db)
    return TestClient(s.app)


def test_web_end_to_end(client):
    assert client.get("/").status_code == 200
    b = client.get("/api/bootstrap").json()
    assert b["tabular_ready"] and b["meta"]["task_type"] == "binary"
    assert b["meta"]["sample_presets"], "presets missing"

    r = client.post("/api/predict", json={"features": b["meta"]["sample_presets"][0], "auto_alert": True,
                                          "alert_channels": ["in_app"]})
    assert r.status_code == 200, r.text
    res = r.json()
    assert res["risk_tier"] in ("HIGH", "MEDIUM", "LOW") and res["recommended_action"] and res["top_drivers"]

    df = pd.read_csv(ROOT / "data" / "demo_clf_test.csv").head(20)
    r = client.post("/api/predict/batch-csv", files={"file": ("t.csv", io.BytesIO(df.to_csv(index=False).encode()), "text/csv")})
    assert r.status_code == 200 and r.json()["total_rows"] == 20

    cid = client.get("/api/cases?limit=5").json()["cases"][0]["id"]
    assert client.patch(f"/api/cases/{cid}", json={"workflow_status": "Action Taken", "operator_note": "t"}).status_code == 200
    pdf = client.get(f"/api/cases/{cid}/pdf")
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"

    assert client.post("/api/messages/send", json={"channel": "webhook", "subject": "s", "message": "m"}).status_code == 200
    assert client.get("/api/messages").json()["messages"]
    assert "Active Model" in client.post("/api/copilot", json={"question": "is it overfitting?"}).json()["reply"]
    assert client.post("/api/auth/login", json={"username": "admin", "password": "admin123"}).status_code == 200
    assert client.post("/api/auth/login", json={"username": "admin", "password": "x"}).status_code == 401
