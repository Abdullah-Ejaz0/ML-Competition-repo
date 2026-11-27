"""End-to-end smoke test: python -m pytest tests -q   (~1-2 min)

Runs EDA -> train -> predict -> API on the three demo datasets using a tiny model budget.
Writes everything into a temp dir so real artifacts/ are never touched.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.make_demo_data import make  # noqa: E402
from src.config import Cfg, load_config  # noqa: E402


def _cfg(kind: str, tmp: Path) -> Cfg:
    make(kind)
    cfg = load_config(ROOT / "configs" / f"demo_{kind}.yaml")
    cfg["paths"]["artifacts"] = str(tmp / "artifacts")
    cfg["paths"]["reports"] = str(tmp / "reports")
    for k in ("artifacts", "reports"):
        Path(cfg["paths"][k]).mkdir(parents=True, exist_ok=True)
    cfg["data"]["test_path"] = None  # don't overwrite ROOT/submission.csv
    cfg["models"].update({"candidates": ["dummy", "linear", "lightgbm"], "tune_top_k": 1, "n_trials": 3,
                          "ensemble": False, "tuning_timeout_sec": 60})
    cfg["split"]["cv_folds"] = 3
    cfg["explain"]["shap"] = False
    return cfg


@pytest.mark.parametrize("kind", ["clf", "reg", "text"])
def test_pipeline(kind, tmp_path):
    from src.eda import run_eda
    from src.inference import Predictor
    from src.predict import make_submission
    from src.train import train

    cfg = _cfg(kind, tmp_path)
    eda = run_eda(cfg)
    assert eda["rows"] > 0
    r = train(cfg)
    assert r["holdout_score"] == r["holdout_score"]  # not NaN
    if r["task"] == "classification":
        assert r["holdout_score"] > r["dummy_cv"], "model must beat the dummy baseline"
    else:
        assert r["holdout_score"] < r["dummy_cv"]

    P = Predictor(Path(cfg.paths.artifacts) / "model.joblib")
    test = pd.read_csv(ROOT / "data" / f"demo_{kind}_test.csv")
    out = P.predict(test)
    assert len(out) == len(test) and out["prediction"].notna().all()
    one = P.predict_one(test.iloc[0].to_dict())
    assert "prediction" in one
    assert P.presets, "demo presets should be saved in the bundle"

    sub = make_submission(cfg, test, output_path=tmp_path / "sub.csv", version=False)
    assert len(pd.read_csv(sub)) == len(test)

    # REST API on the same model (skipped if api/ was removed)
    if not (ROOT / "api" / "main.py").exists():
        return
    from fastapi.testclient import TestClient
    import api.main as api
    api._P = P
    c = TestClient(api.app)
    assert c.get("/health").status_code == 200
    resp = c.post("/predict", json={"records": test.head(3).to_dict(orient="records")})
    assert resp.status_code == 200 and len(resp.json()["predictions"]) == 3
    api._P = None
