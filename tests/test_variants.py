"""Problem-type / option variants:  python -m pytest tests/test_variants.py -q   (~2-3 min)

Real sklearn datasets (bundled, no download): multiclass (wine), binary (breast cancer), regression (diabetes),
every metric option, OOF threshold, GroupKFold, TimeSeriesSplit, log_target, outlier clipping — each one trained,
then served through Predictor + web adapter + Streamlit app.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.test_smoke import _cfg  # noqa: E402


def _dataset(kind: str, tmp: Path) -> tuple[Path, str]:
    from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine
    loader, target = {"multiclass": (load_wine, "cultivar"), "binary": (load_breast_cancer, "diagnosis"),
                      "regression": (load_diabetes, "progression")}[kind]
    d = loader(as_frame=True)
    df = d.frame.rename(columns={"target": target})
    if kind != "regression":
        df[target] = np.array(d.target_names)[d.target]  # string labels, like real data
    rng = np.random.default_rng(0)
    # make it messy: missing values, a categorical with typos/NaN, an ID, a date, a group column
    for c in df.columns[:3]:
        df.loc[rng.random(len(df)) < 0.08, c] = np.nan
    df["region"] = rng.choice(["north", "south", "east", "west", None], len(df))
    df["id"] = np.arange(len(df))
    df["visit_date"] = (pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 365, len(df)), unit="D")).astype(str)
    df["hospital"] = rng.integers(0, 12, len(df))
    p = tmp / f"{kind}.csv"
    df.to_csv(p, index=False)
    return p, target


def _run(tmp, kind, metric, **over):
    from src.train import train
    path, target = _dataset(kind, tmp)
    cfg = _cfg("clf", tmp)
    cfg["data"].update({"train_path": str(path), "target": target, "id_column": "id", "date_columns": ["visit_date"],
                        "test_path": None, "text_columns": []})
    cfg["task"]["metric"] = metric
    cfg["models"].update({"candidates": ["dummy", "linear", "lightgbm", "random_forest"], "tune_top_k": 1,
                          "n_trials": 3, "ensemble": False})
    for k, v in over.items():
        sec, key = k.split("__")
        cfg[sec][key] = v
    r = train(cfg)
    return cfg, r, path, target


def _serve(cfg, path, target, tmp):
    """Predictor + web adapter + Streamlit (preset -> predict) on the trained model."""
    from src.inference import Predictor
    P = Predictor(Path(cfg.paths.artifacts) / "model.joblib")
    X = pd.read_csv(path).drop(columns=[target]).head(20)
    out = P.predict(X)
    assert len(out) == 20 and out["prediction"].notna().all()

    import kits.ml_adapters as ma
    ma.ART = Path(cfg.paths.artifacts)
    ad = ma.TabularPipelineAdapter(Path(cfg.paths.artifacts) / "model.joblib")
    one = ad.predict_one(X.iloc[0].to_dict())
    assert one["risk_tier"] in ("HIGH", "MEDIUM", "LOW") and one["top_drivers"]
    assert len(ad.predict_batch(X)) == 20

    from streamlit.testing.v1 import AppTest
    p = tmp / "cfg.yaml"
    p.write_text(yaml.safe_dump({k: dict(v) if isinstance(v, dict) else v for k, v in cfg.items()}), encoding="utf-8")
    old = os.environ.get("MVP_CONFIG")
    os.environ["MVP_CONFIG"] = str(p)
    try:
        at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120).run()
        assert not at.exception, at.exception
        at.button[0].click().run()
        [b for b in at.button if b.label == "Predict"][0].click().run()
        assert not at.exception, at.exception
        assert any("Prediction" in s.value for s in at.success)
    finally:
        os.environ.pop("MVP_CONFIG", None) if old is None else os.environ.__setitem__("MVP_CONFIG", old)
    return one


@pytest.mark.parametrize("metric", ["f1_macro", "roc_auc", "log_loss", "accuracy"])
def test_multiclass(tmp_path, metric):
    cfg, r, path, target = _run(tmp_path, "multiclass", metric)
    assert r["task"] == "classification" and len(r["classes"]) == 3
    assert r["metric"] == ("roc_auc_ovr" if metric == "roc_auc" else metric)
    one = _serve(cfg, path, target, tmp_path)
    assert one["task_type"] == "multiclass"


@pytest.mark.parametrize("metric,over", [
    ("f1", {"threshold__optimize": True}),
    ("roc_auc", {}),
    ("balanced_accuracy", {"split__group_column": "hospital"}),
])
def test_binary(tmp_path, metric, over):
    cfg, r, path, target = _run(tmp_path, "binary", metric, **over)
    if over.get("threshold__optimize"):
        assert r["threshold"] is not None and 0 < r["threshold"] < 1
    one = _serve(cfg, path, target, tmp_path)
    assert one["task_type"] == "binary" and 0 <= one["score"] <= 1


@pytest.mark.parametrize("metric,over", [
    ("rmse", {"preprocessing__log_target": True}),
    ("mae", {"preprocessing__clip_outliers": True}),
    ("r2", {"split__time_column": "visit_date"}),
])
def test_regression(tmp_path, metric, over):
    cfg, r, path, target = _run(tmp_path, "regression", metric, **over)
    assert r["task"] == "regression" and r["metric"] == metric
    one = _serve(cfg, path, target, tmp_path)
    assert one["task_type"] == "regression"
