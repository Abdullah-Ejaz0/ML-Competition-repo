"""'Removing / switching models must not brick anything' tests:  python -m pytest tests/test_robustness.py -q

Simulates competition-day edits: deleting config keys/sections, removing or misspelling candidate models,
an uninstalled package, deleting a model from src/models.py, switching task (classification -> regression) in the
same artifacts folder, deleting kits/, and wiping artifacts (reset). Everything runs in temp dirs.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.test_smoke import _cfg  # noqa: E402


def _train(cfg):
    from src.train import train
    return train(cfg)


def test_config_with_deleted_sections_falls_back_to_defaults(tmp_path):
    from src.config import load_config
    p = tmp_path / "mini.yaml"
    p.write_text(yaml.safe_dump({"data": {"train_path": "data/demo_clf_train.csv", "target": "churn"}, "app": None}))
    cfg = load_config(p)
    # sections that were deleted entirely still exist with defaults
    assert cfg.models.get("candidates") and cfg.split.get("cv_folds") and "optimize" in cfg.threshold
    assert cfg.app.get("high_risk_threshold") == 0.7          # empty "app:" -> defaults kept
    assert cfg.data.target == "churn"                          # user value wins


def test_unknown_removed_and_duplicate_candidates(tmp_path, caplog):
    cfg = _cfg("clf", tmp_path)
    cfg["models"].update({"candidates": ["dummy", "ghost_model", "linear", "linear"], "tune_top_k": 5, "ensemble": True})
    r = _train(cfg)
    lb = pd.read_csv(Path(cfg.paths.reports) / "leaderboard.csv")
    assert "ghost_model" not in set(lb.model) and r["selected_model"].startswith("linear")
    assert "ghost_model" in caplog.text


def test_single_model_without_dummy(tmp_path):
    cfg = _cfg("reg", tmp_path)
    cfg["models"].update({"candidates": ["random_forest"], "tune_top_k": 3, "ensemble": True})
    r = _train(cfg)
    assert r["dummy_cv"] is None and r["selected_model"].startswith("random_forest")


def test_empty_candidates_gives_clear_error(tmp_path):
    cfg = _cfg("clf", tmp_path)
    cfg["models"]["candidates"] = []
    with pytest.raises(ValueError, match="No usable models"):
        _train(cfg)


def test_uninstalled_package_and_deleted_model(tmp_path, monkeypatch):
    from src import models as Z
    monkeypatch.setattr(Z, "has", lambda pkg: pkg != "lightgbm")       # pretend lightgbm was uninstalled
    monkeypatch.delitem(Z.MODELS, "xgboost")                            # pretend xgboost was deleted from code
    cfg = _cfg("clf", tmp_path)
    cfg["models"]["candidates"] = ["dummy", "lightgbm", "xgboost", "extra_trees"]
    _train(cfg)
    models = set(pd.read_csv(Path(cfg.paths.reports) / "leaderboard.csv").model)
    assert "lightgbm" not in models and "xgboost" not in models and "extra_trees" in models


def _write_cfg(cfg, tmp: Path) -> Path:
    d = {k: dict(v) if isinstance(v, dict) else v for k, v in cfg.items()}
    p = tmp / "cfg.yaml"
    p.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    return p


def _app_ok(cfg_path: Path, block_kits=False):
    from streamlit.testing.v1 import AppTest
    old_env, old_mod = os.environ.get("MVP_CONFIG"), sys.modules.get("kits.ml_adapters", "absent")
    os.environ["MVP_CONFIG"] = str(cfg_path)
    if block_kits:
        sys.modules["kits.ml_adapters"] = None  # makes `import kits.ml_adapters` raise ImportError
    try:
        at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120).run()
        assert not at.exception, at.exception
        if any(b.label == "Predict" for b in at.button):
            at.button[0].click().run()
            [b for b in at.button if b.label == "Predict"][0].click().run()
            assert not at.exception, at.exception
            return [s.value for s in at.success]
        return [e.value for e in at.error]
    finally:
        if old_env is None:
            os.environ.pop("MVP_CONFIG", None)
        else:
            os.environ["MVP_CONFIG"] = old_env
        if block_kits:
            if old_mod == "absent":
                sys.modules.pop("kits.ml_adapters", None)
            else:
                sys.modules["kits.ml_adapters"] = old_mod


def test_switch_task_in_same_artifacts_and_app_survives(tmp_path):
    from src.inference import Predictor
    cfg = _cfg("clf", tmp_path)
    _train(cfg)
    assert Predictor(Path(cfg.paths.artifacts) / "model.joblib").task == "classification"
    assert _app_ok(_write_cfg(cfg, tmp_path))                          # app predicts on the clf model

    cfg2 = _cfg("reg", tmp_path)                                       # same tmp -> same artifacts dir
    _train(cfg2)
    P = Predictor(Path(cfg2.paths.artifacts) / "model.joblib")
    assert P.task == "regression" and "price" == P.meta["target"]
    out = _app_ok(_write_cfg(cfg2, tmp_path), block_kits=True)         # regression model AND kits/ deleted
    assert out and "Prediction" in out[0]


def test_app_after_reset_shows_message_not_crash(tmp_path):
    cfg = _cfg("clf", tmp_path)                                         # no training -> empty artifacts
    msgs = _app_ok(_write_cfg(cfg, tmp_path))
    assert any("No trained model" in m for m in msgs)
