"""Headless Streamlit check: python -m pytest tests/test_app.py -q
Requires a trained model in artifacts/ (run `python run.py train` first) — skipped otherwise."""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.skipif(not (ROOT / "artifacts" / "model.joblib").exists(), reason="no trained model")
def test_streamlit_app_runs_and_predicts():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    if at.button:  # click first preset button, then submit the form
        at.button[0].click().run()
        assert not at.exception, at.exception
    at.button(key="FormSubmitter:predict-Predict").click().run() if any(
        b.key == "FormSubmitter:predict-Predict" for b in at.button) else None
    assert not at.exception, at.exception
