"""DL app end-to-end: train tiny models of every NEW problem type into a temp artifacts dir, then drive each
mode of app/dl_app.py headlessly. Heavy (downloads small models): set RUN_DL_TESTS=1.

    $env:RUN_DL_TESTS=1; python -m pytest tests/test_dl_app.py -q
"""
from __future__ import annotations

import os
import sys
from argparse import Namespace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(os.environ.get("RUN_DL_TESTS") != "1", reason="set RUN_DL_TESTS=1")


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    """Train one tiny model per new type into a shared artifacts dir (the layout the app expects)."""
    tmp = tmp_path_factory.mktemp("dlapp")
    art = tmp / "artifacts"
    art.mkdir()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "dl"))
    sys.path.insert(0, str(ROOT / "scripts"))
    import train_all_models as T  # reuse the synthetic data builders by running each family into its own dir
    T.ROOT = ROOT
    T.save = lambda: None
    for fam in ("unsupervised", "forecasting", "recommender", "multilabel", "ner", "segmentation", "rag"):
        getattr(T, fam)(tmp)
    # each family wrote to tmp/<x>_art: merge them into one artifacts folder (the newest variant of each kept)
    import shutil
    for sub in tmp.iterdir():
        if sub.is_dir() and sub.name.endswith("_art"):
            for f in sub.iterdir():
                dst = art / f.name
                if f.is_dir():
                    shutil.copytree(f, dst, dirs_exist_ok=True)
                else:
                    shutil.copy2(f, dst)
    failed = [r for r in T.RESULTS if r["status"] != "PASS"]
    assert not failed, failed
    return art


MODES = {
    "Multi-label": lambda at: (at.text_area[0].input("goal team match vote election").run(), _click(at, "Predict labels")),
    "Entities (NER)": lambda at: (at.text_area[0].input("Sara Khan works at Engro in Quetta.").run(), _click(at, "Find entities")),
    "Segmentation": lambda at: None,
    "Forecast": lambda at: None,
    "Recommender": lambda at: None,
    "Document Q&A": lambda at: at.text_input[0].input("How long do I have to get a refund?").run(),
    "Clusters / anomalies": lambda at: None,
}


def _click(at, label):
    for b in at.button:
        if b.label == label:
            b.click().run()
            return


@pytest.mark.parametrize("mode", list(MODES))
def test_dl_app_mode(art, mode, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("MVP_ARTIFACTS", str(art))
    at = AppTest.from_file(str(ROOT / "app" / "dl_app.py"), default_timeout=300).run()
    assert not at.exception, at.exception
    radio = at.radio[0]
    assert mode in radio.options, f"{mode} not offered: {radio.options}"
    radio.set_value(mode).run()
    assert not at.exception, at.exception
    MODES[mode](at)
    assert not at.exception, at.exception
