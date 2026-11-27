"""Deep-learning templates smoke tests (write to a temp dir, never touch artifacts/).

Fast, offline (always run):   text TF-IDF, audio hand-crafted features
Heavier (download weights; GPU recommended):  set RUN_DL_TESTS=1
    image embed (DINOv2) + ViT fine-tune + ONNX parity, text embed, transformer fine-tune, YOLO detection.
    PowerShell:  $env:RUN_DL_TESTS=1; python -m pytest tests/test_dl.py -q
"""
from __future__ import annotations

import os
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dl"))
def _need(script):
    return pytest.mark.skipif(not (ROOT / "dl" / script).exists(), reason=f"dl/{script} removed")


HEAVY = pytest.mark.skipif(os.environ.get("RUN_DL_TESTS") != "1", reason="set RUN_DL_TESTS=1 for heavy DL tests")


@pytest.fixture
def text_csv(tmp_path):
    from scripts.make_demo_data import _text
    df, _ = _text(400)
    p = tmp_path / "text.csv"
    df.to_csv(p, index=False)
    return p


def _patch(mod, tmp):
    mod.ART = tmp
    return mod


@_need("text_classifier.py")
def test_text_tfidf(text_csv, tmp_path):
    import text_classifier as tc
    _patch(tc, tmp_path)
    a = Namespace(csv=str(text_csv), text="review", label="sentiment", task="classification")
    tc.tfidf(a)
    r = tc.TextPredictor().predict(["terrible broken refund", "great love perfect"])
    assert [x["prediction"] for x in r] == ["negative", "positive"]


@_need("audio_classifier.py")
def test_audio_features(tmp_path):
    import soundfile as sf
    import audio_classifier as ac
    _patch(ac, tmp_path)
    rng = np.random.default_rng(0)
    for cls, f in (("low", 220), ("high", 880)):
        (tmp_path / "a" / cls).mkdir(parents=True)
        for i in range(12):
            t = np.arange(16000) / 16000
            sf.write(tmp_path / "a" / cls / f"{i}.wav", (0.5 * np.sin(2 * np.pi * f * t) + 0.05 * rng.normal(size=t.size)).astype("float32"), 16000)
    ac.features(Namespace(data=str(tmp_path / "a"), csv=None, audio_dir=None))
    assert ac.AudioPredictor().predict(str(tmp_path / "a" / "high" / "0.wav"))["prediction"] == "high"


def _shapes(root: Path, n=24):
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(0)
    for cls in ("circle", "square"):
        (root / "train" / cls).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            im = Image.fromarray((rng.random((96, 96, 3)) * 60 + 100).astype("uint8"))
            x, y, s = (int(v) for v in rng.integers(10, 50, 3))
            (ImageDraw.Draw(im).ellipse if cls == "circle" else ImageDraw.Draw(im).rectangle)(
                [x, y, x + s, y + s], fill=(200, 30, 30))
            im.save(root / "train" / cls / f"{i}.png")


@HEAVY
@_need("image_classifier.py")
def test_image_embed_finetune_onnx(tmp_path):
    import image_classifier as ic
    from PIL import Image
    _patch(ic, tmp_path)
    _shapes(tmp_path / "img")
    base = dict(data=str(tmp_path / "img"), csv=None, img_dir=None, fname_col=None, label_col=None, size=224, bs=16,
                lr=1e-3, head_epochs=1, epochs=2, patience=3, workers=0)
    ic.embed(Namespace(arch="dinov2_small", **base))
    ic.train(Namespace(arch="vit_tiny", **base))
    ic.export_onnx()
    import kits.ml_adapters as ma
    v = ma.ONNXVisionAdapter(tmp_path / "model.onnx", tmp_path / "vision_metadata.json")
    img = tmp_path / "img" / "train" / "square" / "0.png"
    onnx_p = v.predict_image_bytes(img.read_bytes())["probabilities"]
    torch_p = ic.ImagePredictor().predict(Image.open(img))["probabilities"]
    assert abs(onnx_p["square"] - torch_p["square"]) < 0.05


@HEAVY
@_need("text_classifier.py")
def test_text_embed_and_finetune(text_csv, tmp_path):
    import text_classifier as tc
    _patch(tc, tmp_path)
    tc.embed(Namespace(csv=str(text_csv), text="review", label="sentiment", task="classification", encoder="minilm"))
    tc.finetune(Namespace(csv=str(text_csv), text="review", label="sentiment", task="classification",
                          model="distilbert", epochs=1, lr=5e-5, bs=16, grad_accum=1, max_len=64))
    assert tc.TextPredictor().predict(["terrible broken"])[0]["prediction"] in ("negative", "positive")


@HEAVY
@_need("object_detection.py")
def test_yolo_detection(tmp_path, monkeypatch):
    import object_detection as od
    _patch(od, tmp_path)
    monkeypatch.chdir(tmp_path)  # ultralytics downloads coco8 + weights relative to cwd
    od.train(Namespace(data="coco8.yaml", model="yolo11n", epochs=1, imgsz=320, bs=8, patience=5))
    assert (tmp_path / "detector_metrics.json").exists()
