"""Streamlit MVP for the deep-learning models: image classification (fine-tuned / embed / ONNX), object detection,
text (TF-IDF / embeddings / fine-tuned transformer) and audio.

python run.py dlapp     (or: streamlit run app/dl_app.py)
Only the modes whose model exists in artifacts/ are shown.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dl"))
ART = ROOT / "artifacts"

st.set_page_config(page_title="DL MVP", page_icon="🧠", layout="wide")
try:
    from src.config import load_config
    _p = load_config().get("project") or {}
    st.title(f"🧠 {_p.get('name', 'Deep-learning MVP')}")
    st.caption(_p.get("problem_statement", ""))
except Exception:
    st.title("🧠 Deep-learning MVP")


def jload(name):
    p = ART / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


modes = []
if (ART / "image_model.pt").exists() or (ART / "image_embed_model.joblib").exists():
    modes.append("Image")
if (ART / "model.onnx").exists() and (ART / "vision_metadata.json").exists():
    modes.append("Image (ONNX)")
if (ART / "detector.pt").exists():
    modes.append("Object detection")
if (ART / "text_model.joblib").exists() or (ART / "text_finetuned").exists():
    modes.append("Text")
if (ART / "audio_model.joblib").exists():
    modes.append("Audio")
if not modes:
    st.error("No DL model in artifacts/. Train one with dl/image_classifier.py, dl/object_detection.py, "
             "dl/text_classifier.py or dl/audio_classifier.py.")
    st.stop()
mode = st.radio("Model", modes, horizontal=True)


def show_probs(probs: dict):
    if probs:
        st.bar_chart(pd.Series(probs, name="probability").astype(float).sort_values(ascending=False))


def metric_strip(m: dict, keys):
    shown = [(k, m[k]) for k in keys if k in m]
    if shown:
        cols = st.columns(len(shown))
        for c, (k, v) in zip(cols, shown):
            c.metric(k, f"{v:.4f}" if isinstance(v, float) else str(v))


# ------------------------------------------------------------------ image
if mode == "Image":
    from image_classifier import ImagePredictor
    from PIL import Image

    @st.cache_resource
    def ip():
        return ImagePredictor()

    m = jload("image_metrics.json")
    metric_strip(m, ["mode", "arch", "params_millions", "cv_f1_macro", "best_val_f1_macro"])
    for f in st.file_uploader("Upload image(s)", type=["png", "jpg", "jpeg", "bmp", "webp"], accept_multiple_files=True) or []:
        img = Image.open(f)
        r = ip().predict(img)
        a, b = st.columns([1, 2])
        a.image(img, caption=f.name, width="stretch")
        with b:
            st.success(f"### {r['prediction']}")
            show_probs(r["probabilities"])
    fig = ROOT / "reports" / "figures" / "image_training.png"
    if fig.exists():
        st.image(str(fig), caption="Training history")

elif mode == "Image (ONNX)":
    from kits.ml_adapters import ONNXVisionAdapter

    @st.cache_resource
    def ov():
        return ONNXVisionAdapter()

    vm = jload("vision_metadata.json")
    metric_strip(vm, ["model_name", "size_mb", "img_size"])
    for f in st.file_uploader("Upload image(s)", type=["png", "jpg", "jpeg", "bmp", "webp"],
                              accept_multiple_files=True, key="onnx_up") or []:
        r = ov().predict_image_bytes(f.getvalue())
        a, b = st.columns([1, 2])
        a.image(f, caption=f.name, width="stretch")
        with b:
            st.success(f"### {r['prediction_label']}  ({r['score']:.1%})")
            st.caption(f"{r['latency_ms']} ms · risk {r['risk_tier']} · {r['recommended_action']}")
            show_probs(r["probabilities"])

# ------------------------------------------------------------------ detection
elif mode == "Object detection":
    from object_detection import Detector
    from PIL import Image

    m = jload("detector_metrics.json")
    metric_strip(m, ["model", "params_millions", "mAP50", "mAP50_95", "precision", "recall"])
    conf = st.slider("Confidence threshold (display only)", 0.05, 0.95, 0.25, 0.05)

    @st.cache_resource
    def det(c):
        return Detector(conf=c)

    for f in st.file_uploader("Upload image(s)", type=["png", "jpg", "jpeg", "bmp", "webp"], accept_multiple_files=True,
                              key="det_up") or []:
        img = Image.open(f).convert("RGB")
        annotated, dets = det(conf).predict(img)
        a, b = st.columns([3, 2])
        a.image(annotated, caption=f.name, width="stretch")
        with b:
            st.success(f"### {len(dets)} object(s)")
            if dets:
                d = pd.DataFrame(dets)
                st.bar_chart(d["class"].value_counts())
                st.dataframe(d, width="stretch", hide_index=True)
    for f in sorted((ROOT / "reports" / "figures").glob("det_*.png")):
        st.image(str(f), caption=f.stem)

# ------------------------------------------------------------------ text
elif mode == "Text":
    from text_classifier import TextPredictor

    @st.cache_resource
    def tp():
        return TextPredictor()

    m = jload("text_metrics.json")
    metric_strip(m, ["method", "model", "encoder", "cv_f1_macro", "holdout_f1_macro", "eval_f1_macro", "holdout_rmse", "eval_rmse"])
    txt = st.text_area("Enter text", height=150)
    if st.button("Predict", type="primary") and txt.strip():
        r = tp().predict([txt])[0]
        st.success(f"### {r['prediction']}")
        show_probs({k: float(v) for k, v in r["probabilities"].items()})
    up = st.file_uploader("…or batch CSV", type=["csv"])
    if up:
        df = pd.read_csv(up)
        col = st.selectbox("Text column", df.columns)
        res = tp().predict(df[col].astype(str).tolist())
        df["prediction"] = [r["prediction"] for r in res]
        st.dataframe(df, width="stretch")
        st.download_button("Download", df.to_csv(index=False), "predictions.csv")

# ------------------------------------------------------------------ audio
elif mode == "Audio":
    import io
    from audio_classifier import AudioPredictor, load_audio

    @st.cache_resource
    def apred():
        return AudioPredictor()

    m = jload("audio_metrics.json")
    metric_strip(m, ["method", "encoder", "cv_f1_macro", "holdout_f1_macro", "holdout_acc"])
    for f in st.file_uploader("Upload audio", type=["wav", "mp3", "flac", "ogg", "m4a"], accept_multiple_files=True) or []:
        st.audio(f)
        y = load_audio(io.BytesIO(f.getvalue()))
        r = apred().predict(y)
        st.success(f"### {f.name}: {r['prediction']}")
        show_probs(r["probabilities"])
