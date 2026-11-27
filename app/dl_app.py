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
ART = Path(__import__("os").environ.get("MVP_ARTIFACTS", ROOT / "artifacts"))  # override for tests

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
if (ART / "multilabel_model.joblib").exists() or (ART / "multilabel_hf").exists():
    modes.append("Multi-label")
if (ART / "ner_model").exists():
    modes.append("Entities (NER)")
if (ART / "seg_model").exists():
    modes.append("Segmentation")
if (ART / "forecast_model.joblib").exists():
    modes.append("Forecast")
if (ART / "recommender.joblib").exists():
    modes.append("Recommender")
if (ART / "rag.faiss").exists():
    modes.append("Document Q&A")
if (ART / "unsupervised.joblib").exists():
    modes.append("Clusters / anomalies")
if not modes:
    st.error("No model in artifacts/ yet. Train one with a script in dl/ (image_classifier, object_detection, "
             "text_classifier, audio_classifier, multilabel, ner, segmentation, forecasting, recommender, rag_qa, "
             "unsupervised).")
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

# ------------------------------------------------------------------ multi-label
elif mode == "Multi-label":
    from multilabel import MultiLabelPredictor

    @st.cache_resource
    def mlp():
        return MultiLabelPredictor()

    m = jload("multilabel_metrics.json")
    h = m.get("holdout", {})
    metric_strip({"method": m.get("method"), **{k: h[k] for k in ("micro_f1", "macro_f1", "hamming_loss") if k in h}},
                 ["method", "micro_f1", "macro_f1", "hamming_loss"])
    txt = st.text_area("Text", height=120)
    if st.button("Predict labels", type="primary") and txt.strip():
        r = mlp().predict([txt])[0]
        st.success("### " + (" · ".join(r["labels"]) or "no label above its threshold"))
        show_probs(r["probabilities"])
    if h.get("per_label_f1"):
        with st.expander("Per-label F1 (holdout)"):
            st.bar_chart(pd.Series(h["per_label_f1"]))

# ------------------------------------------------------------------ NER
elif mode == "Entities (NER)":
    import html
    from ner import NERPredictor

    @st.cache_resource
    def nerp():
        return NERPredictor()

    m = jload("ner_metrics.json")
    h = m.get("holdout", {})
    metric_strip({"model": m.get("model"), **{k: h[k] for k in ("entity_precision", "entity_recall", "entity_f1") if k in h}},
                 ["model", "entity_precision", "entity_recall", "entity_f1"])
    txt = st.text_area("Text", height=120)
    if st.button("Find entities", type="primary") and txt.strip():
        ents = nerp().predict(txt)
        colors = ["#fde68a", "#bfdbfe", "#bbf7d0", "#fecaca", "#ddd6fe", "#fed7aa"]
        types = sorted({e["entity"] for e in ents})
        out, last = "", 0
        for e in sorted(ents, key=lambda e: e["start"]):
            c = colors[types.index(e["entity"]) % len(colors)]
            out += html.escape(txt[last:e["start"]]) + (f'<mark style="background:{c};padding:2px 4px;border-radius:4px">'
                                                        f'{html.escape(txt[e["start"]:e["end"]])} <b>{e["entity"]}</b></mark>')
            last = e["end"]
        st.markdown(out + html.escape(txt[last:]), unsafe_allow_html=True)
        if ents:
            st.dataframe(pd.DataFrame(ents), width="stretch", hide_index=True)
    if h.get("per_type_f1"):
        st.bar_chart(pd.Series(h["per_type_f1"]))

# ------------------------------------------------------------------ segmentation
elif mode == "Segmentation":
    from PIL import Image
    from segmentation import SegPredictor

    @st.cache_resource
    def segp():
        return SegPredictor()

    m = jload("seg_metrics.json")
    bv = m.get("best_val", {})
    metric_strip({"model": m.get("model"), "mIoU": bv.get("mIoU"), "mDice": bv.get("mDice"),
                  "pixel_accuracy": bv.get("pixel_accuracy")}, ["model", "mIoU", "mDice", "pixel_accuracy"])
    for f in st.file_uploader("Upload image(s)", type=["png", "jpg", "jpeg", "tif", "bmp"], accept_multiple_files=True,
                              key="seg_up") or []:
        img = Image.open(f)
        _, overlay, frac = segp().predict(img)
        a_, b_ = st.columns(2)
        a_.image(img, caption=f.name, width="stretch")
        b_.image(overlay, caption="predicted mask", width="stretch")
        st.bar_chart(pd.Series(frac, name="% of pixels"))
    if bv.get("per_class_IoU"):
        with st.expander("Per-class IoU (validation)"):
            st.bar_chart(pd.Series(bv["per_class_IoU"]))

# ------------------------------------------------------------------ forecasting
elif mode == "Forecast":
    from forecasting import ForecastPredictor

    @st.cache_resource
    def fcp():
        return ForecastPredictor()

    m = jload("forecast_metrics.json")
    st.caption(f"Selected model: **{m.get('best')}** · horizon {m.get('horizon')} · freq {m.get('freq')} · "
               f"{m.get('n_series')} series · rolling-origin backtest over {m.get('folds')} folds")
    if m.get("backtest"):
        st.dataframe(pd.DataFrame(m["backtest"]).T.round(4), width="stretch")
    P = fcp()
    a_ = P.a
    h = st.slider("Horizon", 1, max(60, a_.horizon * 2), a_.horizon)
    fc = P.forecast(h)
    hist = P.b["history"]
    series = sorted(fc[a_.id].unique())
    sid = st.selectbox("Series", series) if len(series) > 1 else series[0]
    past = hist[hist[a_.id] == sid].tail(max(60, h * 3)).set_index(a_.date)[a_.target].rename("history")
    fut = fc[fc[a_.id] == sid].set_index(a_.date)["forecast"]
    st.line_chart(pd.concat([past, fut], axis=1))
    st.download_button("Download forecast CSV", fc.to_csv(index=False), "forecast.csv")

# ------------------------------------------------------------------ recommender
elif mode == "Recommender":
    from recommender import Recommender

    @st.cache_resource
    def recp():
        return Recommender()

    m = jload("recommender_metrics.json")
    if m.get("task") == "rank":
        st.caption(f"Selected **{m['best']}** by NDCG@{m['k']} on a per-user holdout")
        st.dataframe(pd.DataFrame(m["metrics"]).T.round(4), width="stretch")
    else:
        metric_strip({"RMSE MF": m.get("rmse_mf"), "RMSE baseline": m.get("rmse_baseline")}, ["RMSE MF", "RMSE baseline"])
    R = recp()
    users = list(R.idx.users)[:2000]
    c1, c2 = st.columns([2, 1])
    u = c1.selectbox("User", users) if users else c1.text_input("User id")
    k = c2.slider("How many", 3, 30, 10)
    a_, b_ = st.columns(2)
    a_.write("**Recommended**")
    a_.dataframe(pd.DataFrame(R.recommend(u, k)), width="stretch", hide_index=True)
    b_.write("**Already interacted with**")
    b_.dataframe(pd.DataFrame({"item": R.history(u)[:50]}), width="stretch", hide_index=True)

# ------------------------------------------------------------------ RAG
elif mode == "Document Q&A":
    from rag_qa import RAG

    @st.cache_resource
    def ragp(llm):
        return RAG(llm=llm)

    m = jload("rag_metrics.json")
    if m:
        metric_strip(m, [k for k in m if k.startswith("retrieval_hit")] + ["exact_match", "token_f1"])
    c1, c2 = st.columns([1, 1])
    how = c1.radio("Answer with", ["extractive (quotes the documents)", "generate (local LLM)"], horizontal=True)
    llm = c2.selectbox("LLM", ["qwen_0.5b", "qwen_1.5b"]) if how.startswith("generate") else "qwen_0.5b"
    q = st.text_input("Ask a question about the documents")
    if q:
        r = ragp(llm)
        out = r.extractive(q) if how.startswith("extractive") else r.generate(q)
        st.success(out["answer"])
        with st.expander("Sources (retrieved passages)"):
            for i, p_ in enumerate(out["passages"], 1):
                st.markdown(f"**[{i}] {p_['source']}** · score {p_['score']:.3f}")
                st.caption(p_["text"][:600])
    with st.expander("Summarise a text"):
        t = st.text_area("Paste text", height=150, key="sum_txt")
        if st.button("Summarise") and t.strip():
            st.write(ragp(llm).summarize(t))

# ------------------------------------------------------------------ unsupervised
elif mode == "Clusters / anomalies":
    from unsupervised import UnsupervisedPredictor

    m = jload("unsupervised_metrics.json")
    if m.get("kind") == "cluster":
        metric_strip({"method": m["method"], "k": m["k"], "silhouette": m["silhouette"]}, ["method", "k", "silhouette"])
        st.dataframe(pd.DataFrame(m["profiles"]).T, width="stretch")
        fig = ROOT / "reports" / "figures" / "clusters_pca.png"
    else:
        metric_strip({"method": m.get("method"), "flagged": m.get("n_flagged"), "contamination": m.get("contamination")},
                     ["method", "flagged", "contamination"])
        if m.get("eval_with_labels"):
            st.dataframe(pd.DataFrame(m["eval_with_labels"]).T.round(4), width="stretch")
        fig = ROOT / "reports" / "figures" / "anomalies_pca.png"
    if fig.exists():
        st.image(str(fig))
    up = st.file_uploader("Score new rows (CSV)", type=["csv"], key="uns_up")
    if up:
        res = UnsupervisedPredictor().assign(pd.read_csv(up))
        st.dataframe(res.sort_values("anomaly_score", ascending=False) if "anomaly_score" in res else res, width="stretch")
        st.download_button("Download", res.to_csv(index=False), "scored.csv")
