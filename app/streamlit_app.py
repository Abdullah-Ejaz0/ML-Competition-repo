"""Streamlit MVP — auto-generated from the trained model's schema.

python run.py app      (or: streamlit run app/streamlit_app.py)

Tabs: Predict (form) · Batch (CSV upload/download) · Model performance · Explainability · Data insights · About
Rename labels / add domain copy in the CUSTOMISE block. Everything else adapts to whatever dataset you trained on.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.inference import Predictor  # noqa: E402
try:  # shared domain hooks (also used by the web MVP); the app still works if kits/ is deleted
    from kits.ml_adapters import compute_risk_tier as _tier, recommend_action as _action  # noqa: E402
except Exception:  # pragma: no cover
    def _tier(task, score, label=None, a=None):
        a = a or {}
        if score is None or task != "binary":
            return "LOW"
        return "HIGH" if score >= a.get("high_risk_threshold", 0.7) else             "MEDIUM" if score >= a.get("medium_risk_threshold", 0.4) else "LOW"

    def _action(task, risk, label):
        return {"HIGH": "Prioritise this case for review.", "MEDIUM": "Borderline: double-check.",
                "LOW": "Routine handling."}.get(risk, "")

# ============================== CUSTOMISE =====================================
APP_ICON = "🤖"
PREDICT_BUTTON = "Predict"
# Friendly labels for raw column names, e.g. {"tenure_months": "Months as customer"}
FIELD_LABELS: dict[str, str] = {}
# Optional business interpretation of each predicted class, e.g. {"yes": "⚠ Likely to churn — offer discount"}
CLASS_MESSAGES: dict[str, str] = {}


# Risk tiers + recommended actions are shared with the web MVP:
#   EDIT compute_risk_tier() / recommend_action() in kits/ml_adapters.py
# ==============================================================================

st.set_page_config(page_title="ML MVP", page_icon=APP_ICON, layout="wide")
cfg = load_config()
ART, REP = Path(cfg.paths.artifacts), Path(cfg.paths.reports)


@st.cache_resource
def get_predictor(mtime: float):
    return Predictor(ART / "model.joblib")


def load_metrics():
    p = ART / "metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


model_path = ART / "model.joblib"
if not model_path.exists():
    st.error("No trained model found. Run `python run.py train` first.")
    st.stop()
P = get_predictor(model_path.stat().st_mtime)
M = load_metrics() or {}

# ------------------------------------------------------------------ header
st.title(f"{APP_ICON} {cfg.project.get('name', 'ML MVP')}")
st.caption(cfg.project.get("problem_statement", ""))
c = st.columns(5)
c[0].metric("Model", M.get("selected_model", P.meta.get("model_name", "?")))
c[1].metric(f"Holdout {M.get('metric', '')}", f"{M.get('holdout_score', float('nan')):.4f}")
c[2].metric("CV score", f"{M.get('cv_mean', float('nan')):.4f}", f"± {M.get('cv_std', 0):.4f}", delta_color="off")
c[3].metric("Latency / row", f"{M.get('latency_ms_per_row', 0):.3f} ms")
c[4].metric("Model size", f"{M.get('model_size_mb', 0)} MB")

tabs = st.tabs(["🔮 Predict", "📦 Batch", "🗂 History", "📊 Performance", "🧠 Explain", "🔍 Data insights", "ℹ About"])
APP = cfg.get("app") or {}


def positive_class():
    pc = APP.get("positive_class")
    if pc is not None and str(pc) in P.classes:
        return str(pc)
    if len(P.classes) == 2:  # default: the minority (rarer) class is usually the "alert" class
        cc = (M.get("holdout_metrics") or {}).get("per_class") or {}
        sup = {c: cc[c]["support"] for c in P.classes if c in cc}
        return min(sup, key=sup.get) if len(sup) == 2 else P.classes[1]
    return None


def task_kind() -> str:
    return "regression" if P.task == "regression" else ("binary" if len(P.classes) == 2 else "multiclass")


def risk_tier(probs: dict, pred=None) -> str | None:
    t = task_kind()
    if t == "binary":
        pc = positive_class()
        return _tier(t, probs[pc], pred, APP) if pc in probs else None
    if t == "multiclass":
        return _tier(t, max(probs.values()), pred, APP) if probs else None
    return _tier(t, float(pred), pred, APP) if pred is not None else None


def recommend_action(pred, probs: dict, risk: str | None) -> str | None:
    return _action(task_kind(), risk or "LOW", pred)


def risk_note(probs: dict) -> str:
    pc = positive_class()
    if pc and pc in probs:
        return f" (P({pc}) = {probs[pc]:.1%})"
    return f" (confidence {max(probs.values()):.1%})" if probs else ""


def _coerce(info: dict, v):
    """Preset / stored value -> the type the widget expects (None/NaN -> column default)."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return _default(info)
    k = info["kind"]
    if k == "numeric":
        return int(round(float(v))) if info.get("is_int") else float(v)
    if k == "categorical":
        return str(v) if (str(v) in info["options"] or len(info["options"]) > 50) else _default(info)
    if k == "date":
        try:
            return pd.to_datetime(v).date()
        except Exception:
            return _default(info)
    return str(v)


def load_preset(row: dict):
    """Widget values are passed via value= (Streamlit shows 0 in the browser if a number_input's value only lives in
    session_state). Loading a preset stores the values and bumps a version so fresh widgets pick them up."""
    st.session_state["form_vals"] = {c: _coerce(i, row.get(c)) for c, i in P.schema.items()}
    st.session_state["form_ver"] = st.session_state.get("form_ver", 0) + 1


def _default(info: dict):
    k = info["kind"]
    if k == "numeric":
        return int(info["median"]) if info.get("is_int") else float(info["median"])
    if k == "categorical":
        return info["mode"] if (info["mode"] in info["options"] or len(info["options"]) > 50) else info["options"][0]
    if k == "date":
        return pd.to_datetime(info.get("max") or "today").date()
    return info.get("example", "")


def widget(col: str, info: dict, key: str, value):
    label = FIELD_LABELS.get(col, col)
    k = info["kind"]
    if k == "numeric":
        lo, hi = info["min"], info["max"]
        return st.number_input(label, value=value, step=1 if info.get("is_int") else None, key=key,
                               help=f"range in data: {lo:g} – {hi:g}")
    if k == "categorical":
        opts = info["options"]
        if len(opts) > 50:
            return st.text_input(label, value=str(value), key=key)
        return st.selectbox(label, opts, index=opts.index(value) if value in opts else 0, key=key)
    if k == "text":
        return st.text_area(label, value=str(value), key=key)
    if k == "date":
        return str(st.date_input(label, value=value, key=key))
    return st.text_input(label, value=str(value), key=key)


# ------------------------------------------------------------------ predict
with tabs[0]:
    st.subheader("Single prediction")
    schema = P.schema
    if P.presets:
        st.caption("One-click demo cases (real holdout rows):")
        bcols = st.columns(len(P.presets))
        for bc, (name, prow) in zip(bcols, P.presets.items()):
            bc.button(name, on_click=load_preset, args=(prow,), width="stretch")
    with st.form("predict"):
        cols = st.columns(3)
        row = {}
        for i, (col, info) in enumerate(schema.items()):
            with cols[i % 3]:
                vals = st.session_state.get("form_vals") or {}
                ver = st.session_state.get("form_ver", 0)
                row[col] = widget(col, info, f"w_{col}_{ver}", vals.get(col, _default(info)))
        go = st.form_submit_button(PREDICT_BUTTON, type="primary", width="stretch")
    if go:
        out = P.predict(pd.DataFrame([row]))
        pred = out["prediction"].iloc[0]
        probs = {c.replace("proba_", ""): float(out[c].iloc[0]) for c in out.columns if c.startswith("proba_")}
        risk = risk_tier(probs, pred)
        action = recommend_action(pred, probs, risk)
        left, right = st.columns([1, 2])
        with left:
            st.success(f"### Prediction: **{pred if P.task == 'classification' else f'{pred:,.4f}'}**")
            if risk:
                {"HIGH": st.error, "MEDIUM": st.warning, "LOW": st.info}[risk](
                    f"Risk tier: **{risk}**{risk_note(probs)}")
            if str(pred) in CLASS_MESSAGES:
                st.info(CLASS_MESSAGES[str(pred)])
            if action:
                st.markdown(f"**Recommended action:** {action}")
            if "confidence" in out:
                st.progress(float(out["confidence"].iloc[0]), text=f"confidence {out['confidence'].iloc[0]:.1%}")
            st.caption(f"inference: {P.last_latency_ms:.1f} ms")
        if APP.get("log_predictions", True):
            from src.history import log_prediction
            log_prediction(row, pred, out["confidence"].iloc[0] if "confidence" in out else None, risk)
        with right:
            pcols = [c for c in out.columns if c.startswith("proba_")]
            if pcols:
                probs = out[pcols].T.rename(columns={out.index[0]: "probability"})
                probs.index = [c.replace("proba_", "") for c in probs.index]
                st.bar_chart(probs)
        st.session_state["last_row"] = row
        with st.expander("Why this prediction? (SHAP)"):
            try:
                from src.explain import explain_row
                from src.data import load_train
                bg = load_train(cfg).drop(columns=[cfg.data.target]).head(300)
                cls = int(out[pcols].values.argmax()) if pcols else None
                ex = explain_row(P.pipeline, P._prepare(pd.DataFrame([row])), P._prepare(bg), class_idx=cls)
                st.bar_chart(ex.set_index("feature")["contribution"])
                st.dataframe(ex, width="stretch", hide_index=True)
            except Exception as e:
                st.caption(f"Explanation unavailable for this model type: {e}")

# ------------------------------------------------------------------ batch
with tabs[1]:
    st.subheader("Batch predictions")
    st.write("Upload a CSV / Excel file with the same columns as the training data (target column optional).")
    up = st.file_uploader("File", type=["csv", "xlsx", "xls", "parquet"])
    template = pd.DataFrame([{c: (i.get("median") if i["kind"] == "numeric" else i.get("mode", "")) for c, i in P.schema.items()}])
    st.download_button("Download input template", template.to_csv(index=False), "template.csv", "text/csv")
    if up:
        name = up.name.lower()
        df = pd.read_csv(up) if name.endswith(".csv") else pd.read_parquet(up) if name.endswith(".parquet") else pd.read_excel(up)
        out = P.predict(df)
        res = pd.concat([df.reset_index(drop=True), out.reset_index(drop=True)], axis=1)
        pc = positive_class()
        st.success(f"Predicted {len(res)} rows in {P.last_latency_ms:.0f} ms")
        if pc and f"proba_{pc}" in res:
            res["risk"] = [risk_tier({pc: p}) for p in res[f"proba_{pc}"]]
            k = st.columns(3)
            for kc, t in zip(k, ("HIGH", "MEDIUM", "LOW")):
                kc.metric(f"{t} risk", int((res["risk"] == t).sum()))
            only = st.multiselect("Show risk tiers (sorted by risk)", ["HIGH", "MEDIUM", "LOW"], default=["HIGH", "MEDIUM", "LOW"])
            view = res[res["risk"].isin(only)].sort_values(f"proba_{pc}", ascending=False)
            st.dataframe(view.head(500), width="stretch")
        if "risk" not in res:
            st.dataframe(res.head(500), width="stretch")
        if P.task == "classification":
            st.bar_chart(res["prediction"].astype(str).value_counts())
        else:
            st.bar_chart(pd.cut(res["prediction"], 20).value_counts().sort_index().rename(index=str))
        tgt = cfg.data.target
        if tgt in df.columns:  # live evaluation when labels are present
            from src.metrics import classification_report_dict, regression_report_dict
            if P.task == "classification":
                y = P.label_encoder.transform(df[tgt].astype(str))
                yp = P.label_encoder.transform(res["prediction"].astype(str))
                pc = [c for c in out.columns if c.startswith("proba_")]
                r = classification_report_dict(y, yp, out[pc].values if pc else None)
            else:
                r = regression_report_dict(df[tgt], res["prediction"])
            st.write("**Metrics on uploaded labelled data**")
            st.json({k: v for k, v in r.items() if not isinstance(v, (list, dict))})
        buf = io.StringIO()
        res.to_csv(buf, index=False)
        st.download_button("Download predictions", buf.getvalue(), "predictions.csv", "text/csv", type="primary")

# ------------------------------------------------------------------ history
with tabs[2]:
    from src.history import clear_history, load_history, update_status
    h = load_history()
    if h.empty:
        st.info("No predictions logged yet. Make one in the Predict tab.")
    else:
        a, b, c3 = st.columns(3)
        a.metric("Predictions logged", len(h))
        b.metric("Open cases", int((h.status == "new").sum()))
        if h.risk.notna().any():
            c3.metric("High-risk cases", int((h.risk == "HIGH").sum()))
        st.dataframe(h, width="stretch", hide_index=True)
        with st.form("status"):
            x, y, z = st.columns([1, 1, 2])
            rid = x.selectbox("Case id", h.id.tolist())
            stt = y.selectbox("Status", ["new", "reviewed", "action taken", "dismissed"])
            note = z.text_input("Note")
            if st.form_submit_button("Update case"):
                update_status(rid, stt, note)
                st.rerun()
        d1, d2 = st.columns(2)
        d1.download_button("Export history CSV", h.to_csv(index=False), "prediction_history.csv")
        if d2.button("Clear history"):
            clear_history()
            st.rerun()

# ------------------------------------------------------------------ performance
with tabs[3]:
    if not M:
        st.info("metrics.json not found")
    else:
        st.subheader("Model selection & generalisation")
        a, b, c3 = st.columns(3)
        a.metric("Train", f"{M['train_score']:.4f}")
        b.metric("Cross-validation", f"{M['cv_mean']:.4f} ± {M['cv_std']:.4f}")
        c3.metric("Holdout (unseen)", f"{M['holdout_score']:.4f}")
        st.info(f"**Fit diagnosis:** {M['fit_diagnosis']}  ·  CV: {M['cv']}  ·  metric: `{M['metric']}`")
        lb = REP / "leaderboard.csv"
        if lb.exists():
            st.write("**Leaderboard** (cross-validated on the training split)")
            st.dataframe(pd.read_csv(lb).drop(columns=["params"], errors="ignore"), width="stretch", hide_index=True)
        st.write("**Selected hyperparameters**")
        st.json(M.get("params") or {})
        st.write("**Holdout metrics**")
        st.dataframe(pd.DataFrame({k: [v] for k, v in M["holdout_metrics"].items() if not isinstance(v, (list, dict))}).T
                     .rename(columns={0: "value"}), width="stretch")
        figs = M.get("figures", {})
        order = ["leaderboard", "learning_curve", "confusion", "roc_pr", "calibration", "residuals"]
        cols = st.columns(2)
        i = 0
        for k in order:
            if k in figs and Path(figs[k]).exists():
                cols[i % 2].image(figs[k], caption=k.replace("_", " "))
                i += 1
        for f in sorted((REP / "figures").glob("optuna_*.png")):
            cols[i % 2].image(str(f), caption=f.stem)
            i += 1

# ------------------------------------------------------------------ explain
with tabs[4]:
    figs = M.get("figures", {})
    c1, c2 = st.columns(2)
    if "importance" in figs and Path(figs["importance"]).exists():
        c1.image(figs["importance"], caption="Permutation importance (holdout)")
    if "shap" in figs and Path(figs["shap"]).exists():
        c2.image(figs["shap"], caption="SHAP summary")
    if M.get("importance"):
        st.dataframe(pd.Series(M["importance"], name="importance").to_frame(), width="stretch")
    st.subheader("What-if analysis")
    if "last_row" in st.session_state:
        base_row = dict(st.session_state["last_row"])
        num = [c for c, i in P.schema.items() if i["kind"] == "numeric"]
        if num:
            feat = st.selectbox("Vary feature", num)
            info = P.schema[feat]
            import numpy as np
            grid = np.linspace(info["min"], info["max"], 30)
            rows = [dict(base_row, **{feat: v}) for v in grid]
            o = P.predict(pd.DataFrame(rows))
            ycol = [c for c in o.columns if c.startswith("proba_")]
            plot_df = pd.DataFrame({feat: grid})
            if ycol:
                for c in ycol:
                    plot_df[c] = o[c].values
            else:
                plot_df["prediction"] = o["prediction"].values
            st.line_chart(plot_df.set_index(feat))
    else:
        st.caption("Make a prediction in the Predict tab first, then vary one feature here.")

# ------------------------------------------------------------------ data insights
with tabs[5]:
    s = REP / "eda_summary.json"
    if s.exists():
        E = json.loads(s.read_text(encoding="utf-8"))
        a, b, c3, d = st.columns(4)
        a.metric("Rows", E["rows"])
        b.metric("Columns", E["columns"])
        c3.metric("Task", E["task"])
        d.metric("Imbalance" if "imbalance_ratio" in E else "Target skew", E.get("imbalance_ratio", E.get("target_skew")))
        if E.get("leakage_suspects"):
            st.warning(f"Leakage suspects: {E['leakage_suspects']}")
        cols = st.columns(2)
        for i, (k, f) in enumerate(E.get("figures", {}).items()):
            if Path(f).exists():
                cols[i % 2].image(f, caption=k)
        with st.expander("Full EDA summary"):
            st.json(E)
    else:
        st.info("Run `python run.py eda` to populate this tab.")

# ------------------------------------------------------------------ about
with tabs[6]:
    card = REP / "model_card.md"
    if card.exists():
        st.markdown(card.read_text(encoding="utf-8"))
    st.caption(f"Team: {cfg.project.get('team', '')} · model trained {P.meta.get('trained_at', '')}")
