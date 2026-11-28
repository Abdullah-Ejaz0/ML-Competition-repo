"""'Model quality' page of the FEEDER-24 app: every chart is drawn from out-of-fold (cross-validated) predictions
saved by `python run.py train` in artifacts/feeder24/diagnostics.joblib, so nothing here is scored on data the
model was trained on (except the explicitly labelled 'train fit' bars)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import f1_score, roc_curve

MODEL, BASE, ACCENT = "#2563eb", "#9ca3af", "#dc2626"


def _layout(fig, h=330, **kw):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.2), **kw)
    return fig


def _rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _rmse_by(df, key):
    e = df.assign(model=(df.y_mw - df.pred_mw) ** 2, base=(df.y_mw - df.base_mw) ** 2)
    return np.sqrt(e.groupby(key)[["model", "base"]].mean())


def render(diag: dict, metrics: dict):
    st.title("📊 Model quality: how well the three models work")
    st.caption("All numbers come from 6-fold month-grouped cross-validation (with a 7-day purge). Each prediction is "
               "made by a model that never saw that month. The test target days are Jul–Oct, so Jul–Oct 2025 is "
               "also reported on its own.")
    b, a, fit = diag["b"], diag["a"], diag["fit"]
    bcv, acv, cb = metrics.get("b_cv", {}), metrics.get("a_cv", {}), metrics.get("c_backtest", {})

    k = st.columns(4)
    k[0].metric("Demand RMSE (Task B)", f"{bcv.get('rmse', np.nan):.3f} MW",
                f"{bcv.get('rmse', np.nan) - metrics['b_baseline_7d_profile']['rmse']:.3f} vs 7-day profile",
                delta_color="inverse")
    k[1].metric("Trip AUC (Task A)", f"{acv.get('auc', np.nan):.3f}",
                f"{acv.get('auc', np.nan) - acv.get('auc_feeder_block_rate_baseline', np.nan):+.3f} vs trip-rate baseline")
    k[2].metric("Trip F1 at cut-off", f"{acv.get('f1', np.nan):.3f}", f"cut-off {diag['threshold']:.2f}", delta_color="off")
    k[3].metric("Shedding cost / station-day (Task C)", f"{cb.get('mean_cost', np.nan):.0f}",
                f"{cb.get('mean_cost', np.nan) - cb.get('shed_nothing_cost', np.nan):.0f} vs shedding nothing",
                delta_color="inverse")

    # ------------------------------------------------------------------ generalisation
    st.subheader("Does it generalise? Train fit vs cross-validation vs forward test")
    st.caption("Forward test: train only on data before March 2026 and score March–June 2026, the way the real "
               "test works (the target days come after all training data). If the model were overfitting, CV and "
               "forward scores would collapse compared with the train fit.")
    c1, c2 = st.columns(2)
    labels = ["Train fit", "Cross-validation", "Forward test"]
    with c1:
        vals = [fit.get("b_train_rmse"), fit.get("b_cv_rmse"), fit.get("b_forward_rmse")]
        fig = go.Figure(go.Bar(x=labels, y=vals, marker_color=[BASE, MODEL, MODEL],
                               text=[f"{v:.3f}" if v is not None else "n/a" for v in vals], textposition="outside"))
        if fit.get("b_forward_baseline_rmse"):
            fig.add_hline(y=fit["b_forward_baseline_rmse"], line_dash="dot", line_color=ACCENT,
                          annotation_text=f"7-day profile baseline (forward) {fit['b_forward_baseline_rmse']:.3f}")
        st.plotly_chart(_layout(fig, title="Task B demand: RMSE in MW (lower is better)",
                                yaxis=dict(rangemode="tozero")), width="stretch")
    with c2:
        vals = [fit.get("a_train_auc"), fit.get("a_cv_auc"), fit.get("a_forward_auc")]
        fig = go.Figure(go.Bar(x=labels, y=vals, marker_color=[BASE, MODEL, MODEL],
                               text=[f"{v:.3f}" if v is not None else "n/a" for v in vals], textposition="outside"))
        fig.add_hline(y=acv.get("auc_feeder_block_rate_baseline", 0.5), line_dash="dot", line_color=ACCENT,
                      annotation_text="feeder×block trip-rate baseline")
        st.plotly_chart(_layout(fig, title="Task A trip risk: ROC-AUC (higher is better)",
                                yaxis=dict(range=[0.5, 0.85])), width="stretch")

    # ------------------------------------------------------------------ Task B
    st.subheader("Task B: hourly demand forecast")
    c1, c2 = st.columns(2)
    with c1:
        g = _rmse_by(b, "hour")
        fig = go.Figure([go.Bar(x=g.index, y=g["base"], name="7-day same-hour profile", marker_color=BASE),
                         go.Bar(x=g.index, y=g["model"], name="Our model", marker_color=MODEL)])
        st.plotly_chart(_layout(fig, title="RMSE by hour of day (MW)", xaxis_title="Hour (PKT)", barmode="group"),
                        width="stretch")
    with c2:
        s = b.sample(min(5000, len(b)), random_state=0)
        mx = float(max(s.y_mw.max(), s.pred_mw.max()))
        fig = go.Figure([go.Scattergl(x=s.y_mw, y=s.pred_mw, mode="markers", marker=dict(size=3, color=MODEL, opacity=0.35),
                                      name="feeder-hours"),
                         go.Scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(color=ACCENT, dash="dot"), name="perfect")])
        st.plotly_chart(_layout(fig, title=f"Forecast vs actual (5,000 random feeder-hours), R² {metrics['b_cv']['r2']:.3f}",
                                xaxis_title="Actual MW", yaxis_title="Forecast MW"), width="stretch")
    c1, c2 = st.columns([3, 2])
    with c1:
        stations = sorted(b["station"].unique())
        cc = st.columns(2)
        stn = cc[0].selectbox("Station", stations, key="q_station")
        days = sorted(b.loc[b.date.dt.year.eq(2025) & b.date.dt.month.isin([7, 8, 9, 10]), "date"].unique())
        start = cc[1].selectbox("Week starting", days[::7], format_func=lambda d: pd.Timestamp(d).strftime("%d %b %Y"),
                                key="q_week")
        w = b[(b.station == stn) & (b.date >= start) & (b.date < pd.Timestamp(start) + pd.Timedelta(days=7))]
        w = w.groupby(["date", "hour"])[["y_mw", "pred_mw", "base_mw"]].sum().reset_index()
        w["ts"] = w["date"] + pd.to_timedelta(w["hour"], unit="h")
        fig = go.Figure([go.Scatter(x=w.ts, y=w.y_mw, name="Actual", line=dict(color="#111827", width=2)),
                         go.Scatter(x=w.ts, y=w.pred_mw, name="Our forecast", line=dict(color=MODEL)),
                         go.Scatter(x=w.ts, y=w.base_mw, name="7-day profile", line=dict(color=BASE, dash="dot"))])
        st.plotly_chart(_layout(fig, h=360, title=f"{stn}: station demand, actual vs forecast (out-of-fold)",
                                yaxis_title="MW"), width="stretch")
        st.caption("Station totals only include hours where every feeder was on, which is why some gaps appear.")
    with c2:
        m = _rmse_by(b.assign(month=b.date.dt.to_period("M").astype(str)), "month")
        fig = go.Figure([go.Scatter(x=m.index, y=m["base"], name="7-day profile", line=dict(color=BASE)),
                         go.Scatter(x=m.index, y=m["model"], name="Our model", line=dict(color=MODEL, width=3))])
        st.plotly_chart(_layout(fig, h=430, title="RMSE by month (MW)", yaxis=dict(rangemode="tozero")), width="stretch")

    # ------------------------------------------------------------------ Task A
    st.subheader("Task A: trip risk per feeder and 6-hour block")
    c1, c2, c3 = st.columns(3)
    y, p = a["y"].to_numpy(), a["p"].to_numpy()
    with c1:
        fpr, tpr, _ = roc_curve(y, p)
        idx = np.linspace(0, len(fpr) - 1, 400).astype(int)
        fig = go.Figure([go.Scatter(x=fpr[idx], y=tpr[idx], name=f"Our model (AUC {acv['auc']:.3f})", line=dict(color=MODEL, width=3)),
                         go.Scatter(x=[0, 1], y=[0, 1], name="random", line=dict(color=BASE, dash="dot"))])
        st.plotly_chart(_layout(fig, title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate"),
                        width="stretch")
    with c2:
        grid = np.linspace(0.02, 0.5, 97)
        f1 = [f1_score(y, p >= g, zero_division=0) for g in grid]
        fig = go.Figure(go.Scatter(x=grid, y=f1, line=dict(color=MODEL, width=3), name="F1"))
        fig.add_vline(x=diag["threshold"], line_dash="dot", line_color=ACCENT,
                      annotation_text=f"chosen cut-off {diag['threshold']:.2f}")
        st.plotly_chart(_layout(fig, title="F1 vs cut-off (chosen on out-of-fold predictions)",
                                xaxis_title="Cut-off", yaxis_title="F1"), width="stretch")
    with c3:
        q = pd.qcut(p, 10, labels=False, duplicates="drop")
        cal = pd.DataFrame({"q": q, "p": p, "y": y}).groupby("q").mean()
        mx = float(max(cal.p.max(), cal.y.max())) * 1.1
        fig = go.Figure([go.Scatter(x=cal.p, y=cal.y, mode="lines+markers", name="Our model", line=dict(color=MODEL, width=3)),
                         go.Scatter(x=[0, mx], y=[0, mx], name="perfectly calibrated", line=dict(color=BASE, dash="dot"))])
        st.plotly_chart(_layout(fig, title="Calibration (10 bins)", xaxis_title="Predicted trip probability",
                                yaxis_title="Observed trip rate"), width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        imp = diag["a_importance"].head(12)[::-1]
        fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=MODEL))
        st.plotly_chart(_layout(fig, h=380, title="What drives trip risk (top 12 features, split count)"), width="stretch")
    with c2:
        blk = a.groupby("block").agg(predicted=("p", "mean"), observed=("y", "mean"))
        names = ["00–06", "06–12", "12–18", "18–24"]
        fig = go.Figure([go.Bar(x=names, y=blk["observed"], name="Observed trip rate", marker_color=BASE),
                         go.Bar(x=names, y=blk["predicted"], name="Mean predicted probability", marker_color=MODEL)])
        st.plotly_chart(_layout(fig, h=380, title="Trip rate by block: predicted vs observed", barmode="group",
                                yaxis_tickformat=".0%"), width="stretch")

    # ------------------------------------------------------------------ Task C
    st.subheader("Task C: shedding plan safety margin")
    st.caption("Each cell is the mean official replay cost per station-day over 450 backtest cases "
               "(30 Jun–Oct days × 5 stations × 3 supply draws), replayed against the REAL demand. "
               "Planning load = forecast × (1 + margin) + k × σ(station, hour).")
    c1, c2 = st.columns(2)
    with c1:
        g = pd.Series(diag["c_grid"])
        df = pd.DataFrame([(float(k.split("|")[0]), float(k.split("|")[1]), v) for k, v in g.items()],
                          columns=["margin", "k", "cost"]).pivot(index="margin", columns="k", values="cost")
        fig = go.Figure(go.Heatmap(z=df.values, x=[f"k={c:g}" for c in df.columns], y=[f"{r:.0%}" for r in df.index],
                                   colorscale="RdYlGn_r", text=np.round(df.values, 0), texttemplate="%{text}",
                                   colorbar=dict(title="cost")))
        bm, bk = diag["c_best"]
        fig.add_annotation(x=f"k={bk:g}", y=f"{bm:.0%}", text="chosen", showarrow=True, arrowcolor="#111827", ay=-30)
        st.plotly_chart(_layout(fig, title=f"Backtest cost (shedding nothing: {diag['c_zero']:.0f})",
                                xaxis_title="Station error buffer k", yaxis_title="Margin"), width="stretch")
    with c2:
        fig = go.Figure([go.Scatter(x=list(range(24)), y=v, name=s) for s, v in diag["sigma"].items()])
        st.plotly_chart(_layout(fig, title="Station forecast error σ by hour (MW): the buffer is bigger where "
                                           "the forecast is less certain", xaxis_title="Hour (PKT)"), width="stretch")
