"""FEEDER-24 control-room app.

  python -m streamlit run app/feeder_app.py      (or: python run.py feeder-app)

Point it at any folder laid out like data/test. It runs the saved models live (no retraining) and shows, for a
chosen grid station and target day: the hourly demand forecast vs available supply, the trip risk per feeder and
block, and the shedding plan with its replayed cost. All three submission files can be downloaded.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from feeder24.pipeline import ART, predict  # noqa: E402

st.set_page_config(page_title="FEEDER-24 control room", page_icon="⚡", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.4rem}
div[data-testid="stMetricValue"]{font-size:1.5rem}
.small{color:#6b7280;font-size:0.85rem}
</style>""", unsafe_allow_html=True)


def folder_key(path: str) -> str:
    p = Path(path)
    if not p.exists():
        return ""
    return "|".join(f"{f.name}:{f.stat().st_mtime_ns}:{f.stat().st_size}" for f in sorted(p.glob("*.csv")))


@st.cache_data(show_spinner=False)
def run_models(path: str, key: str, bundle_mtime: float):
    # downloads are served from memory; the app never overwrites the submission files in outputs/
    return predict(path, data_root=str(ROOT / "data"), write=False)


@st.cache_data(show_spinner=False)
def load_diagnostics(mtime: float):
    import joblib
    return joblib.load(ART / "diagnostics.joblib")


bundle_path = ART / "bundle.joblib"
metrics = json.loads((ART / "metrics.json").read_text()) if (ART / "metrics.json").exists() else {}

with st.sidebar:
    page = st.radio("Page", ["⚡ Control room", "📊 Model quality"], horizontal=True, label_visibility="collapsed")
if page.endswith("Model quality"):
    diag_path = ART / "diagnostics.joblib"
    if not diag_path.exists():
        st.warning("No diagnostics yet. Run `python run.py train` to create them.")
        st.stop()
    from app.quality_page import render  # noqa: E402
    render(load_diagnostics(diag_path.stat().st_mtime), metrics)
    st.stop()

st.title("⚡ FEEDER-24 — next-day load, trip risk and shedding plan")
with st.sidebar:
    st.header("Input")
    folder = st.text_input("Folder (same layout as data/test)", value=str(ROOT / "data" / "test"))
    if not bundle_path.exists():
        st.error("No trained model found. Run `python -m feeder24 train` first.")
        st.stop()
    key = folder_key(folder)
    if not key:
        st.error("Folder not found or contains no CSV files.")
        st.stop()
    missing = [f for f in ("meter_readings.csv", "task_a_rows.csv", "task_b_rows.csv", "weather.csv")
               if not (Path(folder) / f).exists()]
    if missing:
        st.error(f"Missing files: {', '.join(missing)}")
        st.stop()
    st.caption(f"Model: {metrics.get('model_size_mb', os.path.getsize(bundle_path) / 1e6):.2f} MB · "
               f"trained {time.strftime('%Y-%m-%d %H:%M', time.localtime(bundle_path.stat().st_mtime))}")

with st.spinner("Running demand, trip-risk and shedding models…"):
    R = run_models(folder, key, bundle_path.stat().st_mtime)

feeders = R["feeders"].set_index("feeder_id")
windows = R["windows"]

with st.sidebar:
    st.header("View")
    wid = st.selectbox("Target day", list(windows), format_func=lambda w: f"{windows[w]:%a %d %b %Y}  (window {w})")
    stations = sorted(feeders["grid_station"].unique())
    station = st.selectbox("Grid station", stations)
    st.header("Downloads")
    for x, df in (("a", R["sub_a"]), ("b", R["sub_b"]), ("c", R["sub_c"])):
        st.download_button(f"submission_{x}.csv", df.to_csv(index=False).encode(), f"submission_{x}.csv",
                           "text/csv", width="stretch")
    st.header("Model quality (cross-validation)")
    if metrics:
        b, a, c = metrics.get("b_cv", {}), metrics.get("a_cv", {}), metrics.get("c_backtest", {})
        st.markdown(f"""<div class=small>
        Demand RMSE <b>{b.get('rmse', float('nan')):.3f} MW</b> (R² {b.get('r2', float('nan')):.3f};
        7-day-profile baseline {metrics.get('b_baseline_7d_profile', {}).get('rmse', float('nan')):.3f})<br>
        Trip AUC <b>{a.get('auc', float('nan')):.3f}</b>, F1 {a.get('f1', float('nan')):.3f} at cut-off {a.get('threshold', float('nan')):.2f}<br>
        Shedding cost/station-day <b>{c.get('mean_cost', float('nan')):.0f}</b> vs {c.get('shed_nothing_cost', float('nan')):.0f} shedding nothing
        </div>""", unsafe_allow_html=True)

d = R["detail"][(wid, station)]
fids = d["feeders"]
fc, avail, plan, exp = d["forecast"], d["avail"], d["plan"], d["expected"]
crit = feeders.loc[fids, "critical"].to_numpy().astype(bool)
labels = [f"{f} ★" if c else f for f, c in zip(fids, crit)]
hours = list(range(24))

c1, c2, c3, c4, c5 = st.columns(5)
deficit = fc.sum(axis=0) - avail
c1.metric("Peak forecast", f"{fc.sum(axis=0).max():.1f} MW")
c2.metric("Hours short of supply", int((deficit > 0).sum()))
c3.metric("Feeder-hours shed", int(plan.sum()))
c4.metric("Expected plan cost", f"{exp['total']:.0f}", delta=f"{exp['total'] - d['zero']:.0f} vs shed nothing",
          delta_color="inverse")
c5.metric("Run time (all windows)", f"{R['runtime_sec']:.1f} s")

left, right = st.columns([3, 2])
with left:
    st.subheader(f"{station}: demand forecast vs available supply")
    fig = go.Figure()
    drawn = exp["drawn"]
    for i, f in enumerate(fids):
        fig.add_trace(go.Bar(x=hours, y=drawn[i], name=labels[i], hovertemplate=f"{labels[i]} %{{y:.2f}} MW<extra></extra>"))
    fig.add_trace(go.Scatter(x=hours, y=fc.sum(axis=0), name="Forecast demand (no shedding)", mode="lines",
                             line=dict(color="#111827", width=2, dash="dot")))
    fig.add_trace(go.Scatter(x=hours, y=avail, name="Available supply", mode="lines", line=dict(color="#dc2626", width=3, shape="hv")))
    fig.update_layout(barmode="stack", height=420, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Hour (PKT)",
                      yaxis_title="MW", legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")
    st.caption("Bars show the load each feeder draws under the plan, including pick-up after a shed. "
               "★ = critical feeder (never shed).")
with right:
    st.subheader("Trip risk by block")
    A = R["A"]
    A = A[(A.window_id == wid) & A.feeder_id.isin(fids)].pivot(index="feeder_id", columns="block", values="trip_prob").reindex(fids)
    z = A.to_numpy()
    txt = [[f"{v:.0%}{' ⚠' if v >= R['threshold'] else ''}" for v in row] for row in z]
    hm = go.Figure(go.Heatmap(z=z, x=["00–06", "06–12", "12–18", "18–24"], y=labels, colorscale="YlOrRd",
                              zmin=0, zmax=max(0.3, float(np.nanmax(z))), text=txt, texttemplate="%{text}",
                              colorbar=dict(title="P(trip)")))
    hm.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(autorange="reversed"))
    st.plotly_chart(hm, width="stretch")
    st.caption(f"⚠ = flagged (probability ≥ {R['threshold']:.2f}, cut-off chosen on cross-validation).")

st.subheader("Shedding plan")
grid = go.Figure(go.Heatmap(z=plan, x=hours, y=labels, colorscale=[[0, "#e5f5e0"], [1, "#1f2937"]], zmin=0, zmax=1,
                            showscale=False, xgap=2, ygap=2,
                            hovertemplate="%{y} hour %{x}: %{z}<extra>1 = off</extra>"))
grid.update_layout(height=60 + 32 * len(fids), margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(dtick=1, title="Hour (PKT)"),
                   yaxis=dict(autorange="reversed"))
st.plotly_chart(grid, width="stretch")


def intervals(row):
    out, t = [], 0
    while t < 24:
        if row[t]:
            s = t
            while t < 24 and row[t]:
                t += 1
            out.append(f"{s:02d}:00–{t:02d}:00")
        else:
            t += 1
    return ", ".join(out) or "—"


def longest(row):
    best = run = 0
    for v in row:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


tab = pd.DataFrame({
    "feeder": labels,
    "category": feeders.loc[fids, "category"].to_numpy(),
    "priority weight": feeders.loc[fids, "priority_weight"].to_numpy(),
    "switch off": [intervals(r) for r in plan],
    "hours off": plan.sum(axis=1),
    "longest run (h)": [longest(r) for r in plan],
    "forecast MWh": fc.sum(axis=1).round(1),
    "max trip risk": A.max(axis=1).round(3).to_numpy(),
})
tab["rule check"] = np.where(tab["hours off"] > 6, "over 6 h/day", np.where(tab["longest run (h)"] > 2, "run > 2 h", "ok"))
st.dataframe(tab, width="stretch", hide_index=True)

ov = exp["overload_hours"]
if ov:
    st.warning(f"Even with shedding, the forecast exceeds supply in hours {ov}: the plan accepts these rather "
               "than shedding pointlessly (an overload trips the whole station regardless).")
st.caption(f"Plan safety margin: forecast × (1 + {R['margin']:.2f}) {R.get('buffer_desc', '')}, tuned on backtest days "
           "against real demand. Expected cost is the official replay applied to the point forecast.")
