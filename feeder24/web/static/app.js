/* FEEDER-24 control room client. Everything refreshes by itself: the page polls the server, and when the
   automatic pipeline finishes a new run the current view is re-drawn with the new results. */
"use strict";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const S = { status: null, lastRun: null, day: null, page: "overview", station: null, dayData: {}, alerts: null, health: null,
            sev: "all", alPage: 1, wiTimer: null, chatInit: false,
            ovStation: null, ovStView: "cards", ovTab: "network", ovAlertsOpen: false, stShowAll: false, stHidden: {}, chartHidden: {}, ec: {} };
const BLOCKS = ["00–06", "06–12", "12–18", "18–24"];
const HOURS = [...Array(24).keys()];
const fmt = (v, d = 1) => v == null ? "–" : Number(v).toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}
const post = (path, body) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
function toast(msg) { const t = $("#toast"); t.textContent = msg; t.hidden = false; clearTimeout(t._h); t._h = setTimeout(() => t.hidden = true, 3500); }

/* ------------------------------------------------------------------ theme + chart styling */
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
function setTheme(t) {
  document.documentElement.dataset.theme = t;
  try { localStorage.setItem("feeder24-theme", t); } catch (e) {}
  $("#theme").setAttribute("aria-label", t === "dark" ? "Switch to light theme" : "Switch to dark theme");
  // a theme switch only recolours: the what-if page redraws its last result instead of re-running the optimiser
  if (S.page === "whatif" && S.wiLast) { drawWI(S.wiLast); return; }
  render();
}
$("#theme").addEventListener("click", () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));

function C() {
  return { ink: css("--ink"), muted: css("--muted"), line: css("--line"), panel: css("--panel"), panel2: css("--panel-2"),
           blue: css("--blue"), amber: css("--amber"), red: css("--red"), green: css("--green"), blueSoft: css("--blue-soft") };
}
const STATION_COLORS = () => { const c = C(); return [c.blue, c.amber, c.green, c.red, "#7A5BB5"]; };
function layout(extra = {}) {
  const c = C();
  const axis = { gridcolor: c.line, zerolinecolor: c.line, linecolor: c.line, tickfont: { color: c.muted, size: 11 },
                 title: { font: { color: c.muted, size: 12 } }, automargin: true };
  return Object.assign({
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: "Bahnschrift, 'DIN Alternate', 'Segoe UI', system-ui, sans-serif", color: c.ink, size: 12 },
    margin: { l: 48, r: 12, t: 34, b: 40 }, hovermode: "x unified",
    hoverlabel: { bgcolor: c.panel, bordercolor: c.line, font: { color: c.ink } },
    legend: { orientation: "h", x: 0, y: 1.02, yanchor: "bottom", font: { color: c.muted, size: 11 } },
    xaxis: { ...axis }, yaxis: { ...axis },
  }, extra);
}
function attachDragScroll(track) {
  track.addEventListener("wheel", e => {
    if (Math.abs(e.deltaY) > Math.abs(e.deltaX)) { e.preventDefault(); track.scrollLeft += e.deltaY; }
  }, { passive: false });
  let down = false, moved = false, startX = 0, startLeft = 0;
  track.addEventListener("pointerdown", e => {
    if (e.button !== 0) return;
    down = true; moved = false; startX = e.clientX; startLeft = track.scrollLeft;
  });
  window.addEventListener("pointermove", e => {
    if (!down) return;
    const dx = e.clientX - startX;
    if (!moved && Math.abs(dx) > 4) { moved = true; track.classList.add("dragging"); }
    if (moved) track.scrollLeft = startLeft - dx;
  });
  const end = () => {
    if (!down) return;
    down = false; track.classList.remove("dragging");
    if (moved) setTimeout(() => { moved = false; }, 0);
  };
  window.addEventListener("pointerup", end);
  window.addEventListener("pointercancel", end);
  track.addEventListener("click", e => { if (moved) { e.preventDefault(); e.stopPropagation(); } }, true);
}

function traceSwatch(t, c) {
  const isBar = t.type === "bar";
  const col = (Array.isArray(t.marker?.color) ? c.blue : t.marker?.color) || t.line?.color || c.blue;
  if (isBar) return `<i class="swatch" style="background:${col}"></i>`;
  const isDash = Boolean(t.line?.dash && t.line.dash !== "solid");
  return isDash
    ? `<i class="swatch dash" style="color:${col}"></i>`
    : `<i class="swatch line" style="background:${col}"></i>`;
}

function plot(id, data, lay = {}) {
  const el = document.getElementById(id);
  if (!el) return;
  const L = layout(lay);
  if (lay.xaxis) L.xaxis = { ...layout().xaxis, ...lay.xaxis };
  if (lay.yaxis) L.yaxis = { ...layout().yaxis, ...lay.yaxis };

  const useAutoBar = data.length > 1 && lay.showlegend !== false && data.every(t => t.name);
  let bar = el.parentElement?.querySelector(`.auto-series-bar[data-for="${id}"]`);

  if (!useAutoBar) {
    if (bar) bar.remove();
    Plotly.react(el, data, L, { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"] });
    return;
  }

  L.showlegend = false;
  if (!lay.margin) L.margin = { l: 48, r: 12, t: 12, b: 40 };

  if (!S.chartHidden[id]) S.chartHidden[id] = {};
  const hidden = S.chartHidden[id];
  const c = C();

  if (!bar) {
    bar = document.createElement("div");
    bar.className = "series-bar auto-series-bar";
    bar.dataset.for = id;
    bar.setAttribute("role", "group");
    bar.setAttribute("aria-label", "Toggle chart series");
    el.parentElement.insertBefore(bar, el);
  }
  bar.hidden = el.hidden;

  const draw = () => {
    const traces = data.map(t => ({ ...t, visible: hidden[t.name] ? "legendonly" : true }));
    Plotly.react(el, traces, L, { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"] });
  };

  const renderBar = () => {
    const anyHidden = data.some(t => hidden[t.name]);
    const btns = data.map(t => `<button type="button" class="series-btn" data-name="${esc(t.name)}" aria-pressed="${!hidden[t.name]}" title="Click to show or hide ${esc(t.name)}">
      ${traceSwatch(t, c)}${esc(t.name)}
    </button>`).join("");
    bar.innerHTML = `<div class="series-slider">
        <button type="button" class="series-nav" data-dir="-1" aria-label="Scroll options left">‹</button>
        <div class="series-track">${btns}</div>
        <button type="button" class="series-nav" data-dir="1" aria-label="Scroll options right">›</button>
      </div>
      ${anyHidden ? `<div class="series-bulk"><button type="button" data-bulk="all">Show all</button></div>` : ""}`;

    const track = $(".series-track", bar);
    const navs = $$(".series-nav", bar);
    const syncNavs = () => {
      const overflow = track.scrollWidth > track.clientWidth + 4;
      navs.forEach(n => { n.hidden = !overflow; });
    };
    navs.forEach(n => n.onclick = () => track.scrollBy({ left: Number(n.dataset.dir) * 200, behavior: "smooth" }));
    attachDragScroll(track);
    requestAnimationFrame(syncNavs);

    $$("button[data-name]", bar).forEach(btn => btn.onclick = () => {
      const name = btn.dataset.name;
      hidden[name] = !hidden[name];
      renderBar();
      draw();
    });
    const resetBtn = bar.querySelector('[data-bulk="all"]');
    if (resetBtn) resetBtn.onclick = () => {
      Object.keys(hidden).forEach(k => delete hidden[k]);
      renderBar();
      draw();
    };
  };

  renderBar();
  draw();
}
const heatScale = () => { const c = C(); return [[0, c.panel2], [0.25, "#F2D27A"], [0.55, "#E39A3B"], [1, c.red]]; };

/* ------------------------------------------------------------------ status polling (automation) */
async function poll() {
  try {
    const s = await api("/api/status");
    S.status = s;
    const rs = $("#run-status");
    rs.dataset.state = s.state;
    $("#run-text").textContent = s.state === "ready" ? `Up to date, ${s.last_run?.slice(11, 16) ?? ""}`
      : s.state === "running" ? "Running models…" : s.state === "error" ? "Last run failed" : s.message;
    rs.title = s.message || "";
    if (s.days && !$("#day").options.length) {
      $("#day").innerHTML = s.days.map(d => `<option value="${d.window}">${d.label}</option>`).join("");
      S.day = s.days[0].window;
      S.station = s.stations[0];
    }
    const open = s.open_alerts ? s.open_alerts.critical + s.open_alerts.warning : 0;
    $("#alert-badge").hidden = !open; $("#alert-badge").textContent = open;
    if (s.state === "ready" && s.last_run !== S.lastRun) {
      const first = S.lastRun === null;
      S.lastRun = s.last_run; S.dayData = {}; S.alerts = null; S.health = null;
      $("#loading").hidden = true;
      await render();
      if (!first) toast("New data processed. Every view now shows the latest run.");
    } else if (!s.days) {
      $("#loading-text").textContent = s.message || "Waiting for data";
    }
  } catch (e) { $("#run-text").textContent = "Server unreachable"; $("#run-status").dataset.state = "error"; }
}
setInterval(poll, 8000);

$("#day").addEventListener("change", e => { S.day = +e.target.value; render(); });
window.addEventListener("hashchange", () => { S.page = location.hash.slice(1) || "overview"; render(); });

async function getDay(w = S.day) { if (!S.dayData[w]) S.dayData[w] = await api(`/api/day/${w}`); return S.dayData[w]; }
const dayLabel = () => S.status?.days?.find(d => d.window === S.day)?.label ?? "";

async function render() {
  if (!S.status?.days) return;
  S.page = (location.hash.slice(1) || "overview").split("?")[0];
  $$(".page").forEach(p => p.hidden = p.id !== `page-${S.page}`);
  $$(".rail a").forEach(a => a.dataset.page === S.page ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  try {
    await ({ overview: renderOverview, stations: renderStation, alerts: renderAlerts, whatif: renderWhatIf,
             assistant: renderAssistant, reports: renderReports, health: renderHealth }[S.page] || renderOverview)();
  } catch (e) { console.error(e); toast(`Could not load this view: ${e.message}`); }
}

/* ------------------------------------------------------------------ overview */
function kpiBand(el, items) {
  el.innerHTML = items.map(k => `<div class="${k.cls || ""}"><dt>${k.label}</dt><dd>${k.value}${k.unit ? `<small>${k.unit}</small>` : ""}</dd></div>`).join("");
}

function ecMount(key, el, option) {
  if (!el || typeof echarts === "undefined") return null;
  if (S.ec[key]) {
    if (S.ec[key].getDom() !== el) { S.ec[key].dispose(); S.ec[key] = null; }
  }
  if (!S.ec[key]) S.ec[key] = echarts.init(el, null, { renderer: "svg" });
  S.ec[key].setOption(option, true);
  S.ec[key].resize();
  return S.ec[key];
}

function disposeOvGauges() {
  Object.keys(S.ec).forEach(k => {
    if (k.startsWith("gauge-")) { S.ec[k]?.dispose(); delete S.ec[k]; }
  });
}

window.addEventListener("resize", () => {
  Object.values(S.ec).forEach(ch => { try { ch.resize(); } catch (e) {} });
});

const OV_TAB_META = {
  network: { title: "Network demand vs available supply", sub: "All five stations combined, before and after the shedding plan." },
  shed: { title: "Feeders switched off per hour", sub: "Stacked by grid station across the 24-hour window." },
  trip: { title: "Trip risk by feeder", sub: "Probability of an unplanned trip in each 6-hour block." },
  demand: { title: "Hourly demand forecast by feeder", sub: "MW forecast from 7-day history and weather." },
  cost: { title: "Cost of the plan vs shedding nothing", sub: "Replay of the control-room rules on the forecast." },
};

function renderOvChart(d, tab) {
  S.ovTab = tab;
  const c = C();
  const meta = OV_TAB_META[tab] || OV_TAB_META.network;
  $("#ov-an-title").textContent = meta.title;
  $("#ov-an-sub").textContent = meta.sub;
  $$("#ov-an-tabs button").forEach(b => b.setAttribute("aria-selected", String(b.dataset.tab === tab)));
  ["network", "shed", "trip", "demand", "cost"].forEach(t => {
    const el = document.getElementById(`ch-${t}`);
    if (el) el.hidden = t !== tab;
    const bar = document.querySelector(`.auto-series-bar[data-for="ch-${t}"]`);
    if (bar) bar.hidden = t !== tab;
  });

  if (tab === "network") {
    const sum = (arrs) => HOURS.map(h => arrs.reduce((a, s) => a + s[h], 0));
    const demand = sum(d.stations.map(s => HOURS.map(h => s.forecast.reduce((a, f) => a + f[h], 0))));
    const after = sum(d.stations.map(s => HOURS.map(h => s.drawn.reduce((a, f) => a + f[h], 0))));
    const supply = sum(d.stations.map(s => s.supply));
    plot("ch-network", [
      { x: HOURS, y: after, type: "scatter", fill: "tozeroy", name: "Load after plan", line: { color: c.blue, width: 2, shape: "hv" }, fillcolor: c.blueSoft },
      { x: HOURS, y: demand, name: "Forecast demand", line: { color: c.ink, dash: "dot", width: 2, shape: "hv" } },
      { x: HOURS, y: supply, name: "Available supply", line: { color: c.red, width: 3, shape: "hv" } },
    ], { xaxis: { title: { text: "Hour" }, dtick: 2 }, yaxis: { title: { text: "MW" } } });
  } else if (tab === "shed") {
    const cols = STATION_COLORS();
    plot("ch-shed", d.stations.map((s, i) => ({
      type: "bar", name: s.station, x: HOURS,
      y: HOURS.map(h => s.plan.reduce((a, p) => a + p[h], 0)),
      marker: { color: cols[i] }
    })), { barmode: "stack", xaxis: { dtick: 2, title: { text: "Hour" } }, yaxis: { title: { text: "Feeders off" } } });
  } else if (tab === "trip") {
    const fl = d.feeders.map((f, i) => `${f} ${d.feeder_station[i]}`);
    plot("ch-trip", [{
      type: "heatmap", z: d.trip_heat, x: BLOCKS, y: fl, colorscale: heatScale(),
      zmin: 0, zmax: Math.max(0.5, ...d.trip_heat.flat()),
      colorbar: { thickness: 10, tickformat: ".0%", tickfont: { color: c.muted } },
      hovertemplate: "%{y}<br>%{x}: %{z:.0%}<extra></extra>", xgap: 2, ygap: 1
    }], { hovermode: "closest", margin: { l: 76, r: 8, t: 4, b: 30 }, yaxis: { autorange: "reversed", tickfont: { size: 9, color: c.muted } } });
  } else if (tab === "demand") {
    const fl = d.feeders.map((f, i) => `${f} ${d.feeder_station[i]}`);
    plot("ch-demand", [{
      type: "heatmap", z: d.demand_heat, x: HOURS, y: fl,
      colorscale: [[0, c.panel2], [0.5, "#7FA5DB"], [1, c.blue]],
      colorbar: { thickness: 10, title: { text: "MW", font: { color: c.muted } }, tickfont: { color: c.muted } },
      hovertemplate: "%{y}<br>%{x}:00 %{z:.2f} MW<extra></extra>"
    }], { hovermode: "closest", margin: { l: 76, r: 8, t: 4, b: 30 }, yaxis: { autorange: "reversed", tickfont: { size: 9, color: c.muted } }, xaxis: { dtick: 3 } });
  } else if (tab === "cost") {
    plot("ch-cost", [
      { type: "bar", name: "Shed nothing", x: d.stations.map(s => s.station), y: d.stations.map(s => s.cost_nothing), marker: { color: c.line } },
      { type: "bar", name: "This plan", x: d.stations.map(s => s.station), y: d.stations.map(s => s.cost), marker: { color: c.blue } },
    ], { barmode: "group", hovermode: "closest", yaxis: { title: { text: "Cost" } } });
  }
}

function renderOvStationDrawer(d, stationId) {
  const drawer = $("#ov-st-drawer");
  S.ovStation = stationId;
  $$("#sld .st-card").forEach(card => {
    const active = card.dataset.st === stationId;
    card.setAttribute("aria-expanded", String(active));
    const caret = card.querySelector(".st-caret");
    if (caret) caret.textContent = active ? "Hide ▴" : "Summary ▾";
  });
  if (!stationId) { drawer.hidden = true; return; }

  const s = d.stations.find(x => x.station === stationId);
  if (!s) { drawer.hidden = true; return; }

  const dem = HOURS.map(h => s.forecast.reduce((a, f) => a + f[h], 0));
  const pk = dem.indexOf(Math.max(...dem));
  const off = s.plan.flat().reduce((a, b) => a + b, 0);
  const state = s.overload_hours.length ? "overload" : s.short_hours ? "short" : "ok";
  const badgeWord = { overload: "Breaker risk", short: "Shedding active", ok: "Healthy supply" }[state];
  const badgeCls = { overload: "fail", short: "warn", ok: "pass" }[state];

  $("#ov-st-name").textContent = s.station;
  const badge = $("#ov-st-badge");
  badge.textContent = badgeWord;
  badge.className = `tag ${badgeCls}`;
  $("#ov-st-peak-note").textContent = `Peak at ${String(pk).padStart(2, "0")}:00`;

  $("#ov-st-metrics").innerHTML = [
    { label: "Peak demand", val: `${fmt(dem[pk])} MW`, cls: "" },
    { label: "Hours short", val: `${s.short_hours} h`, cls: s.short_hours ? "warn" : "good" },
    { label: "Feeder-h off", val: `${off}`, cls: "" },
    { label: "Min headroom", val: `${fmt(s.headroom_min)} MW`, cls: s.headroom_min < 0 ? "bad" : s.headroom_min < 1 ? "warn" : "good" },
  ].map(m => `<div class="st-metric ${m.cls}"><span>${m.label}</span><strong>${m.val}</strong></div>`).join("");

  $("#ov-st-open").onclick = () => { S.station = s.station; location.hash = "stations"; };
  $("#ov-st-close").onclick = () => renderOvStationDrawer(d, null);
  drawer.hidden = false;
}

function renderOvCompare(d) {
  const c = C();
  const names = d.stations.map(s => s.station);
  const peakDem = d.stations.map(s => +Math.max(...HOURS.map(h => s.forecast.reduce((a, f) => a + f[h], 0))).toFixed(1));
  const peakOn = d.stations.map(s => {
    const dem = HOURS.map(h => s.forecast.reduce((a, f) => a + f[h], 0));
    const pk = dem.indexOf(Math.max(...dem));
    return +s.drawn.reduce((a, f) => a + f[pk], 0).toFixed(1);
  });
  const peakSup = d.stations.map(s => {
    const dem = HOURS.map(h => s.forecast.reduce((a, f) => a + f[h], 0));
    const pk = dem.indexOf(Math.max(...dem));
    return +s.supply[pk].toFixed(1);
  });
  const ch = ecMount("st-compare", $("#ec-st-compare"), {
    animationDuration: 300,
    tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, backgroundColor: c.panel, borderColor: c.line, textStyle: { color: c.ink, fontSize: 12 }, valueFormatter: v => `${v} MW` },
    legend: { top: 4, left: 0, itemGap: 18, textStyle: { color: c.muted, fontSize: 12 } },
    grid: { left: 58, right: 16, top: 48, bottom: 28 },
    xAxis: { type: "category", data: names, axisLine: { lineStyle: { color: c.line } }, axisLabel: { color: c.ink, fontWeight: 600, fontSize: 13 } },
    yAxis: { type: "value", splitLine: { lineStyle: { color: c.line, type: "dashed" } }, axisLabel: { color: c.muted, formatter: "{value} MW" } },
    series: [
      { name: "Forecast peak", type: "bar", barMaxWidth: 26, data: peakDem, itemStyle: { color: c.line, borderRadius: [4, 4, 0, 0] } },
      { name: "Planned load", type: "bar", barMaxWidth: 26, data: peakOn, itemStyle: { color: c.blue, borderRadius: [4, 4, 0, 0] } },
      { name: "Available supply", type: "bar", barMaxWidth: 26, data: peakSup, itemStyle: { color: c.red, borderRadius: [4, 4, 0, 0] } },
    ],
  });
  if (ch) {
    ch.off("click");
    ch.on("click", p => { if (p?.name) renderOvStationDrawer(d, S.ovStation === p.name ? null : p.name); });
  }
}

async function renderOverview() {
  const d = await getDay(); const k = d.kpi; const c = C();
  if (!S.alerts) S.alerts = await api("/api/alerts");
  const dayAlerts = S.alerts.filter(a => a.status === "open" && (a.date === d.date || !a.date));
  const critAlerts = dayAlerts.filter(a => a.severity === "critical");
  const totalStations = d.stations.length;
  const shortStations = d.stations.filter(s => s.short_hours > 0).length;
  const overloadStations = d.stations.filter(s => s.overload_hours.length > 0).length;

  $("#ov-title").textContent = `Plan for ${dayLabel()}`;
  const pill = $("#ov-pill");
  if (overloadStations > 0) {
    pill.textContent = `Overload risk · ${overloadStations}/${totalStations} stations`;
    pill.className = "status-pill bad";
  } else if (shortStations > 0) {
    pill.textContent = `Shedding active · ${shortStations}/${totalStations} stations short`;
    pill.className = "status-pill warn";
  } else {
    pill.textContent = `Surplus supply · All ${totalStations} stations`;
    pill.className = "status-pill";
  }

  // 4 clean, uncluttered interactive KPI cards (Alerts links directly to Alerts tab)
  const saving = k.cost_nothing ? Math.round((1 - k.plan_cost / k.cost_nothing) * 100) : 0;
  const kpiEl = $("#kpis");
  kpiEl.innerHTML = [
    { id: "peak", label: "Peak demand", val: fmt(k.peak_demand), unit: "MW", sub: `${fmt(k.energy_mwh, 0)} MWh daily total`, cls: "" },
    { id: "shed", label: "Shedding plan", val: k.shed_hours, unit: "feeder-h", sub: `${k.short_hours} station-h short of supply`, cls: k.short_hours ? "warn" : "good" },
    { id: "cost", label: "Cost saved", val: `${saving}%`, unit: "", sub: `${fmt(k.plan_cost, 0)} vs ${fmt(k.cost_nothing, 0)} no-shed`, cls: "good" },
    { id: "alerts", label: "Critical alerts", val: critAlerts.length, unit: "open", sub: `${k.high_risk_feeders} high trip-risk feeders`,
      cls: critAlerts.length ? "bad" : k.high_risk_feeders ? "warn" : "good" },
  ].map(item => `<button type="button" class="ov-kpi ${item.cls}" data-kpi="${item.id}">
    <span class="ov-kpi-label">${item.label}</span>
    <span class="ov-kpi-val">${item.val}${item.unit ? `<small>${item.unit}</small>` : ""}</span>
    <span class="ov-kpi-sub">${item.sub}</span>
  </button>`).join("");

  $$(".ov-kpi", kpiEl).forEach(btn => btn.onclick = () => {
    const id = btn.dataset.kpi;
    if (id === "alerts") { location.hash = "alerts"; return; }
    const targetTab = { peak: "network", shed: "shed", cost: "cost" }[id];
    if (targetTab) {
      renderOvChart(d, targetTab);
      $(".ov-analytics").scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  });

  // Grid stations: ECharts radial gauges + view toggle
  disposeOvGauges();
  const sld = $("#sld");
  sld.innerHTML = d.stations.map(s => {
    const dem = HOURS.map(h => s.forecast.reduce((a, f) => a + f[h], 0));
    const pk = dem.indexOf(Math.max(...dem));
    const sup = s.supply[pk];
    const after = s.drawn.reduce((a, f) => a + f[pk], 0);
    const state = s.overload_hours.length ? "overload" : s.short_hours ? "short" : "ok";
    const badgeWord = { overload: "Risk", short: "Covered", ok: "OK" }[state];
    const badgeCls = { overload: "fail", short: "warn", ok: "pass" }[state];
    const active = S.ovStation === s.station;
    return `<button type="button" class="st-card" data-st="${s.station}" aria-expanded="${active}" aria-label="${s.station}: ${badgeWord}. Toggle summary">
      <div class="st-card-top"><h3>${s.station}</h3><span class="tag ${badgeCls}">${badgeWord}</span></div>
      <div class="st-gauge" id="ec-g-${s.station}"></div>
      <div class="st-card-foot"><span><b>${fmt(after)}</b> / ${fmt(sup)} MW</span><span class="st-caret">${active ? "Hide ▴" : "Summary ▾"}</span></div>
    </button>`;
  }).join("");

  d.stations.forEach(s => {
    const dem = HOURS.map(h => s.forecast.reduce((a, f) => a + f[h], 0));
    const pk = dem.indexOf(Math.max(...dem));
    const sup = s.supply[pk] || 1;
    const after = s.drawn.reduce((a, f) => a + f[pk], 0);
    const pct = Math.round((after / sup) * 100);
    const gaugeColor = (s.overload_hours.length || pct >= 95) ? c.red : pct >= 90 ? c.amber : pct >= 75 ? c.blue : c.green;
    ecMount(`gauge-${s.station}`, document.getElementById(`ec-g-${s.station}`), {
      animationDuration: 350,
      series: [{
        type: "gauge",
        startAngle: 205, endAngle: -25, min: 0, max: 100,
        radius: "95%", center: ["50%", "60%"],
        progress: { show: true, roundCap: true, width: 10, itemStyle: { color: gaugeColor } },
        axisLine: { roundCap: true, lineStyle: { width: 10, color: [[1, c.panel2]] } },
        pointer: { show: false }, axisTick: { show: false }, splitLine: { show: false }, axisLabel: { show: false },
        title: { show: true, offsetCenter: [0, "24%"], fontSize: 10, color: c.muted },
        detail: { valueAnimation: true, offsetCenter: [0, "-8%"], fontSize: 20, fontWeight: 700,
          fontFamily: "Bahnschrift, 'Segoe UI', sans-serif", color: c.ink, formatter: () => `${pct}%` },
        data: [{ value: Math.min(100, pct), name: "Peak load" }],
      }],
    });
  });

  $$("#sld .st-card").forEach(card => card.onclick = () => {
    const st = card.dataset.st;
    renderOvStationDrawer(d, S.ovStation === st ? null : st);
  });

  const applyStView = (view) => {
    S.ovStView = view;
    $$("#ov-st-view button").forEach(b => b.setAttribute("aria-selected", String(b.dataset.view === view)));
    $("#ov-busbar-wrap").hidden = view !== "cards";
    $("#ov-st-compare-wrap").hidden = view !== "compare";
    if (view === "compare") renderOvCompare(d);
    else d.stations.forEach(s => S.ec[`gauge-${s.station}`]?.resize());
  };
  $$("#ov-st-view button").forEach(b => b.onclick = () => applyStView(b.dataset.view));
  applyStView(S.ovStView);

  if (S.ovStation) renderOvStationDrawer(d, S.ovStation);
  else $("#ov-st-drawer").hidden = true;

  // On-demand analytics tabs
  $$("#ov-an-tabs button").forEach(b => b.onclick = () => renderOvChart(d, b.dataset.tab));
  renderOvChart(d, S.ovTab);
}

/* ------------------------------------------------------------------ station */
function loadColor(pct, overloaded, c) {
  if (overloaded || pct >= 95) return { fg: c.red, bg: css("--red-soft") };
  if (pct >= 90) return { fg: c.amber, bg: css("--amber-soft") };
  if (pct >= 75) return { fg: c.blue, bg: c.blueSoft };
  return { fg: c.green, bg: css("--green-soft") };
}

function substationSvg(col, c) {
  return `<svg class="st-pick-illus" viewBox="0 0 160 68" aria-hidden="true">
    <!-- Ground line -->
    <line x1="8" y1="62" x2="152" y2="62" stroke="${c.line}" stroke-width="2" stroke-linecap="round"/>
    <!-- 132 kV Transmission Pylon (left) -->
    <g stroke="${c.muted}" stroke-width="1.5" fill="none" stroke-linecap="round" stroke-linejoin="round">
      <path d="M24 62 L32 10 L40 62"/>
      <line x1="20" y1="20" x2="44" y2="20"/>
      <line x1="22" y1="30" x2="42" y2="30"/>
      <path d="M27 42 L37 42 M26 52 L38 52 M28 30 L36 42 M36 30 L28 42 M26 42 L38 52 M38 42 L26 52"/>
    </g>
    <!-- Swooping overhead power lines to transformer bushings -->
    <path d="M44 20 Q58 26 68 23" fill="none" stroke="${col.fg}" stroke-width="1.4" stroke-dasharray="3 2"/>
    <path d="M42 30 Q62 34 80 23" fill="none" stroke="${col.fg}" stroke-width="1.4"/>
    <!-- Power Transformer with HV ceramic bushings & cooling fins (center) -->
    <g>
      <!-- 3 HV Bushings -->
      <line x1="68" y1="22" x2="68" y2="33" stroke="${col.fg}" stroke-width="2.4" stroke-linecap="round"/>
      <line x1="76" y1="20" x2="76" y2="33" stroke="${col.fg}" stroke-width="2.4" stroke-linecap="round"/>
      <line x1="84" y1="22" x2="84" y2="33" stroke="${col.fg}" stroke-width="2.4" stroke-linecap="round"/>
      <line x1="65" y1="26" x2="71" y2="26" stroke="${col.fg}" stroke-width="1.3"/>
      <line x1="73" y1="25" x2="79" y2="25" stroke="${col.fg}" stroke-width="1.3"/>
      <line x1="81" y1="26" x2="87" y2="26" stroke="${col.fg}" stroke-width="1.3"/>
      <!-- Main transformer tank -->
      <rect x="60" y="33" width="32" height="29" rx="3" fill="${col.bg}" stroke="${col.fg}" stroke-width="1.7"/>
      <!-- Cooling radiator fins -->
      <line x1="66" y1="38" x2="66" y2="57" stroke="${col.fg}" stroke-width="1.4" opacity=".65"/>
      <line x1="71" y1="38" x2="71" y2="57" stroke="${col.fg}" stroke-width="1.4" opacity=".65"/>
      <line x1="81" y1="38" x2="81" y2="57" stroke="${col.fg}" stroke-width="1.4" opacity=".65"/>
      <line x1="86" y1="38" x2="86" y2="57" stroke="${col.fg}" stroke-width="1.4" opacity=".65"/>
      <!-- Center lightning bolt -->
      <path d="M77.5 39 L72.5 48 H76 L74.5 55 L79.5 46 H76 Z" fill="${col.fg}"/>
    </g>
    <!-- Bus duct connecting transformer to switchgear house -->
    <line x1="92" y1="45" x2="104" y2="45" stroke="${col.fg}" stroke-width="2.2"/>
    <!-- Switchgear / Control House (right) -->
    <g>
      <rect x="104" y="29" width="38" height="33" rx="2.5" fill="${c.panel2}" stroke="${c.muted}" stroke-width="1.5"/>
      <rect x="102" y="26" width="42" height="4" rx="1.5" fill="${c.muted}"/>
      <!-- Control room windows & switchgear door -->
      <rect x="110" y="36" width="10" height="8" rx="1" fill="${col.bg}" stroke="${col.fg}" stroke-width="1.2"/>
      <rect x="125" y="36" width="11" height="8" rx="1" fill="${col.bg}" stroke="${col.fg}" stroke-width="1.2"/>
      <rect x="112" y="49" width="9" height="13" rx="1" fill="${c.panel}" stroke="${c.muted}" stroke-width="1.2"/>
      <!-- Status beacon on roof -->
      <circle cx="136" cy="22" r="3" fill="${col.fg}"/>
      <line x1="136" y1="25" x2="136" y2="26" stroke="${c.muted}" stroke-width="1.5"/>
    </g>
  </svg>`;
}

async function renderStation() {
  const d = await getDay(); const c = C();
  const MAX_VISIBLE = 4;
  const hasExtra = d.stations.length > MAX_VISIBLE;
  const activeIdx = Math.max(0, d.stations.findIndex(x => x.station === S.station));
  if (activeIdx >= MAX_VISIBLE) S.stShowAll = true;

  const visibleStations = (!hasExtra || S.stShowAll) ? d.stations : d.stations.slice(0, MAX_VISIBLE);
  const extraCount = d.stations.length - MAX_VISIBLE;

  const moreBtn = $("#st-more-btn");
  if (hasExtra) {
    moreBtn.hidden = false;
    moreBtn.textContent = S.stShowAll ? `Show fewer stations ▴` : `Show all ${d.stations.length} stations (+${extraCount}) ▾`;
    moreBtn.onclick = () => { S.stShowAll = !S.stShowAll; renderStation(); };
  } else {
    moreBtn.hidden = true;
  }

  const tabs = $("#st-tabs");
  tabs.innerHTML = visibleStations.map(st => {
    const dem = HOURS.map(h => st.forecast.reduce((a, f) => a + f[h], 0));
    const pk = dem.indexOf(Math.max(...dem));
    const sup = st.supply[pk] || 1;
    const after = st.drawn.reduce((a, f) => a + f[pk], 0);
    const pct = Math.round((after / sup) * 100);
    const col = loadColor(pct, st.overload_hours.length > 0, c);
    return `<button type="button" class="st-pick-card" role="tab" aria-selected="${st.station === S.station}" data-st="${st.station}">
      <div class="st-pick-top">
        <strong>${st.station}</strong>
        <span class="st-pick-pct" style="color:${col.fg};background:${col.bg}">${pct}%</span>
      </div>
      ${substationSvg(col, c)}
      <div class="st-pick-bar"><i style="width:${Math.min(100, pct)}%;background:${col.fg}"></i></div>
      <div class="st-pick-meta"><span>${fmt(after)} / ${fmt(sup)} MW</span><span>${st.feeders.length} feeders</span></div>
    </button>`;
  }).join("") + (hasExtra && !S.stShowAll ? `<button type="button" class="st-pick-more" id="st-more-card">
    <span>+${extraCount} more station${extraCount > 1 ? "s" : ""}</span>
    <span class="muted">Click to expand</span>
  </button>` : "");

  $$("button[data-st]", tabs).forEach(b => b.onclick = () => { S.station = b.dataset.st; renderStation(); });
  const moreCard = $("#st-more-card");
  if (moreCard) moreCard.onclick = () => { S.stShowAll = true; renderStation(); };

  const s = d.stations.find(x => x.station === S.station) || d.stations[0];
  const labels = s.feeders.map((f, i) => s.critical[i] ? `${f} ★` : f);
  const off = s.plan.flat().reduce((a, b) => a + b, 0);
  kpiBand($("#st-kpis"), [
    { label: "Peak demand", value: fmt(s.peak_forecast), unit: "MW" },
    { label: "Hours short of supply", value: s.short_hours, cls: s.short_hours ? "warn" : "good" },
    { label: "Feeder-hours off", value: off },
    { label: "Tightest headroom", value: fmt(s.headroom_min), unit: "MW", cls: s.headroom_min < 0 ? "bad" : s.headroom_min < 1 ? "warn" : "good" },
    { label: "Expected cost", value: fmt(s.cost, 0), unit: `vs ${fmt(s.cost_nothing, 0)}` },
    { label: "Breaker risk hours", value: s.overload_hours.length, cls: s.overload_hours.length ? "bad" : "good" },
  ]);
  $("#st-load-title").textContent = `${s.station}: load by feeder vs supply`;

  // Color feeders by their daily usage (MWh) into 4 clear tiers with distinct shades per tier
  const TIER_SHADES = {
    high: ["#DC2626", "#EA580C", "#E11D48"],
    medHigh: ["#D97706", "#EAB308", "#CA8A04"],
    medium: ["#2563EB", "#3B82F6", "#0284C7"],
    low: ["#059669", "#0D9488", "#10B981"],
  };
  const totals = s.drawn.map((row, i) => ({
    i, id: s.feeders[i], label: labels[i], row, mwh: row.reduce((a, v) => a + v, 0),
  }));
  const sortedByUsage = [...totals].sort((a, b) => b.mwh - a.mwh);
  const nF = sortedByUsage.length || 1;
  const tierCounts = { high: 0, medHigh: 0, medium: 0, low: 0 };
  sortedByUsage.forEach((f, rank) => {
    const q = rank / nF;
    const tier = q < 0.25 ? "high" : q < 0.5 ? "medHigh" : q < 0.75 ? "medium" : "low";
    f.tier = tier;
    f.color = TIER_SHADES[tier][tierCounts[tier] % TIER_SHADES[tier].length];
    tierCounts[tier]++;
  });

  // Usage color legend
  $("#st-usage-legend").innerHTML = `<span class="usage-legend-title">Feeder usage:</span>`
    + [
      ["High", TIER_SHADES.high[0]],
      ["Med-high", TIER_SHADES.medHigh[0]],
      ["Medium", TIER_SHADES.medium[0]],
      ["Low", TIER_SHADES.low[0]],
    ].map(([name, col]) => `<span class="usage-key"><i class="usage-dot" style="background:${col}"></i>${name}</span>`).join("")
    + `<span class="usage-key">★ Critical</span>`;

  if (!S.stHidden[s.station]) S.stHidden[s.station] = {};
  const hiddenMap = S.stHidden[s.station];

  const drawStLoad = () => {
    const traces = [];
    // Stack heaviest feeders at bottom for visual stability
    sortedByUsage.forEach(f => {
      if (hiddenMap[f.id]) return;
      traces.push({
        type: "bar", name: f.label, x: HOURS, y: f.row,
        marker: { color: f.color, line: { color: c.panel, width: 0.6 } },
        hovertemplate: `${f.label}: %{y:.2f} MW (${fmt(f.mwh, 1)} MWh/day)<extra></extra>`,
      });
    });
    if (!hiddenMap.__demand) {
      traces.push({
        x: HOURS, y: HOURS.map(h => s.forecast.reduce((a, f) => a + f[h], 0)),
        name: "Forecast demand", line: { color: c.ink, dash: "dot", width: 2, shape: "hv" },
      });
    }
    if (!hiddenMap.__supply) {
      traces.push({
        x: HOURS, y: s.supply,
        name: "Available supply", line: { color: c.red, width: 3, shape: "hv" },
      });
    }
    plot("ch-st-load", traces, {
      barmode: "stack", showlegend: false,
      margin: { l: 48, r: 12, t: 10, b: 40 },
      xaxis: { dtick: 1, title: { text: "Hour" } },
      yaxis: { title: { text: "MW" } },
    });
  };

  const renderSeriesBar = () => {
    const bar = $("#st-series-bar");
    const lineBtns = [
      { key: "__supply", label: "Available supply", cls: "line", col: c.red },
      { key: "__demand", label: "Forecast demand", cls: "dash", col: c.ink },
    ].map(l => `<button type="button" class="series-btn" data-key="${l.key}" aria-pressed="${!hiddenMap[l.key]}">
      <i class="swatch ${l.cls}" style="background:${l.col};color:${l.col}"></i>${l.label}
    </button>`).join("");

    const feederBtns = sortedByUsage.map(f => `<button type="button" class="series-btn" data-key="${f.id}" aria-pressed="${!hiddenMap[f.id]}" title="Click to show or hide ${f.label}">
      <i class="swatch" style="background:${f.color}"></i>${esc(f.label)}<span class="mwh">${fmt(f.mwh, 0)} MWh</span>
    </button>`).join("");

    bar.innerHTML = `<div class="series-fixed">${lineBtns}</div>
      <span class="series-sep" aria-hidden="true"></span>
      <div class="series-slider">
        <button type="button" class="series-nav" data-dir="-1" aria-label="Scroll feeders left">‹</button>
        <div class="series-track">${feederBtns}</div>
        <button type="button" class="series-nav" data-dir="1" aria-label="Scroll feeders right">›</button>
      </div>
      <span class="series-sep" aria-hidden="true"></span>
      <div class="series-bulk"><button type="button" data-bulk="all">All</button><button type="button" data-bulk="feeders-off">Hide feeders</button></div>`;

    const track = $(".series-track", bar);
    $$(".series-nav", bar).forEach(nav => nav.onclick = () => {
      track.scrollBy({ left: Number(nav.dataset.dir) * 220, behavior: "smooth" });
    });
    attachDragScroll(track);

    $$("button[data-key]", bar).forEach(btn => btn.onclick = () => {
      const k = btn.dataset.key;
      hiddenMap[k] = !hiddenMap[k];
      btn.setAttribute("aria-pressed", String(!hiddenMap[k]));
      drawStLoad();
    });
    bar.querySelector('[data-bulk="all"]').onclick = () => {
      Object.keys(hiddenMap).forEach(k => delete hiddenMap[k]);
      renderSeriesBar(); drawStLoad();
    };
    bar.querySelector('[data-bulk="feeders-off"]').onclick = () => {
      sortedByUsage.forEach(f => { hiddenMap[f.id] = true; });
      renderSeriesBar(); drawStLoad();
    };
  };

  renderSeriesBar();
  drawStLoad();
  // Clean 24-hour Gantt-style Switching Plan (mutually exclusive ON/OFF segments)
  const planEl = $("#ch-st-plan");
  const hourTotals = HOURS.map(h => s.plan.reduce((acc, row) => acc + row[h], 0));
  const maxHourOff = Math.max(1, ...hourTotals);

  const feederRowsHtml = s.feeders.map((f, i) => {
    const row = s.plan[i];
    const isCrit = Boolean(s.critical[i]);
    const totalOff = row.reduce((a, b) => a + b, 0);
    let segmentsHtml = "";
    if (isCrit) {
      segmentsHtml = `<div class="sw-seg crit" style="grid-column:span 24">★ Critical — always powered</div>`;
    } else {
      const segs = [];
      let h = 0;
      while (h < 24) {
        const isOff = Boolean(row[h]);
        const start = h;
        let mwh = 0;
        while (h < 24 && Boolean(row[h]) === isOff) { mwh += s.forecast[i][h]; h++; }
        const span = h - start;
        const rangeTxt = `${String(start).padStart(2, "0")}:00–${String(h).padStart(2, "0")}:00`;
        if (isOff) {
          const shortTxt = span >= 2 ? `${String(start).padStart(2, "0")}–${String(h).padStart(2, "0")}` : `${String(start).padStart(2, "0")}h`;
          segs.push(`<div class="sw-seg off" style="grid-column:span ${span}" title="${esc(labels[i])} switched OFF ${rangeTxt} (${span}h · ~${fmt(mwh, 1)} MWh shed)">${shortTxt}</div>`);
        } else {
          segs.push(`<div class="sw-seg on" style="grid-column:span ${span}" title="${esc(labels[i])} powered ON ${rangeTxt} (${span}h)"></div>`);
        }
      }
      segmentsHtml = segs.join("");
    }
    const totalCls = isCrit ? "crit" : totalOff ? "off" : "on";
    const totalTxt = isCrit ? "Protected" : totalOff ? `${totalOff}h off` : "Always ON";
    return `<div class="sw-row">
      <div class="sw-label" title="${esc(labels[i])} (${esc(s.category[i])})"><span>${esc(labels[i])}</span><span class="sw-cat">${esc(s.category[i])}</span></div>
      <div class="sw-track">${segmentsHtml}</div>
      <div class="sw-total ${totalCls}">${totalTxt}</div>
    </div>`;
  }).join("");

  const headHours = HOURS.map(h => `<span class="sw-hr-cell${h % 6 === 0 ? " q" : ""}" title="${String(h).padStart(2, "0")}:00–${String(h + 1).padStart(2, "0")}:00">${String(h).padStart(2, "0")}</span>`).join("");
  const guideCols = HOURS.map(() => `<i></i>`).join("");
  const footBars = hourTotals.map((cnt, h) => {
    const pctH = cnt ? Math.max(18, Math.round((cnt / maxHourOff) * 100)) : 8;
    const cls = cnt >= 3 ? "hot" : cnt >= 1 ? "warm" : "";
    return `<div class="sw-bar-col ${cls}" title="${String(h).padStart(2, "0")}:00 — ${cnt} of ${s.feeders.length} feeders switched off">
      <span class="sw-bar-num">${cnt || ""}</span>
      <span class="sw-bar-fill" style="height:${pctH}%"></span>
    </div>`;
  }).join("");

  planEl.innerHTML = `<div class="sw-grid">
    <div class="sw-row sw-row-head">
      <div class="sw-label muted">Feeder</div>
      <div class="sw-hours-wrap"><div class="sw-hours-title">Hours</div><div class="sw-hours">${headHours}</div></div>
      <div class="sw-total muted">Total</div>
    </div>
    <div class="sw-body">
      <div class="sw-guides" aria-hidden="true"><span></span><div class="sw-guide-cols">${guideCols}</div><span></span></div>
      ${feederRowsHtml}
    </div>
    <div class="sw-row sw-row-foot">
      <div class="sw-foot-label"><strong>Off per hour</strong><span>out of ${s.feeders.length} feeders</span></div>
      <div class="sw-foot-bars">${footBars}</div>
      <div class="sw-total muted">${off}h total</div>
    </div>
  </div>`;
  const head = HOURS.map(h => s.supply[h] - s.drawn.reduce((a, f) => a + f[h], 0));
  plot("ch-st-head", [{ type: "bar", x: HOURS, y: head, marker: { color: head.map(v => v < 0 ? c.red : v < 1 ? c.amber : c.green) },
    hovertemplate: "%{x}:00 %{y:.2f} MW spare<extra></extra>" }], { hovermode: "closest", xaxis: { dtick: 2 }, yaxis: { title: { text: "MW" } } });
  const thr = S.status.threshold;
  plot("ch-st-trip", [{ type: "heatmap", z: s.trip, x: BLOCKS, y: labels, colorscale: heatScale(), zmin: 0, zmax: Math.max(0.5, ...s.trip.flat()),
    text: s.trip.map(r => r.map(v => `${Math.round(v * 100)}%${v >= thr ? " ⚑" : ""}`)), texttemplate: "%{text}", textfont: { size: 11 },
    colorbar: { thickness: 10, tickformat: ".0%" }, xgap: 2, ygap: 2, hovertemplate: "%{y} %{x}: %{z:.1%}<extra></extra>" }],
    { hovermode: "closest", margin: { l: 64, r: 8, t: 4, b: 30 }, yaxis: { autorange: "reversed" } });
  const runs = row => {
    const out = []; let h = 0;
    while (h < 24) {
      if (row[h]) { const a = h; while (h < 24 && row[h]) h++; out.push(`${String(a).padStart(2, "0")}:00–${String(h).padStart(2, "0")}:00`); }
      else h++;
    }
    return out;
  };
  const maxPeakMw = Math.max(0.1, ...s.forecast.map(row => Math.max(...row)));
  const tbl = $("#st-table");
  tbl.className = "tbl tbl-sched";
  tbl.innerHTML = `<thead><tr><th>Feeder</th><th>Type</th><th class="num">Priority</th><th>Switch-off windows</th><th class="num">Off</th><th class="num">Peak MW</th><th class="num">Max trip risk</th></tr></thead><tbody>`
    + s.feeders.map((f, i) => {
      const isCrit = Boolean(s.critical[i]);
      const winList = runs(s.plan[i]);
      const offH = s.plan[i].reduce((a, b) => a + b, 0);
      const peakMw = Math.max(...s.forecast[i]);
      const peakPct = Math.round((peakMw / maxPeakMw) * 100);
      const maxRisk = Math.max(...s.trip[i]);
      const riskPct = Math.round(maxRisk * 100);
      const riskCls = maxRisk >= 0.4 ? "high" : maxRisk >= thr ? "med" : "low";
      const prioWord = isCrit ? "Critical" : s.priority[i] >= 3 ? "High" : s.priority[i] >= 2 ? "Med" : "Normal";
      const winHtml = winList.length
        ? `<div class="fs-windows">${winList.map(w => `<span class="fs-win">${w}</span>`).join("")}</div>`
        : `<span class="fs-none">${isCrit ? "Protected (never shed)" : "No shedding"}</span>`;
      const offTag = offH ? `<span class="tag fail">${offH}h</span>` : `<span class="tag pass">0h</span>`;
      return `<tr>
        <td><span class="fs-feeder">${esc(f)}${isCrit ? ` <span class="tag info">★ Critical</span>` : ""}</span></td>
        <td><span class="fs-type">${esc(s.category[i])}</span></td>
        <td class="num"><span class="fs-prio"><b>${s.priority[i]}</b> · ${prioWord}</span></td>
        <td>${winHtml}</td>
        <td class="num">${offTag}</td>
        <td class="num"><div class="fs-peak"><span>${fmt(peakMw, 2)}</span><span class="fs-peak-bar"><i style="width:${peakPct}%"></i></span></div></td>
        <td class="num"><span class="fs-risk ${riskCls}">${riskPct}%</span></td>
      </tr>`;
    }).join("") + "</tbody>";
}

/* ------------------------------------------------------------------ alerts */
async function renderAlerts() {
  if (!S.alerts) S.alerts = await api("/api/alerts");
  const c = C(); const A = S.alerts;
  const cats = [...new Set(A.map(a => a.category))];
  const catSel = $("#al-cat");
  if (catSel.options.length !== cats.length + 1) catSel.innerHTML = `<option value="all">All types</option>` + cats.map(x => `<option>${x}</option>`).join("");
  const sev = $("#al-sev");
  if (!sev.children.length) {
    sev.innerHTML = ["all", "critical", "warning", "info"].map(s => `<button type="button" data-s="${s}" aria-pressed="${s === S.sev}">${s === "all" ? "All" : s[0].toUpperCase() + s.slice(1)}</button>`).join("");
    $$("button", sev).forEach(b => b.onclick = () => { S.sev = b.dataset.s; S.alPage = 1; $$("button", sev).forEach(x => x.setAttribute("aria-pressed", x === b)); drawList(); });
    catSel.onchange = () => { S.alPage = 1; drawList(); };
    $("#al-status").onchange = () => { S.alPage = 1; drawList(); };
    $("#al-day").onchange = () => { S.alPage = 1; drawList(); };
  }
  const open = A.filter(a => a.status === "open" && a.date);
  const dates = S.status.days.map(d => d.date);
  plot("ch-al-day", ["critical", "warning", "info"].map(s => ({ type: "bar", name: s[0].toUpperCase() + s.slice(1),
    x: dates.map(d => d.slice(5)), y: dates.map(d => open.filter(a => a.date === d && a.severity === s).length),
    marker: { color: { critical: c.red, warning: c.amber, info: c.blue }[s] } })), { barmode: "stack", margin: { l: 36, r: 8, t: 34, b: 40 }, xaxis: { type: "category" } });
  const byCat = cats.map(k => A.filter(a => a.category === k && a.status === "open").length);
  plot("ch-al-type", [{ type: "bar", orientation: "h", y: cats, x: byCat, marker: { color: c.blue }, hovertemplate: "%{y}: %{x}<extra></extra>" }],
    { hovermode: "closest", margin: { l: 120, r: 8, t: 4, b: 30 }, yaxis: { autorange: "reversed" } });
  drawList();
}
function drawList() {
  const PER_PAGE = 10;
  const day = S.status.days.find(d => d.window === S.day)?.date;
  const st = $("#al-status").value, cat = $("#al-cat").value, only = $("#al-day").checked;
  const rows = S.alerts.filter(a => (S.sev === "all" || a.severity === S.sev) && (cat === "all" || a.category === cat)
    && (st === "all" || a.status === st) && (!only || !a.date || a.date === day));
  const list = $("#alert-list");
  const pager = $("#al-pager");
  const countEl = $("#al-count");
  if (!rows.length) {
    countEl.textContent = "0 alerts";
    pager.hidden = true;
    list.innerHTML = `<li class="empty">No alerts match these filters. Change the filters or pick another day.</li>`;
    return;
  }
  const totalPages = Math.max(1, Math.ceil(rows.length / PER_PAGE));
  if (S.alPage > totalPages) S.alPage = totalPages;
  if (S.alPage < 1) S.alPage = 1;
  const start = (S.alPage - 1) * PER_PAGE;
  const pageRows = rows.slice(start, start + PER_PAGE);
  countEl.textContent = `Showing ${start + 1}–${start + pageRows.length} of ${rows.length}`;

  list.innerHTML = pageRows.map(a => `<li class="alert" data-sev="${a.severity}" data-status="${a.status}">
    <span class="bar" aria-hidden="true"></span>
    <div class="body"><h3>${esc(a.title)}</h3><p>${esc(a.detail)}</p>
      <div class="meta"><span class="tag ${a.severity}">${a.severity}</span><span>${esc(a.category)}</span>${a.date ? `<span>${a.date}</span>` : ""}
      ${a.station ? `<span>${a.station}</span>` : ""}<span class="tag">${a.status}</span>${a.updated ? `<span>updated ${a.updated.slice(5, 16)}</span>` : ""}</div></div>
    <div class="acts">${a.status !== "acknowledged" && a.status !== "resolved" ? `<button class="btn small ghost" data-id="${a.id}" data-to="acknowledged">Acknowledge</button>` : ""}
      ${a.status !== "resolved" ? `<button class="btn small" data-id="${a.id}" data-to="resolved">Resolve</button>` : `<button class="btn small ghost" data-id="${a.id}" data-to="open">Reopen</button>`}</div></li>`).join("");
  $$("button[data-id]", list).forEach(b => b.onclick = async () => {
    await post(`/api/alerts/${b.dataset.id}`, { status: b.dataset.to });
    S.alerts.find(a => a.id === b.dataset.id).status = b.dataset.to;
    toast(b.dataset.to === "resolved" ? "Alert resolved" : b.dataset.to === "acknowledged" ? "Alert acknowledged" : "Alert reopened");
    drawList(); poll();
  });

  if (totalPages <= 1) { pager.hidden = true; return; }
  pager.hidden = false;
  const nums = [];
  for (let p = 1; p <= totalPages; p++) {
    if (p === 1 || p === totalPages || Math.abs(p - S.alPage) <= 1) nums.push(p);
    else if (nums[nums.length - 1] !== "…") nums.push("…");
  }
  pager.innerHTML = `<span class="pager-info">Page ${S.alPage} of ${totalPages} (${rows.length} alerts)</span>
    <div class="pager-btns">
      <button type="button" class="pager-btn" data-p="${S.alPage - 1}" ${S.alPage === 1 ? "disabled" : ""}>‹ Prev</button>
      ${nums.map(p => p === "…" ? `<span class="pager-dots">…</span>`
        : `<button type="button" class="pager-btn" data-p="${p}" ${p === S.alPage ? 'aria-current="page"' : ""}>${p}</button>`).join("")}
      <button type="button" class="pager-btn" data-p="${S.alPage + 1}" ${S.alPage === totalPages ? "disabled" : ""}>Next ›</button>
    </div>`;
  $$("button[data-p]", pager).forEach(b => b.onclick = () => {
    S.alPage = Number(b.dataset.p);
    drawList();
    $("#page-alerts .filters").scrollIntoView({ behavior: "smooth", block: "nearest" });
  });
}

/* ------------------------------------------------------------------ what-if */
async function renderWhatIf() {
  const d = await getDay();
  const ss = $("#wi-station");
  if (!ss.options.length) {
    ss.innerHTML = d.stations.map(s => `<option>${s.station}</option>`).join("");
    ["wi-supply", "wi-demand"].forEach(id => $("#" + id).addEventListener("input", () => { showSliders(); scheduleWI(); }));
    ss.addEventListener("change", () => { fillFailed(); scheduleWI(); });
    $("#wi-failed").addEventListener("change", scheduleWI);
    $("#wi-reset").addEventListener("click", () => { $("#wi-supply").value = 0; $("#wi-demand").value = 0; $("#wi-failed").value = ""; showSliders(); scheduleWI(); });
  }
  if (S.station) ss.value = S.station;
  const q = new URLSearchParams(location.hash.split("?")[1] || "");
  if (q.has("supply")) $("#wi-supply").value = q.get("supply");
  if (q.has("demand")) $("#wi-demand").value = q.get("demand");
  fillFailed(q.get("failed"));
  showSliders();
  // coming back to the page with the same inputs: show the cached result instead of re-optimising
  const key = wiInputsKey();
  if (S.wiLast && S.wiKey === key && S.wiRun === S.lastRun) { setWILoading(false); drawWI(S.wiLast); return; }
  runWI();
}
const wiInputsKey = () => [S.day, $("#wi-station").value, $("#wi-supply").value, $("#wi-demand").value, $("#wi-failed").value].join("|");
function fillFailed(sel) {
  const d = S.dayData[S.day]; const s = d.stations.find(x => x.station === $("#wi-station").value);
  $("#wi-failed").innerHTML = `<option value="">None</option>` + s.feeders.map((f, i) => `<option value="${f}">${f}${s.critical[i] ? " (critical)" : ""}</option>`).join("");
  if (sel) $("#wi-failed").value = sel;
}
function showSliders() {
  const v = x => (x > 0 ? "+" : "") + x + "%";
  $("#wi-supply-v").textContent = v(+$("#wi-supply").value); $("#wi-demand-v").textContent = v(+$("#wi-demand").value);
}
function setWILoading(on, station) {
  const sk = $("#wi-skeleton"), ct = $("#wi-content");
  if (!sk || !ct) return;
  if (on && station) $("#wi-skel-text").textContent = `Re-optimising switching plan for ${station}…`;
  sk.hidden = !on;
  ct.hidden = on;
}
function scheduleWI() {
  clearTimeout(S.wiTimer);
  setWILoading(true, $("#wi-station").value);
  S.wiTimer = setTimeout(runWI, 350);
}
async function runWI() {
  const st = $("#wi-station").value; S.station = st;
  const seq = (S.wiSeq = (S.wiSeq || 0) + 1);
  setWILoading(true, st);
  let r;
  try {
    r = await post("/api/whatif", { window: S.day, station: st, supply_pct: +$("#wi-supply").value, demand_pct: +$("#wi-demand").value, failed: $("#wi-failed").value || null });
  } catch (e) {
    if (seq === S.wiSeq) { setWILoading(false); toast(`What-if failed: ${e.message}`); }
    return;
  }
  if (seq !== S.wiSeq) return;
  setWILoading(false);
  S.wiLast = r; S.wiKey = wiInputsKey(); S.wiRun = S.lastRun;
  drawWI(r);
}
function drawWI(r) {
  const b = r.base, s = r.scenario, c = C();
  const dc = s.cost - b.cost;
  kpiBand($("#wi-kpis"), [
    { label: "Expected cost", value: fmt(s.cost, 0), unit: `${dc >= 0 ? "+" : ""}${fmt(dc, 0)} vs now`, cls: dc > 0 ? "warn" : "good" },
    { label: "Feeder-hours off", value: s.shed_hours, unit: `${s.shed_hours - b.shed_hours >= 0 ? "+" : ""}${s.shed_hours - b.shed_hours}` },
    { label: "Breaker risk hours", value: s.overload.length, cls: s.overload.length ? "bad" : "good" },
    { label: "Peak demand", value: fmt(Math.max(...s.demand)), unit: "MW" },
  ]);
  plot("ch-wi-load", [
    { x: HOURS, y: b.supply, name: "Supply now", line: { color: c.red, width: 1.5, dash: "dot", shape: "hv" } },
    { x: HOURS, y: s.supply, name: "Supply in scenario", line: { color: c.red, width: 3, shape: "hv" } },
    { x: HOURS, y: b.load, name: "Load after current plan", line: { color: c.muted, width: 1.5, dash: "dot", shape: "hv" } },
    { x: HOURS, y: s.load, name: "Load after new plan", fill: "tozeroy", fillcolor: c.blueSoft, line: { color: c.blue, width: 2, shape: "hv" } },
    { x: HOURS, y: s.demand, name: "Scenario demand", line: { color: c.ink, width: 1.5, dash: "dash", shape: "hv" } },
  ], { xaxis: { dtick: 2, title: { text: "Hour" } }, yaxis: { title: { text: "MW" } } });
  // Clean, zero-scroll expandable Feeder Diff List for "How the switching plan changes"
  const z = b.plan.map((row, i) => row.map((v, h) => v && s.plan[i][h] ? 3 : s.plan[i][h] ? 2 : v ? 1 : 0));
  const counts = [0, 0, 0, 0];
  z.forEach(row => row.forEach(v => { counts[v]++; }));

  $("#wi-plan-legend").innerHTML = [
    ["sw-key-wi-add", `Added off (+${counts[2]}h)`],
    ["sw-key-wi-rem", `Restored ON (-${counts[1]}h)`],
    ["sw-key-wi-same", `Unchanged off (${counts[3]}h)`],
  ].map(([cls, txt]) => `<span class="usage-key"><i class="usage-dot ${cls}"></i>${txt}</span>`).join("");

  const spansOf = (row, code) => {
    const out = []; let h = 0;
    while (h < 24) {
      if (row[h] === code) { const a = h; while (h < 24 && row[h] === code) h++; out.push(`${String(a).padStart(2, "0")}:00–${String(h).padStart(2, "0")}:00`); }
      else h++;
    }
    return out;
  };

  const items = r.feeders.map((f, i) => {
    const row = z[i];
    const baseOff = b.plan[i].reduce((a, v) => a + v, 0);
    const scenOff = s.plan[i].reduce((a, v) => a + v, 0);
    const addH = row.filter(v => v === 2).length;
    const remH = row.filter(v => v === 1).length;
    return { f, i, row, isFailed: f === r.failed, baseOff, scenOff, delta: scenOff - baseOff, changed: addH + remH };
  }).sort((a, b2) => (b2.isFailed - a.isFailed) || (b2.changed - a.changed) || (b2.delta - a.delta));

  const codeCls = { 0: "", 1: "rem", 2: "add", 3: "same" };
  const codeWord = { 0: "Stays ON", 1: "Restored ON", 2: "Newly OFF", 3: "Still OFF" };

  const listEl = $("#ch-wi-plan");
  listEl.innerHTML = items.map(it => {
    const spark = it.row.map((v, h) => `<i class="${codeCls[v]}" title="${String(h).padStart(2, "0")}:00 — ${codeWord[v]}"></i>`).join("");
    const badge = it.isFailed ? `<span class="tag fail">Failed</span>`
      : it.delta > 0 ? `<span class="tag fail">+${it.delta}h off</span>`
      : it.delta < 0 ? `<span class="tag pass">${it.delta}h off</span>`
      : it.changed > 0 ? `<span class="tag warn">Shifted</span>`
      : `<span class="tag">No change</span>`;

    const added = spansOf(it.row, 2);
    const restored = spansOf(it.row, 1);
    const same = spansOf(it.row, 3);
    const detailRows = [];
    if (added.length) detailRows.push(`<div class="wi-diff-group"><span class="wi-diff-group-lbl add">Added switch-offs</span><div class="fs-windows">${added.map(w => `<span class="fs-win">${w}</span>`).join("")}</div></div>`);
    if (restored.length) detailRows.push(`<div class="wi-diff-group"><span class="wi-diff-group-lbl rem">Restored (now ON)</span><div class="fs-windows">${restored.map(w => `<span class="fs-win">${w}</span>`).join("")}</div></div>`);
    if (same.length) detailRows.push(`<div class="wi-diff-group"><span class="wi-diff-group-lbl same">Unchanged off</span><div class="fs-windows">${same.map(w => `<span class="fs-win">${w}</span>`).join("")}</div></div>`);
    if (!detailRows.length) detailRows.push(`<div class="muted">Powered ON all 24 hours in both plans.</div>`);

    return `<div class="wi-diff-item">
      <button type="button" class="wi-diff-row" aria-expanded="false">
        <span class="wi-diff-id">${esc(it.f)}</span>
        <span class="wi-diff-hrs">${it.baseOff}h → <b>${it.scenOff}h</b> off</span>
        <div><div class="wi-spark">${spark}</div><div class="wi-diff-axis"><span>00:00</span><span>06:00</span><span>12:00</span><span>18:00</span><span>24:00</span></div></div>
        <span class="wi-diff-delta">${badge}</span>
        <span class="wi-diff-chev" aria-hidden="true">▾</span>
      </button>
      <div class="wi-diff-detail" hidden>${detailRows.join("")}</div>
    </div>`;
  }).join("");

  $$(".wi-diff-row", listEl).forEach(btn => btn.onclick = () => {
    const item = btn.closest(".wi-diff-item");
    const detail = $(".wi-diff-detail", item);
    const open = !item.classList.contains("open");
    item.classList.toggle("open", open);
    btn.setAttribute("aria-expanded", String(open));
    detail.hidden = !open;
  });
}

/* ------------------------------------------------------------------ assistant */
const EXAMPLES = ["Which feeders have the highest trip risk?", "What happens if supply decreases by 10% at GS2?", "When is GS4 short of supply?",
  "Show the switching plan for F12", "What if F07 fails?", "Peak demand tomorrow", "Any critical alerts?", "Is the model healthy?"];
function renderAssistant() {
  if (!S.chatInit) {
    S.chatInit = true;
    $("#chips").innerHTML = EXAMPLES.map(e => `<button type="button">${e}</button>`).join("");
    $$("#chips button").forEach(b => b.onclick = () => ask(b.textContent));
    $("#chat-form").addEventListener("submit", e => { e.preventDefault(); const q = $("#chat-input").value.trim(); if (q) ask(q); $("#chat-input").value = ""; });
    addMsg("bot", `<p>Ask me about tomorrow's forecast, trip risk, switching plan, supply, alerts or system health, or try a what-if. I use the live results for ${esc(dayLabel())}.</p>`);
  }
  $("#chat-input").focus({ preventScroll: true });
}
function addMsg(who, html) { const li = document.createElement("li"); li.className = `msg ${who}`; li.innerHTML = html; $("#chat-log").append(li); li.scrollIntoView({ block: "end", behavior: "smooth" }); }
/* progressive "working on it" bubble: stages tick off while the answer is prepared */
function thinkingMsg(q) {
  const whatIf = /what if|what happens|simulate|scenario|fail|drop|decreas|increas|cut/i.test(q);
  const steps = ["Reading your question", `Looking up live results for ${dayLabel() || "the selected day"}`,
    whatIf ? "Re-optimising the switching plan" : "Checking forecast, trip risk and plan", "Writing the answer"];
  const li = document.createElement("li");
  li.className = "msg bot pending";
  li.setAttribute("aria-busy", "true");
  li.innerHTML = `<ol class="think-steps">${steps.map((s, i) => `<li class="${i ? "" : "active"}"><span class="think-ico" aria-hidden="true"></span>${esc(s)}</li>`).join("")}</ol>
    <div class="think-bar" aria-hidden="true"><i></i></div>`;
  $("#chat-log").append(li);
  li.scrollIntoView({ block: "end", behavior: "smooth" });
  const items = $$(".think-steps li", li), bar = $(".think-bar i", li), t0 = performance.now();
  const at = [0, 700, 1900, 3600];               // ms at which each stage starts
  const tick = () => {
    const t = performance.now() - t0;
    items.forEach((el, i) => {
      const next = at[i + 1] ?? Infinity;
      el.className = t >= next ? "done" : t >= at[i] ? "active" : "";
    });
    bar.style.width = `${(92 * (1 - Math.exp(-t / 3500))).toFixed(1)}%`;
  };
  tick();
  const timer = setInterval(tick, 120);
  return { done() { clearInterval(timer); bar.style.width = "100%"; li.remove(); } };
}
function setChatBusy(on) {
  $("#chat-input").disabled = on;
  $$("#chat-form button, #chips button").forEach(b => b.disabled = on);
  if (!on) $("#chat-input").focus({ preventScroll: true });
}
async function ask(q) {
  if (S.chatBusy) return;
  S.chatBusy = true; setChatBusy(true);
  addMsg("user", esc(q));
  S.chat = S.chat || [];
  const thinking = thinkingMsg(q);
  try {
    const r = await post("/api/ask", { question: q, window: S.day, history: S.chat.slice(-8) }).finally(() => {
      thinking.done(); S.chatBusy = false; setChatBusy(false);
    });
    S.chat.push({ role: "user", text: q }, { role: "assistant", text: r.text });
    const src = r.source === "gemini" ? `<span class="src" title="${esc(r.model ?? "")}">Gemini</span>`
      : `<span class="src off" title="${esc(r.fallback_reason ?? "No Gemini key set")}">offline</span>`;
    let h = `<p>${esc(r.text)}</p>`;
    if (r.table) h += `<div class="table-wrap"><table class="tbl"><thead><tr>${r.table.columns.map(x => `<th>${esc(x)}</th>`).join("")}</tr></thead><tbody>`
      + r.table.rows.map(row => `<tr>${row.map(v => `<td>${esc(v)}</td>`).join("")}</tr>`).join("") + "</tbody></table></div>";
    if (r.suggestions) h += `<p class="go">${r.suggestions.map(s => `<button class="btn small ghost" data-q="${esc(s)}">${esc(s)}</button>`).join(" ")}</p>`;
    if (r.action) {
      const a = r.action; const label = { overview: "Open overview", stations: `Open ${a.station ?? "station"} detail`, whatif: "Open in the what-if simulator",
        alerts: "Open alerts", health: "Open system health" }[a.page];
      const hash = a.page === "whatif" ? `whatif?supply=${a.supply ?? 0}&demand=${a.demand ?? 0}${a.failed ? `&failed=${a.failed}` : ""}` : a.page;
      if (label) h += `<p class="go"><a class="btn small ghost" href="#${hash}" data-st="${a.station ?? ""}">${label}</a></p>`;
    }
    addMsg("bot", h + `<p class="src-row">${src}</p>`);
    $$("#chat-log button[data-q]").forEach(b => b.onclick = () => ask(b.dataset.q));
    $$("#chat-log a[data-st]").forEach(a => a.onclick = () => { if (a.dataset.st) S.station = a.dataset.st; });
  } catch (e) { addMsg("bot", `<p>That did not work: ${esc(e.message)}</p>`); }
}

/* ------------------------------------------------------------------ reports */
async function renderReports() {
  const inlineUrl = `/api/report/day/${S.day}.pdf`;
  const dlUrl = `${inlineUrl}?download=1`;
  $("#dl-pdf").href = dlUrl;
  $("#dl-pdf-day").textContent = dayLabel();
  $("#pdf-preview-sub").textContent = `Actual PDF preview for ${dayLabel()}`;
  $("#pdf-open-tab").href = dlUrl;

  const reps = await api("/api/reports");
  $("#rep-table").innerHTML = `<thead><tr><th>File</th><th>Type</th><th class="num">Size</th><th>Created</th></tr></thead><tbody>`
    + (reps.length ? reps.map(r => `<tr><td><a href="/reports/${encodeURIComponent(r.name)}">${esc(r.name)}</a></td><td>${r.kind.toUpperCase()}</td><td class="num">${r.size_kb} KB</td><td>${r.created}</td></tr>`).join("")
       : `<tr><td colspan="4">Reports appear here after the first automatic run.</td></tr>`) + "</tbody>";

  const body = $("#pdf-preview-body");
  if (body.dataset.day == S.day && body.dataset.rendered === "1") return;
  body.dataset.day = S.day;
  body.dataset.rendered = "0";
  body.innerHTML = `<div class="muted" style="text-align:center;padding:36px 0">Rendering PDF preview…</div>`;

  try {
    if (typeof pdfjsLib === "undefined") throw new Error("PDF viewer library not loaded");
    pdfjsLib.GlobalWorkerOptions.workerSrc = "/static/vendor/pdf.worker.min.js";
    const resp = await fetch(inlineUrl);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const bytes = await resp.arrayBuffer();
    if (body.dataset.day != S.day) return;

    const pdf = await pdfjsLib.getDocument({ data: bytes }).promise;
    const wrap = document.createElement("div");
    wrap.className = "pdf-canvas-wrap";
    const scale = Math.min(2, Math.max(1.35, window.devicePixelRatio || 1.5));

    for (let p = 1; p <= pdf.numPages; p++) {
      const page = await pdf.getPage(p);
      const viewport = page.getViewport({ scale });
      const card = document.createElement("div");
      card.className = "pdf-page-card";
      const canvas = document.createElement("canvas");
      canvas.width = viewport.width;
      canvas.height = viewport.height;
      await page.render({ canvasContext: canvas.getContext("2d"), viewport }).promise;
      card.appendChild(canvas);
      const footer = document.createElement("div");
      footer.className = "pdf-page-num";
      footer.textContent = `Page ${p} of ${pdf.numPages}`;
      card.appendChild(footer);
      wrap.appendChild(card);
    }
    if (body.dataset.day != S.day) return;
    body.innerHTML = "";
    body.appendChild(wrap);
    body.dataset.rendered = "1";
  } catch (e) {
    body.innerHTML = `<div class="muted" style="text-align:center;padding:36px 0">Could not render PDF preview (${esc(e.message)}). Use <b>Download PDF</b> above.</div>`;
  }
}

/* ------------------------------------------------------------------ health */
async function renderHealth() {
  if (!S.health) S.health = await api("/api/health");
  const h = S.health; const c = C(); const m = h.metrics;
  const word = { healthy: "Everything looks healthy.", attention: "A few items need a closer look.", failing: "Some checks need immediate attention." }[h.overall];
  $("#hl-lede").textContent = `${word} Last checked ${h.checked}. Any issues also appear on the Alerts page.`;
  const areaMeta = {
    Model: { title: "Prediction accuracy", desc: "How closely forecasts match real demand and trips" },
    Data: { title: "Meter data quality", desc: "Checks for missing, stuck, or faulty meter readings" },
    Drift: { title: "Pattern changes", desc: "Detects unusual shifts in weather or power usage" },
    Predictions: { title: "Safety checks", desc: "Confirms every forecast and plan stays realistic" },
    Pipeline: { title: "Automatic updates", desc: "Confirms scheduled runs finished on time" },
  };
  $("#hl-areas").innerHTML = Object.entries(h.areas).map(([a, s]) => {
    const info = areaMeta[a] || { title: a, desc: "" };
    return `<div class="area" data-s="${s}"><h3>${info.title} <span class="tag ${s}">${{ pass: "Good", warn: "Watch", fail: "Needs fix" }[s]}</span></h3><p>${info.desc}</p></div>`;
  }).join("");
  const f = m.fit || {};
  plot("ch-hl-acc", [
    { type: "bar", name: "Past data", x: ["Demand error (MW, lower is better)", "Trip accuracy (out of 1.0)"], y: [f.b_train_rmse, f.a_train_auc], marker: { color: c.muted } },
    { type: "bar", name: "Test checks", x: ["Demand error (MW, lower is better)", "Trip accuracy (out of 1.0)"], y: [f.b_cv_rmse ?? m.b_cv?.rmse, f.a_cv_auc ?? m.a_cv?.auc], marker: { color: c.blue } },
    { type: "bar", name: "New months", x: ["Demand error (MW, lower is better)", "Trip accuracy (out of 1.0)"], y: [f.b_forward_rmse, f.a_forward_auc], marker: { color: c.green } },
    { type: "bar", name: "Simple guess", x: ["Demand error (MW, lower is better)", "Trip accuracy (out of 1.0)"], y: [f.b_forward_baseline_rmse ?? m.baseline, m.a_cv?.auc_feeder_block_rate_baseline], marker: { color: c.amber } },
  ], { barmode: "group", hovermode: "closest", yaxis: { rangemode: "tozero" } });
  const driftLabels = { demand: "Power demand", trip_prob: "Trip risk", temp: "Temperature", humidity: "Humidity" };
  const dk = Object.keys(h.drift).map(k => driftLabels[k] || k), dv = Object.values(h.drift);
  plot("ch-hl-drift", [{ type: "bar", orientation: "h", y: dk, x: dv, marker: { color: dv.map(v => v == null ? c.line : v >= 0.25 ? c.red : v >= 0.1 ? c.amber : c.green) },
    hovertemplate: "%{y}: %{x:.2f} shift score<extra></extra>" }],
    { hovermode: "closest", margin: { l: 130, r: 12, t: 8, b: 30 }, yaxis: { autorange: "reversed" },
      xaxis: { title: { text: "Change score (lower = more normal)" }, range: [0, Math.max(0.3, ...dv.filter(v => v != null)) * 1.1] },
      shapes: [0.1, 0.25].map((x, i) => ({ type: "line", x0: x, x1: x, yref: "paper", y0: 0, y1: 1, line: { color: i ? c.red : c.amber, dash: "dot", width: 1.5 } })) });
  const dq = h.data_quality; const lab = dq.map(r => h.dates[r.window_id] ?? r.window_id);
  plot("ch-hl-dq", [["frozen", "Stuck meter readings", c.blue], ["missing", "Missing hours", c.muted], ["kw", "Wrong unit (kW vs MW)", c.amber], ["spike", "Impossible spikes", c.red], ["duplicates", "Duplicate entries", c.green]]
    .map(([k, n, col]) => ({ type: "bar", name: n, x: lab, y: dq.map(r => r[k]), marker: { color: col } })), { barmode: "stack", yaxis: { title: { text: "Readings fixed" } } });
  const runs = h.runs;
  plot("ch-hl-runs", [
    { x: runs.map(r => r.ts.slice(5, 16)), y: runs.map(r => r.runtime), name: "Update time (s)", type: "bar", marker: { color: runs.map(r => r.ok ? c.blue : c.red) } },
    { x: runs.map(r => r.ts.slice(5, 16)), y: runs.map(r => r.open_alerts), name: "Open alerts", yaxis: "y2", line: { color: c.amber, width: 2 }, mode: "lines+markers" },
  ], { yaxis: { title: { text: "Seconds" } }, yaxis2: { overlaying: "y", side: "right", showgrid: false, tickfont: { color: c.muted }, title: { text: "Alerts", font: { color: c.muted } } }, xaxis: { type: "category" } });
  const statusWord = { pass: "Good", warn: "Watch", fail: "Needs fix" };
  $("#hl-table").innerHTML = `<thead><tr><th>Area</th><th>Check</th><th>Status</th><th>Detail</th></tr></thead><tbody>`
    + h.checks.map(x => `<tr><td>${esc((areaMeta[x.area]?.title) || x.area)}</td><td>${esc(x.name)}</td><td><span class="tag ${x.status}">${statusWord[x.status] || x.status}</span></td><td>${esc(x.detail)}</td></tr>`).join("") + "</tbody>";
}

poll();
