/* FEEDER-24 control room client. Everything refreshes by itself: the page polls the server, and when the
   automatic pipeline finishes a new run the current view is re-drawn with the new results. */
"use strict";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const S = { status: null, lastRun: null, day: null, page: "overview", station: null, dayData: {}, alerts: null, health: null,
            sev: "all", wiTimer: null, chatInit: false,
            ovStation: null, ovStView: "cards", ovTab: "network", ovAlertsOpen: false, ec: {} };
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
function plot(id, data, lay = {}) {
  const el = document.getElementById(id);
  if (!el) return;
  const L = layout(lay);
  if (lay.xaxis) L.xaxis = { ...layout().xaxis, ...lay.xaxis };
  if (lay.yaxis) L.yaxis = { ...layout().yaxis, ...lay.yaxis };
  Plotly.react(el, data, L, { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"] });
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
    if (caret) caret.textContent = active ? "Hide ▴" : "Inspect ▾";
  });
  if (!stationId) { drawer.hidden = true; return; }

  const s = d.stations.find(x => x.station === stationId);
  if (!s) { drawer.hidden = true; return; }

  const c = C();
  const dem = HOURS.map(h => s.forecast.reduce((a, f) => a + f[h], 0));
  const drawn = HOURS.map(h => s.drawn.reduce((a, f) => a + f[h], 0));
  const pk = dem.indexOf(Math.max(...dem));
  const off = s.plan.flat().reduce((a, b) => a + b, 0);
  const state = s.overload_hours.length ? "overload" : s.short_hours ? "short" : "ok";
  const badgeWord = { overload: "Breaker risk", short: "Covered by plan", ok: "Healthy supply" }[state];
  const badgeCls = { overload: "fail", short: "warn", ok: "pass" }[state];

  $("#ov-st-name").textContent = `${s.station} — Station Snapshot`;
  const badge = $("#ov-st-badge");
  badge.textContent = badgeWord;
  badge.className = `tag ${badgeCls}`;
  $("#ov-st-peak-note").textContent = `Peak demand at ${String(pk).padStart(2, "0")}:00`;

  $("#ov-st-metrics").innerHTML = [
    { label: "Peak demand", val: `${fmt(dem[pk])} MW`, cls: "" },
    { label: "Hours short", val: `${s.short_hours} h`, cls: s.short_hours ? "warn" : "good" },
    { label: "Feeder-h switched off", val: `${off}`, cls: "" },
    { label: "Tightest headroom", val: `${fmt(s.headroom_min)} MW`, cls: s.headroom_min < 0 ? "bad" : s.headroom_min < 1 ? "warn" : "good" },
  ].map(m => `<div class="st-metric ${m.cls}"><span>${m.label}</span><strong>${m.val}</strong></div>`).join("");

  const thr = S.status?.threshold ?? 0.5;
  const feederRows = s.feeders.map((f, i) => ({
    id: f, crit: s.critical[i], offH: s.plan[i].reduce((a, b) => a + b, 0), maxTrip: Math.max(...s.trip[i])
  })).filter(f => f.offH > 0 || f.maxTrip >= thr)
    .sort((a, b) => (b.offH - a.offH) || (b.maxTrip - a.maxTrip));

  $("#ov-st-feeders").innerHTML = feederRows.length
    ? feederRows.map(f => `<div class="feeder-chip">
        <span><b>${esc(f.id)}</b>${f.crit ? " ★" : ""}</span>
        <span class="fc-meta">
          ${f.offH ? `<span class="tag info">${f.offH}h off</span>` : ""}
          ${f.maxTrip >= thr ? `<span class="tag warning">${Math.round(f.maxTrip * 100)}% risk</span>` : ""}
        </span></div>`).join("")
    : `<div class="muted">No feeders switched off or above trip-risk threshold at this station.</div>`;

  $("#ov-st-open").onclick = () => { S.station = s.station; location.hash = "stations"; };
  $("#ov-st-close").onclick = () => renderOvStationDrawer(d, null);

  drawer.hidden = false;
  ecMount("st-detail", $("#ec-st-detail"), {
    animationDuration: 300,
    tooltip: { trigger: "axis", backgroundColor: c.panel, borderColor: c.line, textStyle: { color: c.ink, fontSize: 12 } },
    legend: { top: 0, left: 0, textStyle: { color: c.muted, fontSize: 11 } },
    grid: { left: 42, right: 14, top: 34, bottom: 26 },
    xAxis: { type: "category", data: HOURS.map(h => `${String(h).padStart(2, "0")}:00`), axisLine: { lineStyle: { color: c.line } }, axisLabel: { color: c.muted, fontSize: 10, interval: 2 } },
    yAxis: { type: "value", splitLine: { lineStyle: { color: c.line, type: "dashed" } }, axisLabel: { color: c.muted, fontSize: 10 } },
    series: [
      { name: "Load after plan", type: "line", step: "end", showSymbol: false, data: drawn.map(v => +v.toFixed(2)),
        lineStyle: { color: c.blue, width: 2 }, areaStyle: { color: c.blueSoft, opacity: 0.85 }, itemStyle: { color: c.blue } },
      { name: "Forecast demand", type: "line", step: "end", showSymbol: false, data: dem.map(v => +v.toFixed(2)),
        lineStyle: { color: c.ink, width: 1.8, type: "dashed" }, itemStyle: { color: c.ink } },
      { name: "Available supply", type: "line", step: "end", showSymbol: false, data: s.supply.map(v => +v.toFixed(2)),
        lineStyle: { color: c.red, width: 2.5 }, itemStyle: { color: c.red } },
    ],
  });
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
    animationDuration: 320,
    tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, backgroundColor: c.panel, borderColor: c.line, textStyle: { color: c.ink, fontSize: 12 } },
    legend: { top: 0, left: 0, textStyle: { color: c.muted, fontSize: 12 } },
    grid: { left: 48, right: 16, top: 40, bottom: 32 },
    xAxis: { type: "category", data: names, axisLine: { lineStyle: { color: c.line } }, axisLabel: { color: c.ink, fontWeight: 600, fontSize: 13 } },
    yAxis: { type: "value", name: "MW", nameTextStyle: { color: c.muted }, splitLine: { lineStyle: { color: c.line, type: "dashed" } }, axisLabel: { color: c.muted } },
    series: [
      { name: "Forecast peak demand", type: "bar", barMaxWidth: 26, data: peakDem, itemStyle: { color: c.line, borderRadius: [4, 4, 0, 0] } },
      { name: "Planned load at peak", type: "bar", barMaxWidth: 26, data: peakOn, itemStyle: { color: c.blue, borderRadius: [4, 4, 0, 0] } },
      { name: "Available supply at peak", type: "bar", barMaxWidth: 26, data: peakSup, itemStyle: { color: c.red, borderRadius: [4, 4, 0, 0] } },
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
  const short = d.stations.filter(s => s.short_hours).length;

  $("#ov-title").textContent = `Plan for ${dayLabel()}`;
  const pill = $("#ov-pill");
  if (k.overload_hours) {
    pill.textContent = `${k.overload_hours} overload-h risk`;
    pill.className = "status-pill bad";
  } else if (short) {
    pill.textContent = `Plan covers all 5 stations`;
    pill.className = "status-pill warn";
  } else {
    pill.textContent = `All stations healthy`;
    pill.className = "status-pill";
  }
  $("#ov-lede").textContent = `${short} of 5 stations face supply shortfalls; switching off ${k.shed_hours} feeder-hours keeps all breakers closed. Click any card or station to inspect details.`;

  // 4 clean, interactive KPI cards
  const saving = k.cost_nothing ? Math.round((1 - k.plan_cost / k.cost_nothing) * 100) : 0;
  const kpiEl = $("#kpis");
  kpiEl.innerHTML = [
    { id: "peak", label: "Peak network demand", val: fmt(k.peak_demand), unit: "MW", sub: `${fmt(k.energy_mwh, 0)} MWh daily energy`, hint: "View curve →", cls: "" },
    { id: "shed", label: "Feeder-hours switched off", val: k.shed_hours, unit: "", sub: `${k.short_hours} station-h short of supply`, hint: "Schedule →", cls: k.short_hours ? "warn" : "good" },
    { id: "cost", label: "Cost saved by plan", val: `${saving}%`, unit: "", sub: `${fmt(k.plan_cost, 0)} vs ${fmt(k.cost_nothing, 0)}`, hint: "Breakdown →", cls: "good" },
    { id: "alerts", label: "Critical alerts & risk", val: critAlerts.length, unit: `critical`, sub: `${k.high_risk_feeders} high trip-risk feeders`, hint: S.ovAlertsOpen ? "Hide ▴" : "Inspect ▾",
      cls: critAlerts.length ? "bad" : k.high_risk_feeders ? "warn" : "good", expanded: S.ovAlertsOpen },
  ].map(item => `<button type="button" class="ov-kpi ${item.cls}" data-kpi="${item.id}"${item.expanded !== undefined ? ` aria-expanded="${item.expanded}"` : ""}>
    <span class="ov-kpi-label">${item.label}</span>
    <span class="ov-kpi-val">${item.val}${item.unit ? `<small>${item.unit}</small>` : ""}</span>
    <span class="ov-kpi-sub"><span>${item.sub}</span><span class="ov-kpi-hint">${item.hint}</span></span>
  </button>`).join("");

  const renderAlertsDrawer = () => {
    const dr = $("#ov-alerts-drawer");
    dr.hidden = !S.ovAlertsOpen;
    const btn = kpiEl.querySelector('[data-kpi="alerts"]');
    if (btn) {
      btn.setAttribute("aria-expanded", String(S.ovAlertsOpen));
      btn.querySelector(".ov-kpi-hint").textContent = S.ovAlertsOpen ? "Hide ▴" : "Inspect ▾";
    }
    if (!S.ovAlertsOpen) return;
    $("#ov-alerts-sub").textContent = `${critAlerts.length} critical and ${dayAlerts.length - critAlerts.length} other open alerts for ${dayLabel()}.`;
    const top = [...critAlerts, ...dayAlerts.filter(a => a.severity !== "critical")].slice(0, 6);
    $("#ov-alerts-body").innerHTML = top.length
      ? top.map(a => `<div class="ov-alert-mini" data-sev="${a.severity}"><strong>${esc(a.title)}</strong><span>${esc(a.detail)}</span></div>`).join("")
      : `<div class="muted">No open alerts for this day.</div>`;
  };
  renderAlertsDrawer();
  $("#ov-alerts-close").onclick = () => { S.ovAlertsOpen = false; renderAlertsDrawer(); };

  $$(".ov-kpi", kpiEl).forEach(btn => btn.onclick = () => {
    const id = btn.dataset.kpi;
    if (id === "alerts") { S.ovAlertsOpen = !S.ovAlertsOpen; renderAlertsDrawer(); return; }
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
    return `<button type="button" class="st-card" data-st="${s.station}" aria-expanded="${active}" aria-label="${s.station}: ${badgeWord}. Inspect details">
      <div class="st-card-top"><h3>${s.station}</h3><span class="tag ${badgeCls}">${badgeWord}</span></div>
      <div class="st-gauge" id="ec-g-${s.station}"></div>
      <div class="st-card-foot"><span><b>${fmt(after)}</b> / ${fmt(sup)} MW</span><span class="st-caret">${active ? "Hide ▴" : "Inspect ▾"}</span></div>
    </button>`;
  }).join("");

  d.stations.forEach(s => {
    const dem = HOURS.map(h => s.forecast.reduce((a, f) => a + f[h], 0));
    const pk = dem.indexOf(Math.max(...dem));
    const sup = s.supply[pk] || 1;
    const after = s.drawn.reduce((a, f) => a + f[pk], 0);
    const pct = Math.min(120, Math.round((after / sup) * 100));
    const state = s.overload_hours.length ? "overload" : s.short_hours ? "short" : "ok";
    const gaugeColor = state === "overload" ? c.red : state === "short" ? c.amber : c.green;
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
          fontFamily: "Bahnschrift, 'Segoe UI', sans-serif", color: c.ink, formatter: "{value}%" },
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
async function renderStation() {
  const d = await getDay(); const c = C();
  const tabs = $("#st-tabs");
  tabs.innerHTML = d.stations.map(s => `<button role="tab" aria-selected="${s.station === S.station}" data-st="${s.station}">${s.station}</button>`).join("");
  $$("button", tabs).forEach(b => b.onclick = () => { S.station = b.dataset.st; renderStation(); });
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
  const pal = ["#2457A6", "#4F7CC4", "#7FA5DB", "#C98A00", "#E0B44C", "#2E7D4F", "#5DA77D", "#7A5BB5", "#A08AD0", "#C0392B"];
  plot("ch-st-load", [
    ...s.drawn.map((row, i) => ({ type: "bar", name: labels[i], x: HOURS, y: row, marker: { color: pal[i % pal.length] }, hovertemplate: `${labels[i]} %{y:.2f} MW<extra></extra>` })),
    { x: HOURS, y: HOURS.map(h => s.forecast.reduce((a, f) => a + f[h], 0)), name: "Forecast demand", line: { color: c.ink, dash: "dot", width: 2, shape: "hv" } },
    { x: HOURS, y: s.supply, name: "Available supply", line: { color: c.red, width: 3, shape: "hv" } },
  ], { barmode: "stack", xaxis: { dtick: 1, title: { text: "Hour" } }, yaxis: { title: { text: "MW" } } });
  plot("ch-st-plan", [{ type: "heatmap", z: s.plan, x: HOURS, y: labels, colorscale: [[0, c.panel2], [1, c.ink]], showscale: false, xgap: 2, ygap: 2,
    hovertemplate: "%{y} %{x}:00 %{z}<extra>1 = switched off</extra>" }],
    { hovermode: "closest", margin: { l: 64, r: 8, t: 4, b: 30 }, xaxis: { dtick: 1 }, yaxis: { autorange: "reversed" }, height: undefined });
  const head = HOURS.map(h => s.supply[h] - s.drawn.reduce((a, f) => a + f[h], 0));
  plot("ch-st-head", [{ type: "bar", x: HOURS, y: head, marker: { color: head.map(v => v < 0 ? c.red : v < 1 ? c.amber : c.green) },
    hovertemplate: "%{x}:00 %{y:.2f} MW spare<extra></extra>" }], { hovermode: "closest", xaxis: { dtick: 2 }, yaxis: { title: { text: "MW" } } });
  const thr = S.status.threshold;
  plot("ch-st-trip", [{ type: "heatmap", z: s.trip, x: BLOCKS, y: labels, colorscale: heatScale(), zmin: 0, zmax: Math.max(0.5, ...s.trip.flat()),
    text: s.trip.map(r => r.map(v => `${Math.round(v * 100)}%${v >= thr ? " ⚑" : ""}`)), texttemplate: "%{text}", textfont: { size: 11 },
    colorbar: { thickness: 10, tickformat: ".0%" }, xgap: 2, ygap: 2, hovertemplate: "%{y} %{x}: %{z:.1%}<extra></extra>" }],
    { hovermode: "closest", margin: { l: 64, r: 8, t: 4, b: 30 }, yaxis: { autorange: "reversed" } });
  const runs = row => { const out = []; let h = 0; while (h < 24) { if (row[h]) { const a = h; while (h < 24 && row[h]) h++; out.push(`${String(a).padStart(2, "0")}:00–${String(h).padStart(2, "0")}:00`); } else h++; } return out.join(", ") || "—"; };
  $("#st-table").innerHTML = `<thead><tr><th>Feeder</th><th>Type</th><th class="num">Priority</th><th>Switch off</th><th class="num">Hours</th><th class="num">Peak MW</th><th class="num">Max trip risk</th></tr></thead><tbody>`
    + s.feeders.map((f, i) => `<tr><td>${labels[i]}</td><td>${s.category[i]}</td><td class="num">${s.priority[i]}</td><td>${runs(s.plan[i])}</td>
      <td class="num">${s.plan[i].reduce((a, b) => a + b, 0)}</td><td class="num">${fmt(Math.max(...s.forecast[i]), 2)}</td>
      <td class="num">${Math.round(Math.max(...s.trip[i]) * 100)}%</td></tr>`).join("") + "</tbody>";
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
    $$("button", sev).forEach(b => b.onclick = () => { S.sev = b.dataset.s; $$("button", sev).forEach(x => x.setAttribute("aria-pressed", x === b)); drawList(); });
    catSel.onchange = drawList; $("#al-status").onchange = drawList; $("#al-day").onchange = drawList;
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
  const day = S.status.days.find(d => d.window === S.day)?.date;
  const st = $("#al-status").value, cat = $("#al-cat").value, only = $("#al-day").checked;
  const rows = S.alerts.filter(a => (S.sev === "all" || a.severity === S.sev) && (cat === "all" || a.category === cat)
    && (st === "all" || a.status === st) && (!only || !a.date || a.date === day));
  const list = $("#alert-list");
  if (!rows.length) { list.innerHTML = `<li class="empty">No alerts match these filters. Change the filters or pick another day.</li>`; return; }
  list.innerHTML = rows.slice(0, 200).map(a => `<li class="alert" data-sev="${a.severity}" data-status="${a.status}">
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
  showSliders(); runWI();
}
function fillFailed(sel) {
  const d = S.dayData[S.day]; const s = d.stations.find(x => x.station === $("#wi-station").value);
  $("#wi-failed").innerHTML = `<option value="">None</option>` + s.feeders.map((f, i) => `<option value="${f}">${f}${s.critical[i] ? " (critical)" : ""}</option>`).join("");
  if (sel) $("#wi-failed").value = sel;
}
function showSliders() {
  const v = x => (x > 0 ? "+" : "") + x + "%";
  $("#wi-supply-v").textContent = v(+$("#wi-supply").value); $("#wi-demand-v").textContent = v(+$("#wi-demand").value);
}
function scheduleWI() { clearTimeout(S.wiTimer); S.wiTimer = setTimeout(runWI, 350); }
async function runWI() {
  const st = $("#wi-station").value; S.station = st;
  const r = await post("/api/whatif", { window: S.day, station: st, supply_pct: +$("#wi-supply").value, demand_pct: +$("#wi-demand").value, failed: $("#wi-failed").value || null });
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
  const z = b.plan.map((row, i) => row.map((v, h) => v && s.plan[i][h] ? 3 : s.plan[i][h] ? 2 : v ? 1 : 0));
  const word = ["on", "no longer needed", "newly switched off", "off in both"];
  plot("ch-wi-plan", [{ type: "heatmap", z, x: HOURS, y: r.feeders.map(f => f === r.failed ? `${f} (failed)` : f), zmin: 0, zmax: 3, showscale: false, xgap: 2, ygap: 2,
    colorscale: [[0, c.panel2], [0.33, c.panel2], [0.34, c.line], [0.66, c.line], [0.67, c.amber], [0.99, c.amber], [1, c.blue]],
    customdata: z.map(r => r.map(v => word[v])), hovertemplate: "%{y} %{x}:00 %{customdata}<extra></extra>" }],
    { hovermode: "closest", margin: { l: 90, r: 8, t: 4, b: 30 }, xaxis: { dtick: 1 }, yaxis: { autorange: "reversed" } });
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
async function ask(q) {
  addMsg("user", esc(q));
  try {
    const r = await post("/api/ask", { question: q, window: S.day });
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
    addMsg("bot", h);
    $$("#chat-log button[data-q]").forEach(b => b.onclick = () => ask(b.dataset.q));
    $$("#chat-log a[data-st]").forEach(a => a.onclick = () => { if (a.dataset.st) S.station = a.dataset.st; });
  } catch (e) { addMsg("bot", `<p>That did not work: ${esc(e.message)}</p>`); }
}

/* ------------------------------------------------------------------ reports */
async function renderReports() {
  $("#dl-pdf").href = `/api/report/day/${S.day}.pdf`;
  $("#dl-pdf-day").textContent = dayLabel();
  const frame = $("#pdf-frame");
  if (window.matchMedia("(min-width: 901px)").matches && frame.dataset.day != S.day) { frame.src = `/api/report/day/${S.day}.pdf`; frame.dataset.day = S.day; }
  const reps = await api("/api/reports");
  $("#rep-table").innerHTML = `<thead><tr><th>File</th><th>Type</th><th class="num">Size</th><th>Created</th></tr></thead><tbody>`
    + (reps.length ? reps.map(r => `<tr><td><a href="/reports/${encodeURIComponent(r.name)}">${esc(r.name)}</a></td><td>${r.kind.toUpperCase()}</td><td class="num">${r.size_kb} KB</td><td>${r.created}</td></tr>`).join("")
       : `<tr><td colspan="4">Reports appear here after the first automatic run.</td></tr>`) + "</tbody>";
}

/* ------------------------------------------------------------------ health */
async function renderHealth() {
  if (!S.health) S.health = await api("/api/health");
  const h = S.health; const c = C(); const m = h.metrics;
  const word = { healthy: "All checks pass.", attention: "Some checks need attention.", failing: "Some checks are failing." }[h.overall];
  $("#hl-lede").textContent = `${word} Last checked ${h.checked}. Problems are also raised as alerts.`;
  const areaText = { Model: "Accuracy against baselines and unseen months", Data: "Completeness and meter faults in the inputs",
    Drift: "Inputs and outputs compared with training", Predictions: "Every row valid and within physical limits", Pipeline: "Automatic run finished on time" };
  $("#hl-areas").innerHTML = Object.entries(h.areas).map(([a, s]) => `<div class="area" data-s="${s}"><h3>${a} <span class="tag ${s}">${{ pass: "OK", warn: "Check", fail: "Failing" }[s]}</span></h3><p>${areaText[a] || ""}</p></div>`).join("");
  const f = m.fit || {};
  plot("ch-hl-acc", [
    { type: "bar", name: "Training fit", x: ["Demand RMSE (MW)", "Trip AUC"], y: [f.b_train_rmse, f.a_train_auc], marker: { color: c.muted } },
    { type: "bar", name: "Cross-validation", x: ["Demand RMSE (MW)", "Trip AUC"], y: [f.b_cv_rmse ?? m.b_cv?.rmse, f.a_cv_auc ?? m.a_cv?.auc], marker: { color: c.blue } },
    { type: "bar", name: "Unseen months", x: ["Demand RMSE (MW)", "Trip AUC"], y: [f.b_forward_rmse, f.a_forward_auc], marker: { color: c.green } },
    { type: "bar", name: "Baseline", x: ["Demand RMSE (MW)", "Trip AUC"], y: [f.b_forward_baseline_rmse ?? m.baseline, m.a_cv?.auc_feeder_block_rate_baseline], marker: { color: c.amber } },
  ], { barmode: "group", hovermode: "closest", yaxis: { rangemode: "tozero" } });
  const dk = Object.keys(h.drift), dv = Object.values(h.drift);
  plot("ch-hl-drift", [{ type: "bar", orientation: "h", y: dk, x: dv, marker: { color: dv.map(v => v == null ? c.line : v >= 0.25 ? c.red : v >= 0.1 ? c.amber : c.green) },
    hovertemplate: "%{y}: %{x:.3f}<extra></extra>" }],
    { hovermode: "closest", margin: { l: 150, r: 12, t: 4, b: 30 }, yaxis: { autorange: "reversed" },
      xaxis: { range: [0, Math.max(0.3, ...dv.filter(v => v != null)) * 1.1] },
      shapes: [0.1, 0.25].map((x, i) => ({ type: "line", x0: x, x1: x, yref: "paper", y0: 0, y1: 1, line: { color: i ? c.red : c.amber, dash: "dot", width: 1.5 } })) });
  const dq = h.data_quality; const lab = dq.map(r => h.dates[r.window_id] ?? r.window_id);
  plot("ch-hl-dq", [["frozen", "Frozen meter readings", c.blue], ["missing", "Missing hours", c.muted], ["kw", "Readings in kW", c.amber], ["spike", "Impossible spikes", c.red], ["duplicates", "Duplicate rows", c.green]]
    .map(([k, n, col]) => ({ type: "bar", name: n, x: lab, y: dq.map(r => r[k]), marker: { color: col } })), { barmode: "stack" });
  const runs = h.runs;
  plot("ch-hl-runs", [
    { x: runs.map(r => r.ts.slice(5, 16)), y: runs.map(r => r.runtime), name: "Run time (s)", type: "bar", marker: { color: runs.map(r => r.ok ? c.blue : c.red) } },
    { x: runs.map(r => r.ts.slice(5, 16)), y: runs.map(r => r.open_alerts), name: "Open alerts", yaxis: "y2", line: { color: c.amber, width: 2 }, mode: "lines+markers" },
  ], { yaxis: { title: { text: "Seconds" } }, yaxis2: { overlaying: "y", side: "right", showgrid: false, tickfont: { color: c.muted }, title: { text: "Alerts", font: { color: c.muted } } }, xaxis: { type: "category" } });
  $("#hl-table").innerHTML = `<thead><tr><th>Area</th><th>Check</th><th>Status</th><th>Detail</th></tr></thead><tbody>`
    + h.checks.map(x => `<tr><td>${x.area}</td><td>${esc(x.name)}</td><td><span class="tag ${x.status}">${x.status}</span></td><td>${esc(x.detail)}</td></tr>`).join("") + "</tbody>";
}

poll();
