let BOOT = {};
let LAST_RESULT = null;
let CURRENT_USER = null;

function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.style.display = "block";
  setTimeout(() => { el.style.display = "none"; }, 3600);
}

// Navigation
document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
    btn.classList.add("active");
    const target = btn.dataset.view;
    document.getElementById(`view-${target}`).classList.add("active");
    if (target === "cases") loadCases();
    if (target === "messages") loadMessages();
  });
});

async function initApp() {
  const res = await fetch("/api/bootstrap");
  BOOT = await res.json();

  const meta = BOOT.meta || {};
  const stats = BOOT.stats || {};

  document.getElementById("app-title").textContent = meta.project_name || "Technoverse 5.0 MVP";
  document.getElementById("hero-title").textContent = meta.project_name || "End-to-End ML Command Center";
  document.getElementById("hero-summary").textContent = meta.problem_summary || "Production ML inference, SHAP explainability, case workflow, alerts & PDF reports.";

  // KPI Strip
  if (BOOT.tabular_ready) {
    document.getElementById("model-status-pill").textContent = "LIVE";
    document.getElementById("sidebar-model-info").innerHTML = `
      <div><strong>${meta.best_model_name}</strong></div>
      <div>Size: ${meta.model_size_mb} MB | ${meta.inference_ms_per_sample} ms</div>
      <div>OOF Thr: ${meta.oof_threshold ?? 0.5}</div>
    `;
    document.getElementById("kpi-cv").textContent = Number(meta.cv_val_mean).toFixed(4);
    document.getElementById("kpi-metric").textContent = `${String(meta.primary_metric || "").toUpperCase()} (${meta.n_splits}-fold CV)`;
    document.getElementById("kpi-gen").textContent = meta.generalization_status || "HEALTHY";
    document.getElementById("kpi-gap").textContent = `Gap: ${Number(meta.overfit_gap || 0).toFixed(4)}`;
    document.getElementById("kpi-latency").textContent = `CPU: ${meta.inference_ms_per_sample} ms/row`;
    document.getElementById("task-pill").textContent = `${meta.task_type} (${meta.feature_cols.length} features)`;
    renderDynamicForm(meta);
  } else {
    document.getElementById("model-status-pill").textContent = "NO MODEL";
    document.getElementById("sidebar-model-info").textContent = "Run `python run.py train` then click ↻.";
    document.getElementById("dynamic-fields").innerHTML = `<p style="color:var(--muted)">Train a model first via <code>python run.py train</code>, then reload.</p>`;
  }

  if (BOOT.vision_ready) {
    document.getElementById("vision-box").style.display = "block";
  }

  updateStatsKPI(stats);
  renderAuditView(BOOT.experiments || [], BOOT.report_images || [], meta);
}

function updateStatsKPI(stats) {
  document.getElementById("kpi-total").textContent = stats.total_predictions ?? 0;
  document.getElementById("kpi-high").textContent = `${stats.high_risk ?? 0} High Priority`;
  document.getElementById("kpi-alerts").textContent = stats.alerts_sent ?? 0;
}

function renderDynamicForm(meta) {
  const fieldsDiv = document.getElementById("dynamic-fields");
  const presetRow = document.getElementById("preset-row");
  fieldsDiv.innerHTML = "";
  presetRow.innerHTML = "";

  const presets = meta.sample_presets || [];
  const presetNames = meta.sample_preset_names || [];
  presets.slice(0, 6).forEach((p, idx) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "btn secondary sm";
    b.textContent = `⚡ ${presetNames[idx] || "Load Sample Case #" + (idx + 1)}`;
    b.onclick = () => fillFormValues(p);
    presetRow.appendChild(b);
  });

  const schema = meta.feature_schema || {};
  (meta.feature_cols || []).forEach((col) => {
    const spec = schema[col] || { dtype: "numeric", median: 0 };
    const wrap = document.createElement("div");
    wrap.className = "field";
    const lbl = document.createElement("label");
    lbl.textContent = col;
    wrap.appendChild(lbl);

    let input;
    if (spec.dtype === "categorical") {
      input = document.createElement("select");
      (spec.categories || ["Unknown"]).forEach((cat) => {
        const opt = document.createElement("option");
        opt.value = cat;
        opt.textContent = cat;
        input.appendChild(opt);
      });
    } else if (spec.dtype === "text") {
      input = document.createElement("input");
      input.type = "text";
      input.value = spec.default || "";
    } else {
      input = document.createElement("input");
      input.type = "number";
      input.step = spec.is_int ? "1" : "any";
      input.value = spec.is_int ? Math.round(spec.median || 0) : Number(spec.median || 0).toFixed(3);
    }
    input.name = col;
    input.dataset.dtype = spec.dtype;
    wrap.appendChild(input);
    fieldsDiv.appendChild(wrap);
  });
}

function fillFormValues(preset) {
  Object.entries(preset).forEach(([k, v]) => {
    const el = document.querySelector(`#predict-form [name="${CSS.escape(k)}"]`);
    if (el && v !== null && v !== undefined && v !== "") el.value = v;
  });
  showToast("Loaded sample preset values!");
}

// Live Single Prediction Submit
document.getElementById("predict-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const features = {};
  document.querySelectorAll("#predict-form [name]").forEach((el) => {
    features[el.name] = el.dataset.dtype === "numeric" ? Number(el.value) : el.value;
  });
  const autoAlert = document.getElementById("auto-alert-chk").checked;

  const resp = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ features, auto_alert: autoAlert, alert_channels: ["in_app"] }),
  });
  if (!resp.ok) {
    const err = await resp.json();
    showToast(`Error: ${err.detail}`);
    return;
  }
  const data = await resp.json();
  LAST_RESULT = data;
  renderPredictionResult(data);
  if (data.alerts_fired && data.alerts_fired.length) {
    showToast(`🚨 High-Priority Alert auto-dispatched for Case #${data.id}!`);
  }
  const b = await (await fetch("/api/cases?limit=1")).json();
  updateStatsKPI(b.stats);
});

function renderPredictionResult(data) {
  const tier = String(data.risk_tier || "LOW").toLowerCase();
  const pill = document.getElementById("result-tier-pill");
  pill.className = `pill ${tier}`;
  pill.textContent = `${data.risk_tier} PRIORITY`;

  const maxAbs = Math.max(0.0001, ...(data.top_drivers || []).map((d) => Math.abs(d.impact)));
  const shapHtml = (data.top_drivers || []).map((d) => {
    const pct = Math.min(100, (Math.abs(d.impact) / maxAbs) * 100);
    const cls = d.impact >= 0 ? "pos" : "neg";
    return `
      <div class="shap-row">
        <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${d.feature}">${d.feature}</span>
        <div class="shap-bar-wrap"><div class="shap-bar ${cls}" style="width:${pct}%"></div></div>
        <span style="text-align:right;font-family:monospace;">${d.impact >= 0 ? "+" : ""}${Number(d.impact).toFixed(3)}</span>
      </div>`;
  }).join("");

  const scorePct = data.task_type === "binary" && data.score !== null ? `${(data.score * 100).toFixed(1)}%` : (data.score ?? "—");

  document.getElementById("result-panel").innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
      <div>
        <div style="font-size:12px;color:var(--muted);">Case #${data.id} · ${data.model_name} (${data.latency_ms} ms)</div>
        <div style="font-size:24px;font-weight:800;color:#fff;">${data.prediction_label}</div>
      </div>
      <div style="text-align:right;">
        <div style="font-size:11px;color:var(--muted);">SCORE / CONFIDENCE</div>
        <div style="font-size:24px;font-weight:800;color:var(--primary);">${scorePct}</div>
      </div>
    </div>
    <div style="background:var(--surface-2);border-radius:10px;padding:11px 13px;margin-bottom:14px;font-size:13px;">
      <strong>Recommended Action:</strong> ${data.recommended_action}
    </div>
    <div style="margin-bottom:14px;">
      <div style="font-size:12px;color:var(--muted);margin-bottom:8px;font-weight:600;">LIVE SHAP EXPLAINABILITY (RED = PUSHES UP · BLUE = PUSHES DOWN)</div>
      ${shapHtml || "<small>SHAP unavailable for this estimator.</small>"}
    </div>
    <div class="btn-row" style="margin-bottom:0;">
      <a class="btn sm" style="text-decoration:none;" href="/api/cases/${data.id}/pdf" target="_blank">📄 Download PDF Report</a>
      <button class="btn secondary sm" onclick="prefillAlertFromResult()">🔔 Send Alert</button>
    </div>
  `;
}

function prefillAlertFromResult() {
  if (!LAST_RESULT) return;
  document.getElementById("msg-subject").value = `[${LAST_RESULT.risk_tier}] Case #${LAST_RESULT.id}: ${LAST_RESULT.prediction_label}`;
  document.getElementById("msg-body").value = `Prediction: ${LAST_RESULT.prediction_label} (Score: ${LAST_RESULT.score})\nAction: ${LAST_RESULT.recommended_action}`;
  document.querySelector('[data-view="messages"]').click();
  showToast("Pre-filled alert form from latest case!");
}

// Vision Image Upload
document.getElementById("vision-predict-btn").addEventListener("click", async () => {
  const file = document.getElementById("vision-file").files[0];
  if (!file) return showToast("Select an image first.");
  const fd = new FormData();
  fd.append("file", file);
  const resp = await fetch("/api/predict/image", { method: "POST", body: fd });
  const data = await resp.json();
  if (!resp.ok) return showToast(data.detail || "Vision inference error");
  LAST_RESULT = data;
  renderPredictionResult(data);
});

// Batch CSV Scoring
document.getElementById("batch-file").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  const resp = await fetch("/api/predict/batch-csv", { method: "POST", body: fd });
  const data = await resp.json();
  if (!resp.ok) return showToast(data.detail || "Batch scoring failed");

  document.getElementById("batch-summary").innerHTML = `
    <div class="btn-row">
      <span class="pill ok">Scored ${data.total_rows} rows (${data.filename})</span>
      <span class="pill high">HIGH: ${data.summary.HIGH}</span>
      <span class="pill medium">MEDIUM: ${data.summary.MEDIUM}</span>
      <span class="pill low">LOW: ${data.summary.LOW}</span>
    </div>
  `;
  const rowsHtml = (data.rows || []).slice(0, 100).map((r) => `
    <tr>
      <td>${r.row_index}</td>
      <td><strong>${r.prediction_label}</strong></td>
      <td>${r.score ?? "—"}</td>
      <td><span class="pill ${String(r.risk_tier).toLowerCase()}">${r.risk_tier}</span></td>
      <td>${r.recommended_action}</td>
    </tr>
  `).join("");
  document.getElementById("batch-table").innerHTML = `
    <thead><tr><th>Row</th><th>Prediction</th><th>Score</th><th>Priority</th><th>Recommended Action</th></tr></thead>
    <tbody>${rowsHtml}</tbody>
  `;
  showToast(`Batch scored ${data.total_rows} rows!`);
});

// Case Queue
async function loadCases() {
  const tier = document.getElementById("case-filter").value;
  const data = await (await fetch(`/api/cases?limit=60&risk_tier=${tier}`)).json();
  updateStatsKPI(data.stats);
  const tbody = document.getElementById("cases-tbody");
  tbody.innerHTML = (data.cases || []).map((c) => `
    <tr>
      <td>#${c.id}</td>
      <td>${c.created_at}</td>
      <td><strong>${c.prediction_label}</strong></td>
      <td>${c.score !== null ? Number(c.score).toFixed(4) : "—"}</td>
      <td><span class="pill ${String(c.risk_tier).toLowerCase()}">${c.risk_tier}</span></td>
      <td>${c.workflow_status}</td>
      <td>
        <button class="btn secondary sm" onclick="markCase(${c.id}, 'Action Taken')">✓ Resolve</button>
        <a class="btn secondary sm" style="text-decoration:none;" href="/api/cases/${c.id}/pdf" target="_blank">PDF</a>
      </td>
    </tr>
  `).join("") || `<tr><td colspan="7" style="color:var(--muted)">No predictions logged yet.</td></tr>`;
}

async function markCase(id, status) {
  await fetch(`/api/cases/${id}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ workflow_status: status, operator_note: "Updated via MVP dashboard" }),
  });
  showToast(`Case #${id} marked '${status}'`);
  loadCases();
}
document.getElementById("case-filter").addEventListener("change", loadCases);

// Messaging & Alerts
async function loadMessages() {
  const data = await (await fetch("/api/messages?limit=50")).json();
  const feed = document.getElementById("messages-feed");
  feed.innerHTML = (data.messages || []).map((m) => `
    <div style="background:var(--surface-2);border:1px solid var(--border);border-radius:10px;padding:11px;">
      <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;">
        <strong>[${m.channel}] ${m.subject}</strong>
        <span style="color:var(--muted)">${m.created_at}</span>
      </div>
      <div style="font-size:13px;white-space:pre-wrap;margin-bottom:6px;">${m.message}</div>
      <div style="font-size:11px;color:var(--muted);">To: ${m.recipient} · Status: <strong>${m.delivery_status}</strong></div>
    </div>
  `).join("") || `<p style="color:var(--muted)">No alerts sent yet.</p>`;
}

document.getElementById("msg-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const payload = {
    channel: document.getElementById("msg-channel").value,
    recipient: document.getElementById("msg-recipient").value,
    subject: document.getElementById("msg-subject").value,
    message: document.getElementById("msg-body").value,
    prediction_id: LAST_RESULT ? LAST_RESULT.id : null,
  };
  const resp = await fetch("/api/messages/send", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const res = await resp.json();
  showToast(`Alert [${res.channel}] -> ${res.delivery_status}`);
  loadMessages();
  const b = await (await fetch("/api/cases?limit=1")).json();
  updateStatsKPI(b.stats);
});

// Model Audit View
function renderAuditView(exps, imgs, meta) {
  document.getElementById("audit-justification").textContent = meta.justification_notes || "";
  if (exps.length) {
    const cols = ["stage", "model_name", "cv_train_mean", "cv_val_mean", "overfit_gap", "generalization_status", "model_size_mb", "inference_ms_per_sample"]
      .filter((c) => c in exps[0]);
    const head = `<thead><tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead>`;
    const body = `<tbody>${exps.map((r) => `<tr>${cols.map((c) => `<td>${typeof r[c] === "number" ? r[c].toFixed(4) : r[c]}</td>`).join("")}</tr>`).join("")}</tbody>`;
    document.getElementById("exp-table").innerHTML = head + body;
  }
  document.getElementById("report-gallery").innerHTML = imgs.map((src) => `<img src="${src}" alt="Diagnostic Plot" />`).join("") || `<p style="color:var(--muted)">Diagnostic plots appear here after training.</p>`;
}

// Copilot Chat
function toggleCopilot() {
  document.getElementById("copilot-drawer").classList.toggle("open");
}
document.getElementById("copilot-fab").addEventListener("click", toggleCopilot);

async function quickAsk(q) {
  document.getElementById("copilot-q").value = q;
  await sendCopilot(q);
}

async function sendCopilot(q) {
  const body = document.getElementById("copilot-body");
  body.innerHTML += `<div class="chat-msg user">${q}</div>`;
  const resp = await fetch("/api/copilot", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question: q }),
  });
  const data = await resp.json();
  body.innerHTML += `<div class="chat-msg bot">${data.reply}</div>`;
  body.scrollTop = body.scrollHeight;
}

document.getElementById("copilot-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const inp = document.getElementById("copilot-q");
  const q = inp.value.trim();
  if (!q) return;
  inp.value = "";
  await sendCopilot(q);
});

// Quick Demo Role Switcher
document.getElementById("demo-login-btn").addEventListener("click", async () => {
  const nextUser = CURRENT_USER?.username === "admin" ? ["analyst", "analyst123"] : ["admin", "admin123"];
  const resp = await fetch("/api/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username: nextUser[0], password: nextUser[1] }),
  });
  if (resp.ok) {
    CURRENT_USER = await resp.json();
    document.getElementById("user-badge").textContent = `${CURRENT_USER.display_name} (${CURRENT_USER.role})`;
    showToast(`Signed in as ${CURRENT_USER.display_name}`);
  }
});

document.getElementById("reload-btn").addEventListener("click", async () => {
  await fetch("/api/reload-models", { method: "POST" });
  await initApp();
  showToast("Reloaded model artifacts!");
});

initApp();
