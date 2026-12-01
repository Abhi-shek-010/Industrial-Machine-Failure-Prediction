/* AI4I 2020 Serverless Predictive Maintenance App */

const HISTORY_KEY = "ai4i_test_history_v1";
const OVERSTRAIN_LIMITS = { L: 11000.0, M: 12000.0, H: 13000.0 };
const TYPE_MAP = { L: 0, M: 1, H: 2 };
const WINDOW_IDS = [
  "#win-live",
  "#win-batch",
  "#win-history",
  "#win-performance",
  "#win-physics",
];

let MODEL = null;
let BATCH_RESULTS = [];
const CHARTS = {};

function sigmoid(z) {
  const clipped = Math.max(-50, Math.min(50, z));
  return 1.0 / (1.0 + Math.exp(-clipped));
}

function traverseTree(tree, x) {
  let idx = 0;
  while (true) {
    const node = tree[idx];
    if (Object.prototype.hasOwnProperty.call(node, "v")) {
      return node.v;
    }
    idx = x[node.f] < node.t ? node.y : node.n;
  }
}

function computePhysicsFeatures(raw) {
  const typeStr = String(raw.Type || "M").trim().toUpperCase();
  const typeEnc = TYPE_MAP[typeStr] ?? 1;
  const air = Number(raw["Air temperature [K]"]);
  const proc = Number(raw["Process temperature [K]"]);
  const speed = Number(raw["Rotational speed [rpm]"]);
  const torque = Number(raw["Torque [Nm]"]);
  const wear = Number(raw["Tool wear [min]"]);

  const tempDiff = proc - air;
  const powerW = torque * ((speed * 2.0 * Math.PI) / 60.0);
  const overstrain = torque * wear;
  const limit = OVERSTRAIN_LIMITS[typeStr] ?? 12000.0;
  const strainRatio = overstrain / limit;
  const heatSpeedRatio = tempDiff / Math.max(speed, 1);
  const highWear = wear >= 200 ? 1 : 0;

  return {
    vector: [
      typeEnc,
      air,
      proc,
      speed,
      torque,
      wear,
      tempDiff,
      powerW,
      overstrain,
      strainRatio,
      heatSpeedRatio,
      highWear,
    ],
    named: {
      Type_Encoded: typeEnc,
      "Air temperature K": air,
      "Process temperature K": proc,
      "Rotational speed rpm": speed,
      "Torque Nm": torque,
      "Tool wear min": wear,
      Temp_Diff_K: tempDiff,
      Power_W: powerW,
      Overstrain_Index: overstrain,
      Strain_Ratio: strainRatio,
      Heat_Speed_Ratio: heatSpeedRatio,
      High_Wear_Zone: highWear,
    },
  };
}

function getAdvisoryAndStatus(prob, tau, phys) {
  const mlFailure = prob >= tau;
  const wearAdvisory = phys.named["Tool wear min"] >= 200;
  let status = "HEALTHY";
  if (mlFailure) {
    status = "CRITICAL FAILURE";
  } else if (wearAdvisory) {
    status = "WEAR ADVISORY";
  }

  const reasons = [];
  if (phys.named.Temp_Diff_K < 8.6 && phys.named["Rotational speed rpm"] < 1380) {
    reasons.push("Heat Dissipation Risk (Temp_Diff_K < 8.6 K & Speed < 1380 rpm): inspect cooling airflow.");
  } else if (phys.named.Temp_Diff_K < 8.6) {
    reasons.push("Low thermal gradient (Temp_Diff_K < 8.6 K): monitor process cooling.");
  }
  if (phys.named.Power_W < 3500 || phys.named.Power_W > 9000) {
    reasons.push(`Power Out-of-Bounds (${phys.named.Power_W.toFixed(0)} W outside 3500–9000 W): inspect drive motor & load.`);
  }
  if (phys.named.Strain_Ratio > 1.0) {
    reasons.push(`Overstrain Exceeded (Strain_Ratio = ${phys.named.Strain_Ratio.toFixed(2)} > 1.0): reduce torque or replace tool.`);
  }
  if (wearAdvisory) {
    reasons.push(`High Tool Wear (${phys.named["Tool wear min"].toFixed(0)} min >= 200 min): schedule preventive tool replacement.`);
  }
  if (reasons.length === 0) {
    reasons.push("Operating within nominal thermal, mechanical power, and overstrain envelopes.");
  }

  return { status, mlFailure, wearAdvisory, recommendation: reasons.join(" ") };
}

function predictSample(rawInput, threshold = null) {
  if (!MODEL) return null;
  const tau = threshold ?? MODEL.tau_f1;
  const phys = computePhysicsFeatures(rawInput);

  let treeSum = 0;
  for (let i = 0; i < MODEL.trees.length; i++) {
    treeSum += traverseTree(MODEL.trees[i], phys.vector);
  }
  const prob = sigmoid(MODEL.model_info.cal_a * treeSum + MODEL.model_info.cal_b);
  const assessment = getAdvisoryAndStatus(prob, tau, phys);

  const deviations = MODEL.feature_names.map((fname, idx) => {
    const st = MODEL.feature_stats[fname];
    const z = (phys.vector[idx] - st.mean) / (st.std || 1.0);
    return { feature: fname, zScore: z };
  });

  return {
    prob,
    tau,
    pred: assessment.mlFailure ? 1 : 0,
    ...assessment,
    physics: phys.named,
    deviations,
  };
}

function readLiveInputs() {
  return {
    Type: document.getElementById("inp-type").value,
    "Air temperature [K]": parseFloat(document.getElementById("inp-air").value),
    "Process temperature [K]": parseFloat(document.getElementById("inp-proc").value),
    "Rotational speed [rpm]": parseFloat(document.getElementById("inp-speed").value),
    "Torque [Nm]": parseFloat(document.getElementById("inp-torque").value),
    "Tool wear [min]": parseFloat(document.getElementById("inp-wear").value),
  };
}

function setLiveInputs(sample) {
  document.getElementById("inp-type").value = sample.Type;
  document.getElementById("inp-air").value = sample["Air temperature [K]"];
  document.getElementById("inp-proc").value = sample["Process temperature [K]"];
  document.getElementById("inp-speed").value = sample["Rotational speed [rpm]"];
  document.getElementById("inp-torque").value = sample["Torque [Nm]"];
  document.getElementById("inp-wear").value = sample["Tool wear [min]"];
  updateLiveView();
}

function updateLiveView() {
  const raw = readLiveInputs();
  const tau = parseFloat(document.getElementById("inp-tau").value);

  document.getElementById("val-air").textContent = `${raw["Air temperature [K]"].toFixed(1)} K`;
  document.getElementById("val-proc").textContent = `${raw["Process temperature [K]"].toFixed(1)} K`;
  document.getElementById("val-speed").textContent = `${raw["Rotational speed [rpm]"].toFixed(0)} rpm`;
  document.getElementById("val-torque").textContent = `${raw["Torque [Nm]"].toFixed(1)} Nm`;
  document.getElementById("val-wear").textContent = `${raw["Tool wear [min]"].toFixed(0)} min`;
  document.getElementById("val-tau").textContent = tau.toFixed(2);
  document.getElementById("live-threshold-info").textContent = `Threshold: ${tau.toFixed(2)}`;

  const res = predictSample(raw, tau);
  if (!res) return;

  const pct = (res.prob * 100).toFixed(1);
  document.getElementById("live-prob").textContent = `${pct}%`;

  const bar = document.getElementById("live-prob-bar");
  bar.style.width = `${Math.min(100, Math.max(2, res.prob * 100))}%`;

  const badge = document.getElementById("live-badge");
  badge.textContent = res.status;
  badge.className = "badge";
  if (res.status === "CRITICAL FAILURE") {
    badge.classList.add("badge-failure");
    bar.style.backgroundColor = "var(--danger)";
  } else if (res.status === "WEAR ADVISORY") {
    badge.classList.add("badge-advisory");
    bar.style.backgroundColor = "var(--warn)";
  } else {
    badge.classList.add("badge-healthy");
    bar.style.backgroundColor = "var(--ok)";
  }

  document.getElementById("live-recommendation").textContent = res.recommendation;

  const p = res.physics;
  const tiles = [
    { label: "Temp_Diff_K", val: `${p.Temp_Diff_K.toFixed(2)} K`, alert: p.Temp_Diff_K < 8.6 },
    { label: "Power_W", val: `${p.Power_W.toFixed(0)} W`, alert: p.Power_W < 3500 || p.Power_W > 9000 },
    { label: "Overstrain_Index", val: `${p.Overstrain_Index.toFixed(0)}`, alert: false },
    { label: "Strain_Ratio", val: `${p.Strain_Ratio.toFixed(3)}`, alert: p.Strain_Ratio > 1.0 },
    { label: "Heat_Speed_Ratio", val: `${p.Heat_Speed_Ratio.toFixed(5)}`, alert: false },
    { label: "High_Wear_Zone", val: `${p.High_Wear_Zone}`, alert: p.High_Wear_Zone === 1 },
  ];
  document.getElementById("live-physics-grid").innerHTML = tiles
    .map(
      (t) =>
        `<div class="metric-tile ${t.alert ? "alert" : ""}">
          <div class="label">${t.label}</div>
          <div class="num">${t.val}</div>
        </div>`
    )
    .join("");

  renderLocalAttrChart(res.deviations);
  updatePhysicsEnvelopeLivePoint(raw);
}

function renderLocalAttrChart(deviations) {
  const sorted = [...deviations].sort((a, b) => Math.abs(b.zScore) - Math.abs(a.zScore)).slice(0, 8);
  const labels = sorted.map((d) => d.feature);
  const data = sorted.map((d) => Number(d.zScore.toFixed(2)));
  const colors = data.map((v) => (v >= 0 ? "#ef4444" : "#3b82f6"));

  if (CHARTS.localAttr) {
    CHARTS.localAttr.data.labels = labels;
    CHARTS.localAttr.data.datasets[0].data = data;
    CHARTS.localAttr.data.datasets[0].backgroundColor = colors;
    CHARTS.localAttr.update();
    return;
  }

  const ctx = document.getElementById("chart-local-attr").getContext("2d");
  CHARTS.localAttr = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [{ label: "Std Deviations from Training Mean (Z-Score)", data, backgroundColor: colors }],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { title: { display: true, text: "Z-Score" } } },
    },
  });
}

function getHistory() {
  try {
    return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
  } catch {
    return [];
  }
}

function saveHistory(items) {
  localStorage.setItem(HISTORY_KEY, JSON.stringify(items));
}

function renderHistoryTable() {
  const filter = document.getElementById("history-filter").value;
  const rows = getHistory().filter((r) => filter === "ALL" || r.status === filter);
  const tbody = document.querySelector("#history-table tbody");

  if (rows.length === 0) {
    tbody.innerHTML = `<tr><td colspan="9" style="text-align:center;color:var(--text-muted);">No audit records yet. Save a run from Live Analysis.</td></tr>`;
    return;
  }

  tbody.innerHTML = rows
    .map(
      (r) => `<tr>
        <td>${r.timestamp}</td>
        <td>${r.Type}</td>
        <td>${r.speed} / ${r.torque} / ${r.wear}</td>
        <td>${r.powerW.toFixed(0)}</td>
        <td>${r.strainRatio.toFixed(3)}</td>
        <td>${(r.prob * 100).toFixed(1)}%</td>
        <td>${r.tau.toFixed(2)}</td>
        <td><span class="badge ${
          r.status === "CRITICAL FAILURE"
            ? "badge-failure"
            : r.status === "WEAR ADVISORY"
            ? "badge-advisory"
            : "badge-healthy"
        }">${r.status}</span></td>
        <td>${r.note || "-"}</td>
      </tr>`
    )
    .join("");
}

function downloadFile(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

function toCSV(rows) {
  if (!rows.length) return "";
  const headers = Object.keys(rows[0]);
  const lines = [headers.join(",")];
  for (const r of rows) {
    lines.push(headers.map((h) => JSON.stringify(r[h] ?? "")).join(","));
  }
  return lines.join("\n");
}

function runBatch(samples) {
  const tau = parseFloat(document.getElementById("inp-tau").value);
  BATCH_RESULTS = samples.map((s, i) => {
    const res = predictSample(s, tau);
    return {
      id: s.sample_id || `ROW-${i + 1}`,
      Type: s.Type,
      tempDiff: res.physics.Temp_Diff_K,
      powerW: res.physics.Power_W,
      strainRatio: res.physics.Strain_Ratio,
      wear: res.physics["Tool wear min"],
      prob: res.prob,
      status: res.status,
      pred: res.pred,
      trueLabel: s.true_label ?? null,
      trueSubtype: s.true_subtype || "Uploaded",
    };
  });
  renderBatchView();
}

function renderBatchView() {
  const filter = document.getElementById("batch-filter").value;
  const total = BATCH_RESULTS.length;
  const failures = BATCH_RESULTS.filter((r) => r.status === "CRITICAL FAILURE").length;
  const advisories = BATCH_RESULTS.filter((r) => r.status === "WEAR ADVISORY").length;
  const avgProb = total ? (BATCH_RESULTS.reduce((a, b) => a + b.prob, 0) / total) * 100 : 0;

  document.getElementById("batch-kpis").innerHTML = [
    { label: "Total Samples", val: total },
    { label: "Critical Failures", val: failures },
    { label: "Wear Advisories", val: advisories },
    { label: "Mean Failure Prob", val: `${avgProb.toFixed(1)}%` },
  ]
    .map((k) => `<div class="kpi-card"><div class="kpi-label">${k.label}</div><div class="kpi-val">${k.val}</div></div>`)
    .join("");

  const filtered = BATCH_RESULTS.filter((r) => filter === "ALL" || r.status === filter);
  const tbody = document.querySelector("#batch-table tbody");
  tbody.innerHTML = filtered
    .map(
      (r) => `<tr>
        <td>${r.id}</td>
        <td>${r.Type}</td>
        <td>${r.tempDiff.toFixed(2)}</td>
        <td>${r.powerW.toFixed(0)}</td>
        <td>${r.strainRatio.toFixed(3)}</td>
        <td>${r.wear.toFixed(0)}</td>
        <td>${(r.prob * 100).toFixed(1)}%</td>
        <td><span class="badge ${
          r.status === "CRITICAL FAILURE"
            ? "badge-failure"
            : r.status === "WEAR ADVISORY"
            ? "badge-advisory"
            : "badge-healthy"
        }">${r.status}</span></td>
        <td>${r.trueSubtype}</td>
      </tr>`
    )
    .join("");
}

function parseCSVText(text) {
  const lines = text.trim().split(/\r?\n/);
  if (lines.length < 2) return [];
  const headers = lines[0].split(",").map((h) => h.trim().replace(/^"|"$/g, ""));
  return lines.slice(1).map((line) => {
    const vals = line.split(",").map((v) => v.trim().replace(/^"|"$/g, ""));
    const obj = {};
    headers.forEach((h, i) => {
      obj[h] = vals[i];
    });
    return obj;
  });
}

function renderPerformanceTab() {
  const rep = MODEL.final_test_report;
  const rows = rep.holdout_metrics;

  // Model comparison chart
  new Chart(document.getElementById("chart-model-comp").getContext("2d"), {
    type: "bar",
    data: {
      labels: rows.map((r) => r.model),
      datasets: [
        { label: "Precision", data: rows.map((r) => r.precision), backgroundColor: "#4C78A8" },
        { label: "Recall", data: rows.map((r) => r.recall), backgroundColor: "#F58518" },
        { label: "F1", data: rows.map((r) => r.f1), backgroundColor: "#54A24B" },
        { label: "PR-AUC", data: rows.map((r) => r.pr_auc), backgroundColor: "#E45756" },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: { y: { min: 0, max: 1.05 } },
    },
  });

  // Confusion Matrix selector
  const cmSelect = document.getElementById("cm-model-select");
  const cmKeys = Object.keys(rep.confusion_matrices);
  cmSelect.innerHTML = cmKeys.map((k) => `<option value="${k}">${k}</option>`).join("");
  cmSelect.value = "Calibrated_Physics_Ensemble (tau_f1)";
  const updateCM = () => {
    const cm = rep.confusion_matrices[cmSelect.value];
    document.getElementById("cm-display").innerHTML = `
      <div class="cm-cell cm-good"><div class="cm-title">True Negative (TN)</div><div class="cm-num">${cm.tn}</div></div>
      <div class="cm-cell cm-bad"><div class="cm-title">False Positive (FP)</div><div class="cm-num">${cm.fp}</div></div>
      <div class="cm-cell cm-bad"><div class="cm-title">False Negative (FN)</div><div class="cm-num">${cm.fn}</div></div>
      <div class="cm-cell cm-good"><div class="cm-title">True Positive (TP)</div><div class="cm-num">${cm.tp}</div></div>
    `;
  };
  cmSelect.addEventListener("change", updateCM);
  updateCM();

  // PR & ROC Curves
  const curveColors = {
    XGB_Raw: "#4C78A8",
    RF_Physics_Default: "#F58518",
    Calibrated_Physics_Ensemble: "#E45756",
  };
  const curveNames = Object.keys(rep.curves);

  new Chart(document.getElementById("chart-pr-curve").getContext("2d"), {
    type: "line",
    data: {
      datasets: curveNames.map((name) => ({
        label: `${name} (PR-AUC=${rep.curves[name].pr_auc.toFixed(4)})`,
        data: rep.curves[name].pr_curve.x.map((x, i) => ({ x, y: rep.curves[name].pr_curve.y[i] })),
        borderColor: curveColors[name] || "#2563eb",
        fill: false,
        pointRadius: 0,
        borderWidth: 2,
      })),
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { type: "linear", min: 0, max: 1, title: { display: true, text: "Recall" } },
        y: { min: 0, max: 1.02, title: { display: true, text: "Precision" } },
      },
    },
  });

  new Chart(document.getElementById("chart-roc-curve").getContext("2d"), {
    type: "line",
    data: {
      datasets: curveNames.map((name) => ({
        label: `${name} (ROC-AUC=${rep.curves[name].roc_auc.toFixed(4)})`,
        data: rep.curves[name].roc_curve.x.map((x, i) => ({ x, y: rep.curves[name].roc_curve.y[i] })),
        borderColor: curveColors[name] || "#2563eb",
        fill: false,
        pointRadius: 0,
        borderWidth: 2,
      })),
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { type: "linear", min: 0, max: 1, title: { display: true, text: "False Positive Rate" } },
        y: { min: 0, max: 1.02, title: { display: true, text: "True Positive Rate" } },
      },
    },
  });

  // Table
  document.querySelector("#perf-table tbody").innerHTML = rows
    .map(
      (r) => `<tr>
        <td><strong>${r.model}</strong></td>
        <td>${r.threshold.toFixed(2)}</td>
        <td>${r.accuracy.toFixed(4)}</td>
        <td>${r.precision.toFixed(4)}</td>
        <td>${r.recall.toFixed(4)}</td>
        <td>${r.f1.toFixed(4)}</td>
        <td>${r.f2.toFixed(4)}</td>
        <td>${r.pr_auc.toFixed(4)}</td>
        <td>${r.roc_auc.toFixed(4)}</td>
        <td>${r.mcc.toFixed(4)}</td>
      </tr>`
    )
    .join("");
}

function renderPhysicsTab() {
  const shapItems = MODEL.final_test_report.shap_feature_importance;
  new Chart(document.getElementById("chart-shap-global").getContext("2d"), {
    type: "bar",
    data: {
      labels: shapItems.map((s) => s.feature),
      datasets: [
        {
          label: "Global SHAP Attribution (%)",
          data: shapItems.map((s) => Number(s.importance_pct.toFixed(2))),
          backgroundColor: "#3b82f6",
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { title: { display: true, text: "Normalized Mean |SHAP| (%)" } } },
    },
  });

  // PWF Envelope: Torque vs Speed
  const speeds = [];
  for (let s = 1150; s <= 2900; s += 50) speeds.push(s);
  const p3500 = speeds.map((s) => ({ x: s, y: 3500 / ((s * 2 * Math.PI) / 60) }));
  const p9000 = speeds.map((s) => ({ x: s, y: 9000 / ((s * 2 * Math.PI) / 60) }));

  CHARTS.pwfEnv = new Chart(document.getElementById("chart-pwf-env").getContext("2d"), {
    type: "scatter",
    data: {
      datasets: [
        { label: "3500 W Lower Bound", data: p3500, showLine: true, pointRadius: 0, borderColor: "#3b82f6", borderDash: [5, 5] },
        { label: "9000 W Upper Bound", data: p9000, showLine: true, pointRadius: 0, borderColor: "#f59e0b", borderDash: [5, 5] },
        { label: "Live Operating Point", data: [{ x: 1500, y: 40 }], pointRadius: 7, backgroundColor: "#ef4444" },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { title: { display: true, text: "Rotational speed [rpm]" }, min: 1100, max: 2950 },
        y: { title: { display: true, text: "Torque [Nm]" }, min: 0, max: 85 },
      },
    },
  });

  // OSF Envelope: Torque vs Tool wear
  const wears = [];
  for (let w = 150; w <= 260; w += 5) wears.push(w);
  CHARTS.osfEnv = new Chart(document.getElementById("chart-osf-env").getContext("2d"), {
    type: "scatter",
    data: {
      datasets: [
        { label: "L Limit (11,000)", data: wears.map((w) => ({ x: w, y: 11000 / w })), showLine: true, pointRadius: 0, borderColor: "#ef4444" },
        { label: "M Limit (12,000)", data: wears.map((w) => ({ x: w, y: 12000 / w })), showLine: true, pointRadius: 0, borderColor: "#f59e0b" },
        { label: "H Limit (13,000)", data: wears.map((w) => ({ x: w, y: 13000 / w })), showLine: true, pointRadius: 0, borderColor: "#10b981" },
        { label: "Live Operating Point", data: [{ x: 100, y: 40 }], pointRadius: 7, backgroundColor: "#3b82f6" },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { title: { display: true, text: "Tool wear [min]" }, min: 0, max: 270 },
        y: { title: { display: true, text: "Torque [Nm]" }, min: 0, max: 85 },
      },
    },
  });
}

function updatePhysicsEnvelopeLivePoint(raw) {
  if (CHARTS.pwfEnv) {
    CHARTS.pwfEnv.data.datasets[2].data = [{ x: raw["Rotational speed [rpm]"], y: raw["Torque [Nm]"] }];
    CHARTS.pwfEnv.update();
  }
  if (CHARTS.osfEnv) {
    CHARTS.osfEnv.data.datasets[3].data = [{ x: raw["Tool wear [min]"], y: raw["Torque [Nm]"] }];
    CHARTS.osfEnv.update();
  }
}

function setupTabs() {
  const buttons = document.querySelectorAll(".tab-btn");
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      buttons.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const targetId = `#${btn.dataset.target}`;
      WINDOW_IDS.forEach((wid) => {
        const el = document.querySelector(wid);
        if (el) el.classList.toggle("active", wid === targetId);
      });
    });
  });
}

async function initApp() {
  setupTabs();

  const themeBtn = document.getElementById("theme-toggle");
  themeBtn.addEventListener("click", () => {
    const html = document.documentElement;
    const next = html.getAttribute("data-theme") === "dark" ? "light" : "dark";
    html.setAttribute("data-theme", next);
    themeBtn.textContent = next === "dark" ? "Light Mode" : "Dark Mode";
  });

  const resp = await fetch("model_artifacts.json");
  MODEL = await resp.json();

  document.getElementById("model-status").textContent =
    `Loaded ${MODEL.model_info.n_trees} XGBoost trees | τ_F1=${MODEL.tau_f1} | τ_F2=${MODEL.tau_f2}`;

  const tauSlider = document.getElementById("inp-tau");
  tauSlider.value = MODEL.tau_f1;

  document.getElementById("btn-tau-f1").addEventListener("click", () => {
    tauSlider.value = MODEL.tau_f1;
    updateLiveView();
  });
  document.getElementById("btn-tau-f2").addEventListener("click", () => {
    tauSlider.value = MODEL.tau_f2;
    updateLiveView();
  });

  ["inp-type", "inp-air", "inp-proc", "inp-speed", "inp-torque", "inp-wear", "inp-tau"].forEach((id) => {
    document.getElementById(id).addEventListener("input", updateLiveView);
  });

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.preset;
      const found = MODEL.holdout_samples.find((s) => s.true_subtype === target) || MODEL.holdout_samples[0];
      if (found) setLiveInputs(found);
    });
  });

  document.getElementById("btn-save-log").addEventListener("click", () => {
    const raw = readLiveInputs();
    const tau = parseFloat(tauSlider.value);
    const res = predictSample(raw, tau);
    const note = document.getElementById("live-note").value.trim();
    const hist = getHistory();
    hist.unshift({
      timestamp: new Date().toLocaleString(),
      Type: raw.Type,
      speed: raw["Rotational speed [rpm]"],
      torque: raw["Torque [Nm]"],
      wear: raw["Tool wear [min]"],
      powerW: res.physics.Power_W,
      strainRatio: res.physics.Strain_Ratio,
      prob: res.prob,
      tau,
      status: res.status,
      note,
    });
    saveHistory(hist);
    document.getElementById("live-note").value = "";
    renderHistoryTable();
  });

  document.getElementById("btn-run-25").addEventListener("click", () => runBatch(MODEL.holdout_samples));
  document.getElementById("batch-filter").addEventListener("change", renderBatchView);
  document.getElementById("csv-upload").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const txt = await file.text();
    const rows = parseCSVText(txt);
    if (rows.length) runBatch(rows);
  });
  document.getElementById("btn-export-batch-csv").addEventListener("click", () => {
    if (BATCH_RESULTS.length) downloadFile("batch_predictions.csv", toCSV(BATCH_RESULTS), "text/csv");
  });

  document.getElementById("history-filter").addEventListener("change", renderHistoryTable);
  document.getElementById("btn-clear-hist").addEventListener("click", () => {
    localStorage.removeItem(HISTORY_KEY);
    renderHistoryTable();
  });
  document.getElementById("btn-export-hist-csv").addEventListener("click", () => {
    const h = getHistory();
    if (h.length) downloadFile("audit_history.csv", toCSV(h), "text/csv");
  });
  document.getElementById("btn-export-hist-json").addEventListener("click", () => {
    downloadFile("audit_history.json", JSON.stringify(getHistory(), null, 2), "application/json");
  });

  renderPerformanceTab();
  renderPhysicsTab();
  renderHistoryTable();
  runBatch(MODEL.holdout_samples);
  updateLiveView();
}

document.addEventListener("DOMContentLoaded", initApp);
