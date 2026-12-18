(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const state = {
    horizon: 3,
    mode: "xgboost",
    times: [],
    goodIndices: [],
    current: -1,
    currentPosition: 0,
    map: null,
    timer: null,
    metadata: null
  };

  const fmt = (value, digits = 6) =>
    (value === null || value === undefined || !Number.isFinite(Number(value)))
      ? "—"
      : Number(value).toFixed(digits);
  const pct = (value) => `${fmt(value, 1)}%`;
  const signedPct = (fraction) => `${Number(fraction) >= 0 ? "+" : ""}${fmt(Number(fraction) * 100, 2)}%`;

  async function api(path) {
    const response = await fetch(path, { headers: { Accept: "application/json" } });
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(body.detail || `API request failed (${response.status})`);
    return body;
  }

  function escapeHtml(value) {
    return String(value).replace(/[&<>"']/g, (char) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
    })[char]);
  }

  function showNoData(message) {
    $("service-state").textContent = "MODEL REPLAY NOT READY";
    const notice = $("status-notice");
    notice.innerHTML = `<div class="notice-icon">!</div><div><b>MY30 XGBoost validation export is not ready</b><p>${escapeHtml(message)} Run <code>python .\\scripts\\export_my30_xgboost_replay.py</code> from the project root, then restart the app.</p></div>`;
    $("map-empty").style.display = "block";
    $("map-empty").textContent = "No verified MY30 XGBoost prediction archive is installed.";
  }

  function showMetrics(meta) {
    const evaluation = meta.model_evaluation;
    const validation = evaluation.validation_metrics;
    const test = evaluation.locked_test_evaluation.equal_year_aggregate_metrics;

    const t3 = test["3"];
    const t5 = test["5"];
    $("mae3").textContent = fmt(t3.xgb_mae);
    $("mae3-detail").textContent = `Persistence ${fmt(t3.persistence_mae)} · skill ${signedPct(t3.mae_skill_vs_persistence)}`;
    $("rmse3").textContent = fmt(t3.xgb_rmse);
    $("rmse3-detail").textContent = `Persistence ${fmt(t3.persistence_rmse)} · skill ${signedPct(t3.rmse_skill_vs_persistence)}`;
    $("mae5").textContent = fmt(t5.xgb_mae);
    $("mae5-detail").textContent = `Persistence ${fmt(t5.persistence_mae)} · skill ${signedPct(t5.mae_skill_vs_persistence)}`;
    $("rmse5").textContent = fmt(t5.xgb_rmse);
    $("rmse5-detail").textContent = `Persistence ${fmt(t5.persistence_rmse)} · skill ${signedPct(t5.rmse_skill_vs_persistence)}`;

    const validationRows = [3, 5].map((h) => {
      const v = validation[String(h)];
      const t = test[String(h)];
      return `<tr>
        <td>+${h} sols</td>
        <td>${fmt(v.pooled_area_weighted_mae)}</td>
        <td>${fmt(v.persistence_pooled_area_weighted_mae)}</td>
        <td class="${v.mae_skill_vs_persistence >= 0 ? "positive" : "negative"}">${signedPct(v.mae_skill_vs_persistence)}</td>
        <td>${fmt(t.xgb_mae)}</td>
        <td>${fmt(t.persistence_mae)}</td>
        <td class="${t.mae_skill_vs_persistence >= 0 ? "positive" : "negative"}">${signedPct(t.mae_skill_vs_persistence)}</td>
      </tr>`;
    }).join("");
    $("validation-results").innerHTML = validationRows;

    const byYear = evaluation.locked_test_evaluation.by_year_metrics || [];
    const yearRows = byYear.slice().sort((a, b) =>
      a.martian_year.localeCompare(b.martian_year) || a.horizon_sols - b.horizon_sols
    ).map((item) => `<tr>
      <td>${escapeHtml(item.martian_year)}</td>
      <td>+${Number(item.horizon_sols)} sols</td>
      <td>${fmt(item.xgb_mae)}</td>
      <td>${fmt(item.persistence_mae)}</td>
      <td class="${item.mae_skill_vs_persistence >= 0 ? "positive" : "negative"}">${signedPct(item.mae_skill_vs_persistence)}</td>
      <td>${fmt(item.mean_issue_time_area_coverage_percent, 2)}%</td>
      <td>${escapeHtml(item.source_dataset_version)}</td>
    </tr>`).join("");
    $("year-results").innerHTML = yearRows || '<tr><td colspan="7">No year-level metrics were found.</td></tr>';

    const my33 = byYear.filter((item) => item.martian_year === "MY33");
    const my33Text = my33.map((item) => `+${item.horizon_sols}: ${signedPct(item.mae_skill_vs_persistence)}`).join("; ");
    $("my33-warning").textContent = `MY33 performance: ${my33Text || "not available"}. XGBoost is weaker than persistence in this year. MY33 uses dataset version 2.1 with different retrieval weighting from the preceding version 2.0 years. This is a documented limitation, not a proven cause.`;
    $("source-info").textContent = `${meta.source_dataset_version} · ${meta.source_instruments_year_level}`;
  }

  function chooseMedianCoverageIndex() {
    if (!state.goodIndices.length) return -1;
    const ranked = [...state.goodIndices].sort((a, b) => {
      const delta = state.times[a].coverage_percent - state.times[b].coverage_percent;
      return delta || a - b;
    });
    return ranked[Math.floor(ranked.length / 2)];
  }

  async function init() {
    try {
      const health = await api("/api/health");
      if (!health.data_ready) throw new Error(health.detail);
      const metadata = await api("/api/summary");
      state.metadata = metadata;
      showMetrics(metadata);
      $("service-state").textContent = "MY30 REPLAY + FROZEN MODEL READY";
      $("service-state").previousElementSibling.style.background = "var(--green)";
      bindControls();
      const defaultIndex = await loadTimes();
      if (defaultIndex >= 0) await selectIndex(defaultIndex);
    } catch (error) {
      showNoData(error.message || "Unable to load the verified validation replay.");
    }
  }

  async function loadTimes() {
    const result = await api(`/api/times?horizon_sols=${state.horizon}`);
    state.times = result.items;
    state.goodIndices = state.times
      .filter((item) => item.valid_cells > 0 && Number.isFinite(Number(item.coverage_percent)))
      .map((item) => item.issue_index);

    const range = $("issue-range");
    const hasTimes = state.goodIndices.length > 0;
    range.min = "0";
    range.max = String(Math.max(0, state.goodIndices.length - 1));
    range.value = "0";
    range.disabled = !hasTimes;
    $("prev-btn").disabled = !hasTimes;
    $("next-btn").disabled = !hasTimes;
    $("play-btn").disabled = !hasTimes;
    $("issue-position").textContent = hasTimes ? `ISSUE 001 / ${state.goodIndices.length}` : "NO VALID ISSUES";
    $("issue-coverage").textContent = "—% AREA COVERAGE";
    state.current = -1;
    state.currentPosition = 0;
    drawCoverage();
    return chooseMedianCoverageIndex();
  }

  function bindControls() {
    [3, 5].forEach((horizon) => {
      $(horizon === 3 ? "h3-btn" : "h5-btn").addEventListener("click", async () => {
        stopPlayback();
        state.horizon = horizon;
        $("h3-btn").classList.toggle("active", horizon === 3);
        $("h5-btn").classList.toggle("active", horizon === 5);
        try {
          const defaultIndex = await loadTimes();
          if (defaultIndex >= 0) await selectIndex(defaultIndex);
          else {
            state.map = null;
            drawMap();
          }
        } catch (error) {
          showNoData(error.message || "Unable to change forecast horizon.");
        }
      });
    });

    $("map-mode").addEventListener("change", (event) => {
      state.mode = event.target.value;
      drawMap();
    });
    $("issue-range").addEventListener("input", (event) => {
      const position = Number(event.target.value);
      const index = state.goodIndices[position];
      if (Number.isInteger(index)) selectIndex(index);
    });
    $("prev-btn").addEventListener("click", () => step(-1));
    $("next-btn").addEventListener("click", () => step(1));
    $("play-btn").addEventListener("click", () => state.timer ? stopPlayback() : startPlayback());
    $("coverage-canvas").addEventListener("click", selectFromCoveragePlot);
    $("coverage-canvas").addEventListener("keydown", (event) => {
      if (event.key === "ArrowLeft") { event.preventDefault(); step(-1); }
      if (event.key === "ArrowRight") { event.preventDefault(); step(1); }
    });
    window.addEventListener("resize", () => { drawMap(); drawCoverage(); });
  }

  async function selectIndex(index) {
    const position = state.goodIndices.indexOf(index);
    if (position < 0) return;
    state.current = index;
    state.currentPosition = position;
    $("issue-range").value = String(position);
    $("issue-position").textContent = `ISSUE ${String(position + 1).padStart(3, "0")} / ${state.goodIndices.length}`;
    const time = state.times[index];
    $("issue-coverage").textContent = `${pct(time.coverage_percent)} AREA COVERAGE`;
    try {
      state.map = await api(`/api/map?issue_index=${index}&horizon_sols=${state.horizon}`);
      updateReadouts();
      drawMap();
      drawCoverage();
    } catch (error) {
      $("map-empty").style.display = "block";
      $("map-empty").textContent = error.message;
    }
  }

  function step(direction) {
    if (!state.goodIndices.length) return;
    const next = (state.currentPosition + direction + state.goodIndices.length) % state.goodIndices.length;
    selectIndex(state.goodIndices[next]);
  }

  function startPlayback() {
    if (state.timer || !state.goodIndices.length) return;
    $("play-btn").textContent = "Ⅱ PAUSE REPLAY";
    state.timer = window.setInterval(() => step(1), 900);
  }

  function stopPlayback() {
    if (state.timer) window.clearInterval(state.timer);
    state.timer = null;
    $("play-btn").textContent = "▶ PLAY REPLAY";
  }

  function updateReadouts() {
    const map = state.map;
    if (!map) return;
    $("issue-sol").textContent = fmt(map.issue_time_sols, 1);
    $("issue-ls").textContent = `Ls ${fmt(map.issue_ls_deg, 1)}°`;
    $("target-sol").textContent = fmt(map.target_time_sols, 1);
    $("target-ls").textContent = `${fmt(map.target_ls_deg, 1)}°`;
    $("valid-cells").textContent = map.valid_cells.toLocaleString();
    $("coverage").textContent = pct(map.coverage_percent);
    $("input-age").textContent = `${fmt(map.mean_input_age_sols, 2)} sols`;
    $("grid-shape").textContent = `${map.latitude_deg.length} × ${map.longitude_deg.length}`;
    $("grid-info").textContent = `NATIVE GRID · ${map.latitude_deg.length} × ${map.longitude_deg.length}`;

    const warning = $("coverage-warning");
    if (map.coverage_percent < 20) {
      warning.hidden = false;
      warning.textContent = `VERY SPARSE SPATIAL SUPPORT — only ${map.valid_cells.toLocaleString()} of ${map.latitude_deg.length * map.longitude_deg.length} grid cells (${pct(map.coverage_percent)} area coverage) are valid for this issue time. Interpret this as a partial observation comparison, not a global forecast map.`;
    } else if (map.coverage_percent < 60) {
      warning.hidden = false;
      warning.textContent = `LIMITED SPATIAL SUPPORT — ${pct(map.coverage_percent)} area coverage. Large unobserved regions remain; interpret the map cautiously.`;
    } else {
      warning.hidden = true;
      warning.textContent = "";
    }
  }

  function valuesForMode() {
    const map = state.map;
    if (!map) return [];
    if (state.mode === "persistence") return map.persistence_prediction_cdod610;
    if (state.mode === "observed") return map.observed_cdod610;
    if (state.mode === "error") return map.xgboost_absolute_error_cdod610;
    if (state.mode === "persistence_error") return map.persistence_absolute_error_cdod610;
    return map.xgboost_prediction_cdod610;
  }

  function currentMapTitle() {
    return ({
      xgboost: "XGBOOST FORECAST",
      persistence: "PERSISTENCE BASELINE",
      observed: "RETROSPECTIVE TARGET CDOD",
      error: "XGBOOST ABSOLUTE ERROR",
      persistence_error: "PERSISTENCE ABSOLUTE ERROR"
    })[state.mode] || "XGBOOST FORECAST";
  }

  function interpolateColor(t) {
    const stops = [[39, 102, 162], [36, 166, 162], [180, 199, 92], [239, 139, 72], [201, 74, 93]];
    const x = Math.max(0, Math.min(0.999999, t)) * (stops.length - 1);
    const index = Math.floor(x);
    const fraction = x - index;
    const a = stops[index];
    const b = stops[index + 1];
    return `rgb(${a.map((value, j) => Math.round(value + (b[j] - value) * fraction)).join(",")})`;
  }

  function quantile(values, q) {
    if (!values.length) return 1;
    const sorted = values.slice().sort((a, b) => a - b);
    return sorted[Math.min(sorted.length - 1, Math.floor(q * (sorted.length - 1)))];
  }

  function drawMap() {
    const canvas = $("map-canvas");
    const empty = $("map-empty");
    const ctx = canvas.getContext("2d");
    const map = state.map;
    if (!map) { empty.style.display = "block"; return; }
    empty.style.display = "none";
    const grid = valuesForMode();
    const height = grid.length;
    const width = grid[0]?.length || 0;
    if (!height || !width) return;

    const isError = state.mode === "error" || state.mode === "persistence_error";
    const valid = [];
    for (const row of grid) for (const value of row) {
      if (value !== null && Number.isFinite(value)) valid.push(value);
    }
    const max = isError ? Math.max(0.0005, quantile(valid, 0.97)) : 2.0;
    const pad = 24;
    const cellW = (canvas.width - pad * 2) / width;
    const cellH = (canvas.height - pad * 2) / height;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#07131e";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    const latOrder = map.latitude_deg.map((value, index) => ({ value, index })).sort((a, b) => b.value - a.value);
    const lonOrder = map.longitude_deg.map((value, index) => ({ value: ((value % 360) + 360) % 360, index })).sort((a, b) => a.value - b.value);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const sourceY = latOrder[y].index;
        const sourceX = lonOrder[x].index;
        const value = grid[sourceY][sourceX];
        ctx.fillStyle = value === null ? "#182431" : interpolateColor(Math.log1p(Math.max(0, value)) / Math.log1p(max));
        ctx.fillRect(pad + x * cellW, pad + y * cellH, Math.ceil(cellW + 0.2), Math.ceil(cellH + 0.2));
      }
    }
    ctx.strokeStyle = "#6a8797";
    ctx.lineWidth = 1;
    ctx.strokeRect(pad, pad, width * cellW, height * cellH);
    ctx.fillStyle = "#7f98aa";
    ctx.font = "11px ui-monospace,monospace";
    ctx.fillText("90°N", 3, pad + 4);
    ctx.fillText("0°", 3, canvas.height / 2);
    ctx.fillText("90°S", 3, canvas.height - pad);
    ctx.fillText("0°", pad, canvas.height - 6);
    ctx.fillText("180°", canvas.width / 2 - 10, canvas.height - 6);
    ctx.fillText("360°", canvas.width - pad - 30, canvas.height - 6);
    $("legend-min").textContent = "0.00";
    $("legend-max").textContent = isError ? fmt(max, 4) : fmt(max, 1);
    $("legend-unit").textContent = isError ? "ABS. ERROR · Pa/Pa" : "CDOD · Pa/Pa";
    $("map-heading").textContent = currentMapTitle();
  }

  function drawCoverage() {
    const canvas = $("coverage-canvas");
    const ctx = canvas.getContext("2d");
    const items = state.times;
    if (!items.length) return;
    const width = canvas.width;
    const height = canvas.height;
    const left = 42, right = 16, top = 14, bottom = 25;
    const plotW = width - left - right;
    const plotH = height - top - bottom;
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#0a1722";
    ctx.fillRect(0, 0, width, height);
    ctx.strokeStyle = "#294153";
    ctx.lineWidth = 1;
    ctx.font = "10px ui-monospace,monospace";
    ctx.fillStyle = "#7890a3";
    [0, 25, 50, 75, 100].forEach((value) => {
      const y = top + plotH * (1 - value / 100);
      ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(width - right, y); ctx.stroke();
      ctx.fillText(`${value}%`, 4, y + 3);
    });
    ctx.strokeStyle = "#35c5c0";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    items.forEach((item, index) => {
      const x = left + plotW * index / Math.max(1, items.length - 1);
      const y = top + plotH * (1 - Math.max(0, Math.min(100, item.coverage_percent)) / 100);
      if (index === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    const current = state.current >= 0 ? items[state.current] : null;
    if (current) {
      const x = left + plotW * state.current / Math.max(1, items.length - 1);
      const y = top + plotH * (1 - current.coverage_percent / 100);
      ctx.fillStyle = "#f5a35c";
      ctx.beginPath(); ctx.arc(x, y, 5, 0, Math.PI * 2); ctx.fill();
    }
    ctx.fillStyle = "#7890a3";
    ctx.fillText("0", left, height - 6);
    ctx.fillText(String(items.length - 1), width - right - 25, height - 6);
    const values = items.map((item) => item.coverage_percent).filter(Number.isFinite);
    $("coverage-range").textContent = values.length ? `${fmt(Math.min(...values), 1)}–${fmt(Math.max(...values), 1)}%` : "—";
  }

  function selectFromCoveragePlot(event) {
    if (!state.times.length || !state.goodIndices.length) return;
    const canvas = $("coverage-canvas");
    const rect = canvas.getBoundingClientRect();
    const x = (event.clientX - rect.left) * (canvas.width / rect.width);
    const left = 42, right = 16;
    const plotW = canvas.width - left - right;
    const fraction = Math.max(0, Math.min(1, (x - left) / plotW));
    const approximateIndex = Math.round(fraction * (state.times.length - 1));
    let selected = state.goodIndices[0];
    let smallestDistance = Infinity;
    for (const index of state.goodIndices) {
      const distance = Math.abs(index - approximateIndex);
      if (distance < smallestDistance) {
        smallestDistance = distance;
        selected = index;
      }
    }
    selectIndex(selected);
  }

  init();
})();
