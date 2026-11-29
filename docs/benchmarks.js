{
  // Measurements transcribed from BENCHMARKS.md. Missing fields are unreported.
  const hardwareRuns = [
    { id: "150617Z_077490", batch: "B0", group: "control", condition: "Empty open pipe", cancellation: 14.27, snr: 34.25, drop: 0, sweeps: "5/5" },
    { id: "150633Z_1fcbf5", batch: "B0", group: "control", status: "Inconclusive", statusGroup: "fault", condition: "Empty open pipe (gain drop)", cancellation: 11.30, snr: 29.69, sweeps: "5/5",
      note: "Severe gain drop (alpha=0.163) put scaled cancellation at 11.30 dB (< 12 dB floor); flagged for retry." },
    { id: "154357Z_93c83f", batch: "B0", group: "control", status: "Anomaly suspected", statusGroup: "far", condition: "Empty open pipe", cancellation: 13.19, snr: 38.12, drop: 0, sweeps: "5/5",
      note: "A 24.5σ change at the far end prompted an advisory." },
    { id: "195922Z_8d1beb", batch: "B1", group: "control", condition: "Empty open pipe", cancellation: 16.70, snr: 26.18, drop: 4.3, sweeps: "5/5" },
    { id: "201927Z_d530b0", batch: "B2", group: "control", condition: "Empty open pipe", cancellation: 30.25, snr: 42.46, drop: 0, sweeps: "5/5" },
    { id: "200146Z_6874ef", batch: "B1", group: "interior", status: "Inconclusive", statusGroup: "fault", condition: "Dense block near the start", cancellation: 11.85, snr: 38.29, sweeps: "5/5",
      note: "Scaled cancellation was 11.85 dB (< 12 dB floor); flagged for retry instead of localizing." },
    { id: "195702Z_12a4ce", batch: "B1", group: "interior", condition: "Ballpoint pen in the middle", cancellation: 19.30, snr: 41.09, location: 13.71, spread: 0, sweeps: "5/5",
      note: "Moderate partial obstruction (17.6σ)." },
    { id: "202018Z_7901fc", batch: "B2", group: "interior", condition: "Ballpoint pen extending to ~21 cm", cancellation: 25.23, snr: 41.30, location: 18.77, spread: 2.17, sweeps: "5/5",
      note: "Moderate partial obstruction. Its front was placed at approximately 7–10 cm." },
    { id: "155110Z_6c0c12", batch: "B0", group: "interior", condition: "Ballpoint pen in the middle", cancellation: 30.67, snr: 42.62, location: 20.21, spread: 1.44, sweeps: "5/5",
      note: "Moderate partial obstruction." },
    { id: "155727Z_7731eb", batch: "B0", group: "interior", condition: "Thin fabric lanyard strap", cancellation: 41.27, snr: 42.36, location: 29.23, spread: .36, sweeps: "5/5",
      note: "Low acoustic response. This run had the highest direct-path cancellation." },
    { id: "202205Z_c4afe1", batch: "B2", group: "near", condition: "Plastic plug near ~3 cm", cancellation: 15.57, snr: 47.05, drop: 95.5, sweeps: "5/5",
      note: "Check near end. The plug strongly attenuated the far-end reflection." },
    { id: "202052Z_eee10f", batch: "B2", group: "near", condition: "Dense block near ~5 cm", cancellation: 14.04, snr: 42.33, drop: 0, sweeps: "5/5",
      note: "Check near end. The strongest echo in the entrance margin was near 6.1 cm." },
    { id: "160432Z_ad6650", batch: "B0", group: "far", condition: "Ballpoint pen near the exit", cancellation: 21.53, snr: 26.76, drop: 36.8, sweeps: "5/5",
      note: "Check far end. The open-end reflection lost 36.8% of its strength." },
    { id: "200307Z_e9513a", batch: "B1", group: "far", condition: "ID strap and metal hook near the exit", cancellation: 25.94, snr: 40.63, drop: 41, sweeps: "5/5",
      note: "Check far end. The open-end reflection lost 41.0% of its strength." },
    { id: "202124Z_45c0e9", batch: "B2", group: "far", condition: "Ballpoint pen at the pipe exit", cancellation: 25.36, snr: 42.37, drop: 0, sweeps: "5/5",
      note: "Check far end. A 10.1σ change at the exit prompted an advisory." },
    { id: "150514Z_36c035", batch: "B0", group: "fault", condition: "Phone fixture shifted", cancellation: 0, snr: 35.66, sweeps: "0/5",
      note: "No sweep passed the alignment and gain checks." },
    { id: "200044Z_07de2e", batch: "B1", group: "fault", condition: "Standing wave after a coupling shift", cancellation: 11.28, snr: 26.71, sweeps: "5/5",
      note: "Cancellation fell below the 12 dB floor and the trace triggered the standing-wave guard." },
    { id: "202405Z_49ec4a", batch: "B3", group: "fault", condition: "Finger tap during the first sweep", cancellation: 37.59, snr: 40.30, sweeps: "5/5",
      note: "Four of the five sweeps agreed on the candidate echo. This setup required all five to agree." },
  ];

  const benchmarkGroups = [
    { id: "control", label: "Empty controls", status: "No detectable anomaly" },
    { id: "interior", label: "Interior obstructions", status: "Anomaly detected" },
    { id: "near", label: "Near-end tests", status: "Anomaly suspected" },
    { id: "far", label: "Far-end tests", status: "Anomaly suspected" },
    { id: "fault", label: "Fault captures", status: "Inconclusive" },
  ];

  const benchmarkMetrics = {
    cancellation: {
      label: "Direct-path cancellation", unit: "dB", max: 45, ticks: [0, 10, 20, 30, 40, 45], digits: 2, gate: 12,
      note: "The dashed line marks the 12 dB cancellation floor used on this bench. A capture also had to pass sweep agreement and other quality checks.",
    },
    snr: {
      label: "Direct-path signal-to-noise ratio", unit: "dB", max: 50, ticks: [0, 10, 20, 30, 40, 50], digits: 2,
      note: "SNR describes the strength of the direct arrival relative to noise. Scan quality also depends on fixture stability and agreement across sweeps.",
    },
    drop: {
      label: "Far-end reflection drop", unit: "%", max: 100, ticks: [0, 25, 50, 75, 100], digits: 1,
      note: "A high drop means the open-end reflection weakened relative to the empty-pipe baseline. The plot uses the nine quality-passing runs with a logged drop.",
    },
    location: {
      label: "Estimated obstruction location", unit: "cm", max: 50, ticks: [0, 10, 20, 30, 40, 50], digits: 2, margins: [9.1, 43],
      note: "Distance is measured from the sensor end. Shaded margins mark the approximate limits of interior localization on this fixture.",
    },
  };

  const workbench = document.querySelector("[data-benchmarks]");
  const metricButtons = workbench.querySelectorAll("[data-metric]");
  const metricTitle = workbench.querySelector("[data-metric-title]");
  const metricCount = workbench.querySelector("[data-metric-count]");
  const metricNote = workbench.querySelector("[data-metric-note]");
  const benchmarkPlot = workbench.querySelector("[data-plot]");
  const runPicker = workbench.querySelector("[data-run-picker]");
  const mobileRunPicker = workbench.querySelector("[data-mobile-run-picker]");
  const runContext = workbench.querySelector("[data-run-context]");
  const runId = workbench.querySelector("[data-run-id]");
  const runCondition = workbench.querySelector("[data-run-condition]");
  const runStatus = workbench.querySelector("[data-run-status]");
  const runValue = workbench.querySelector("[data-run-value]");
  const runMetric = workbench.querySelector("[data-run-metric]");
  const runNote = workbench.querySelector("[data-run-note]");
  const runData = workbench.querySelector("[data-run-data]");
  const runPosition = workbench.querySelector("[data-run-position]");
  const previewValue = workbench.querySelector("[data-plot-selection-value]");
  const motionPreference = window.matchMedia("(prefers-reduced-motion: reduce)");
  const runsById = new Map(hardwareRuns.map((run) => [run.id, run]));
  const pointsByRun = new Map();
  let activeMetric = "cancellation";
  let activeRun = runsById.get("155727Z_7731eb");
  let plotButtons = [];
  let readoutAnimation;

  function plotElement(tag, className, content) {
    const node = document.createElement(tag);
    node.className = className;
    if (content !== undefined) node.textContent = content;
    return node;
  }

  function placeAt(element, value) {
    element.style.setProperty("--x", 100 * value / benchmarkMetrics[activeMetric].max + "%");
    return element;
  }

  function formatMeasurement(value, metric) {
    if (value === undefined) return "Not logged";
    const separator = metric.unit === "%" ? "" : " ";
    return value.toFixed(metric.digits) + separator + metric.unit;
  }

  function buildScale(track, showLabels) {
    track.replaceChildren();
    const metric = benchmarkMetrics[activeMetric];
    for (const tick of metric.ticks) {
      track.append(placeAt(plotElement("span", showLabels ? "plot-tick" : "plot-line", showLabels ? tick : undefined), tick));
    }
    if (metric.gate !== undefined) {
      const gate = plotElement("span", showLabels ? "plot-gate-label" : "plot-gate", showLabels ? "12 dB floor" : undefined);
      track.append(placeAt(gate, metric.gate));
    }
    if (!showLabels && metric.margins) {
      const [near, far] = metric.margins;
      const nearZone = plotElement("span", "plot-zone near-zone");
      const farZone = plotElement("span", "plot-zone far-zone");
      nearZone.style.width = 100 * near / metric.max + "%";
      farZone.style.width = 100 * (metric.max - far) / metric.max + "%";
      track.prepend(nearZone, farZone);
    }
  }

  const axisScale = plotElement("div", "plot-track-inner");
  const axisUnit = plotElement("span", "plot-axis-unit");

  function createPlot() {
    const axis = plotElement("div", "plot-row plot-axis");
    const axisFrame = plotElement("div", "plot-track");
    axis.setAttribute("aria-hidden", "true");
    axisFrame.append(axisScale);
    axis.append(axisUnit, axisFrame);
    benchmarkPlot.append(axis);
    return benchmarkGroups.map((group) => {
      const groupRuns = hardwareRuns.filter((run) => run.group === group.id);
      const row = plotElement("div", "plot-row");
      const label = plotElement("span", "plot-category", group.label);
      const count = plotElement("span", "plot-category-count");
      label.append(count);
      const frame = plotElement("div", "plot-track");
      const track = plotElement("div", "plot-track-inner");
      const scale = plotElement("div", "plot-scale");
      scale.setAttribute("aria-hidden", "true");
      const unavailable = plotElement("span", "plot-unavailable", "No values logged");
      track.append(scale, unavailable);
      for (const run of groupRuns) {
        const point = plotElement("button", "plot-point");
        const valueLabel = plotElement("span", "plot-point-value");
        valueLabel.setAttribute("aria-hidden", "true");
        point.type = "button";
        point.dataset.run = run.id;
        point.dataset.group = group.id;
        point.append(valueLabel);
        track.append(point);
        pointsByRun.set(run.id, { point, valueLabel });
      }
      frame.append(track);
      row.append(label, frame);
      benchmarkPlot.append(row);
      return { row, group, count, groupRuns, scale, unavailable };
    });
  }

  const plotRows = createPlot();

  function updatePlot() {
    const metric = benchmarkMetrics[activeMetric];
    buildScale(axisScale, true);
    axisUnit.textContent = metric.unit;
    plotButtons = [];
    for (const { count, groupRuns, scale, unavailable } of plotRows) {
      buildScale(scale, false);
      const ranked = groupRuns.filter((run) => run[activeMetric] !== undefined)
        .sort((first, second) => first[activeMetric] - second[activeMetric]);
      unavailable.hidden = ranked.length > 0;
      count.textContent = ranked.length === groupRuns.length
        ? groupRuns.length + " runs"
        : ranked.length + " of " + groupRuns.length + " plotted";
      for (const run of groupRuns) {
        pointsByRun.get(run.id).point.hidden = run[activeMetric] === undefined;
      }

      const lanes = ranked.length > 3 ? [-26, 0, 26, -13, 13] : [0, -18, 18];
      for (const [index, run] of ranked.entries()) {
        const { point, valueLabel } = pointsByRun.get(run.id);
        const value = run[activeMetric];
        const measurement = formatMeasurement(value, metric);
        placeAt(point, value);
        point.dataset.valueSide = value >= .65 * metric.max ? "left" : "right";
        point.style.setProperty("--displacement", lanes[index] + "px");
        point.setAttribute("aria-label", run.condition + ", " + measurement + ", " + run.id);
        valueLabel.textContent = measurement;
        plotButtons.push(point);
      }
    }
  }

  function animatePlot(previousPositions) {
    const newPositions = plotButtons.map((point) => [point, point.getBoundingClientRect(), point.offsetWidth]);
    for (const [point, current, width] of newPositions) {
      const before = previousPositions.get(point);
      if (!before) {
        point.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 220, easing: "ease-out" });
        continue;
      }
      const displayScale = current.width / width;
      const x = (before.left - current.left) / displayScale;
      const y = (before.top - current.top) / displayScale;
      if (Math.abs(x) < .5 && Math.abs(y) < .5) continue;
      point.animate([
        { translate: x + "px " + y + "px" },
        { translate: "0 0" },
      ], { duration: 360, easing: "cubic-bezier(.2,.72,.25,1)" });
    }
  }

  function showRun(run) {
    activeRun = run;
    const group = benchmarkGroups.find((entry) => entry.id === run.group);
    const metric = benchmarkMetrics[activeMetric];
    runPicker.value = mobileRunPicker.value = run.id;
    runContext.textContent = group.label + " / " + run.batch;
    runId.textContent = run.id;
    runCondition.textContent = run.condition;
    runStatus.textContent = run.status ?? group.status;
    runStatus.dataset.group = run.statusGroup ?? run.group;
    runNote.textContent = run.note ?? "";
    runNote.hidden = !run.note;

    const value = run[activeMetric];
    runValue.toggleAttribute("data-missing", value === undefined);
    runValue.textContent = value === undefined ? "—" : value.toFixed(metric.digits);
    if (value !== undefined) {
      runValue.append(plotElement("span", "run-unit", metric.unit));
    }
    runMetric.textContent = value === undefined ? metric.label + " · Not logged" : metric.label;
    previewValue.textContent = value === undefined ? "Measurement not logged" : formatMeasurement(value, metric);

    const rows = [];
    if (activeMetric !== "cancellation") {
      rows.push(["Direct cancellation", formatMeasurement(run.cancellation, benchmarkMetrics.cancellation)]);
    }
    if (run.location !== undefined && activeMetric !== "location") {
      rows.push(["Estimated location", formatMeasurement(run.location, benchmarkMetrics.location)]);
    }
    if (run.spread !== undefined) {
      rows.push(["Sweep spread", run.spread.toFixed(2) + " cm"]);
    }
    rows.push(["Sweeps kept", run.sweeps]);
    runData.replaceChildren(...rows.map(([label, value]) => {
      const row = document.createElement("div");
      row.append(plotElement("dt", "run-data-label", label), plotElement("dd", "run-data-value", value));
      return row;
    }));

    const index = plotButtons.findIndex((button) => button.dataset.run === run.id);
    const activePoint = plotButtons[index];
    runPosition.textContent = index < 0
      ? plotButtons.length + " plotted"
      : (index + 1) + " of " + plotButtons.length + " plotted";
    for (const { point } of pointsByRun.values()) {
      point.setAttribute("aria-pressed", String(point === activePoint));
      point.tabIndex = point === (activePoint ?? plotButtons[0]) ? 0 : -1;
    }
    for (const { row, group } of plotRows) {
      row.toggleAttribute("data-selected", activePoint?.dataset.group === group.id);
    }
  }

  function switchMetric(key) {
    if (plotButtons.length && key === activeMetric) return;
    const canAnimate = plotButtons.length && !motionPreference.matches && typeof Element.prototype.animate === "function";
    const previousPositions = canAnimate
      ? new Map(plotButtons.map((point) => [point, point.getBoundingClientRect()]))
      : null;
    for (const point of plotButtons) {
      point.getAnimations?.().forEach((animation) => animation.cancel());
    }
    activeMetric = key;
    const metric = benchmarkMetrics[key];
    const count = hardwareRuns.filter((run) => run[key] !== undefined).length;
    metricTitle.textContent = metric.label + " (" + metric.unit + ")";
    metricCount.textContent = count + " of " + hardwareRuns.length + " runs plotted";
    metricNote.textContent = metric.note;
    for (const button of metricButtons) {
      button.setAttribute("aria-pressed", String(button.dataset.metric === key));
    }
    updatePlot();
    showRun(activeRun);
    if (previousPositions) animatePlot(previousPositions);
  }

  const conditionCounts = new Map();
  for (const run of hardwareRuns) conditionCounts.set(run.condition, (conditionCounts.get(run.condition) ?? 0) + 1);
  for (const group of benchmarkGroups) {
    const options = document.createElement("optgroup");
    options.label = group.label;
    for (const run of hardwareRuns.filter((entry) => entry.group === group.id)) {
      const option = document.createElement("option");
      option.value = run.id;
      option.textContent = conditionCounts.get(run.condition) > 1 ? run.condition + " · " + run.id : run.condition;
      options.append(option);
    }
    runPicker.append(options);
    mobileRunPicker.append(options.cloneNode(true));
  }

  workbench.querySelector(".metric-controls").addEventListener("click", (event) => {
    const button = event.target.closest("[data-metric]");
    if (button) switchMetric(button.dataset.metric);
  });

  function viewRun(id) {
    if (activeRun.id === id) return;
    showRun(runsById.get(id));
    if (motionPreference.matches) return;
    readoutAnimation?.cancel();
    readoutAnimation = runValue.animate?.([
      { opacity: .55, translate: "0 4px" },
      { opacity: 1, translate: "0 0" },
    ], { duration: 200, easing: "ease-out" });
  }

  function stepRun(offset, from) {
    const index = plotButtons.indexOf(from);
    const start = index < 0 && offset < 0 ? 0 : index;
    const target = plotButtons[(start + offset + plotButtons.length) % plotButtons.length];
    viewRun(target.dataset.run);
    return target;
  }

  for (const picker of [runPicker, mobileRunPicker]) {
    picker.addEventListener("change", () => viewRun(picker.value));
  }
  workbench.querySelector("[data-previous-run]").addEventListener("click", () => stepRun(-1, pointsByRun.get(activeRun.id).point));
  workbench.querySelector("[data-next-run]").addEventListener("click", () => stepRun(1, pointsByRun.get(activeRun.id).point));
  benchmarkPlot.addEventListener("click", (event) => {
    const point = event.target.closest("[data-run]");
    if (point) viewRun(point.dataset.run);
  });
  benchmarkPlot.addEventListener("keydown", (event) => {
    const offsets = { ArrowLeft: -1, ArrowUp: -1, ArrowRight: 1, ArrowDown: 1 };
    const offset = offsets[event.key];
    if (offset === undefined || !plotButtons.includes(event.target)) return;
    event.preventDefault();
    stepRun(offset, event.target).focus();
  });

  switchMetric(activeMetric);
  workbench.hidden = false;
  document.querySelector(".benchmark-jump").hidden = false;
  motionPreference.addEventListener("change", () => {
    if (motionPreference.matches) {
      readoutAnimation?.cancel();
      for (const point of plotButtons) {
        point.getAnimations?.().forEach((animation) => animation.cancel());
      }
    }
  });
}
