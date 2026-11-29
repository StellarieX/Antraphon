"use strict";

const scanVerdicts = {
  no_detectable_anomaly: "No detectable anomaly",
  anomaly_detected: "Anomaly detected",
  anomaly_suspected: "Anomaly suspected",
  inconclusive: "Inconclusive",
};
const { lengthCm: pipeLengthCm, stepCm, nearEndCm, farEndStartCm, soundSpeedMps, traces } = reflectogramDemo;
const typicalPeak = Math.max(...traces.obstruction.ratios);
const amplitudeAxes = Object.fromEntries(Object.entries(traces).map(([key, { ratios }]) => {
  const peak = Math.max(typicalPeak, ...ratios);
  const interval = [2, 5, 10, 20].find((step) => step >= peak / 4) ?? Math.ceil(peak / 4);
  const divisions = Math.ceil(peak / interval);
  const maximum = divisions * interval;
  const ticks = [0, 1, ...Array.from({ length: divisions }, (_, index) => (index + 1) * interval)];
  return [key, { maximum, ticks }];
}));

const signalCanvas = document.querySelector("#signal-chart");
const signalContext = signalCanvas.getContext("2d");
const signalAxisRange = document.querySelector("[data-signal-axis-range]");
const mobileScanResult = document.querySelector("[data-mobile-scan-result]");
const mobileScanVerdict = document.querySelector("[data-mobile-scan-verdict]");
const mobileScanSweeps = document.querySelector("[data-mobile-scan-sweeps]");
const scanControls = document.querySelector("[data-scan-controls]");
const scanButtons = scanControls.querySelectorAll("[data-scan]");
const readingValue = document.querySelector("[data-reading-value]");
const readingStatus = document.querySelector("[data-reading-status]");
const readingDetail = document.querySelector("[data-reading-detail]");
const signalDescription = document.querySelector("#signal-description");
const signalKey = document.querySelector(".signal-key");
const signalOrigin = document.querySelector("[data-signal-origin]");
const scanPanel = document.querySelector(".signal-demo");
const replayButton = document.querySelector("[data-replay-sweep]");
const pipePeak = document.querySelector("[data-pipe-peak]");
const pipeSweep = document.querySelector(".pipe-sweep");
const pipeProfile = document.querySelector("[data-pipe-profile]");
const signalMetrics = document.querySelector("[data-signal-metrics]");
const sweepCheck = document.querySelector("[data-sweep-check]");
const sweepResults = document.querySelector("[data-sweep-results]");
const keptSweepsValue = document.querySelector("[data-sweeps-kept]");
const interiorPeakValue = document.querySelector("[data-interior-peak]");
const extraMetric = document.querySelector("[data-echo-extra]");
const extraMetricLabel = document.querySelector("[data-echo-extra-label]");
const extraMetricValue = document.querySelector("[data-echo-extra-value]");
const sweepDuration = 660;
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
const signalGrid = document.createElement("canvas");
let selectedTrace = traces.obstruction;
let selectedAxis = amplitudeAxes.obstruction;
let chart;
let cachedTrace;
let sweepFrame;
let sweepTrail;
let firstSweepObserver;

function drawSignalGrid() {
  const ctx = signalGrid.getContext("2d");
  const { width, height, left, right, top, bottom, position, level, scale } = chart;
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, width, height);

  // Shaded ends fall outside the interior search window of the teaching example.
  ctx.fillStyle = "#1b211a";
  ctx.fillRect(left, top, right - left, bottom - top);
  ctx.fillStyle = "#2a3227";
  ctx.fillRect(left, top, position(nearEndCm) - left, bottom - top);
  ctx.fillRect(position(farEndStartCm), top, right - position(farEndStartCm), bottom - top);

  ctx.font = width < 430 ? "12px Cascadia Mono, Consolas, monospace" : "11px Cascadia Mono, Consolas, monospace";
  ctx.lineWidth = 1;
  ctx.strokeStyle = "#3b4438";
  ctx.fillStyle = "#b0b9ab";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const amplitude of selectedAxis.ticks) {
    const y = level(amplitude);
    if (amplitude !== 1) {
      ctx.beginPath();
      ctx.moveTo(left, y);
      ctx.lineTo(right, y);
      ctx.stroke();
    }
    if (amplitude !== 1 || bottom - y >= 14) {
      ctx.fillText(amplitude === 0 ? "0" : amplitude + "×", left - 6, y);
    }
  }

  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let tick = 0; tick <= pipeLengthCm; tick += 10) {
    const x = position(tick);
    ctx.beginPath();
    ctx.moveTo(x, top);
    ctx.lineTo(x, bottom);
    ctx.stroke();
    ctx.fillText(String(tick), x, bottom + 7);
  }
  ctx.fillText("DISTANCE FROM SENSOR (cm)", (left + right) / 2, bottom + 23);

  ctx.beginPath();
  ctx.strokeStyle = "#a6ae9e";
  ctx.setLineDash([4, 5]);
  ctx.moveTo(left, level(1));
  ctx.lineTo(right, level(1));
  ctx.stroke();
  ctx.setLineDash([]);
}

function cacheSignalTrace() {
  const { left, right, bottom, position, level } = chart;
  const { ratios, locationCm, status } = selectedTrace;
  const stroke = status === "inconclusive" ? "#f4ca90" : "#d5f79a";
  const trace = new Path2D();
  trace.moveTo(left, level(ratios[0]));
  for (let index = 1; index < ratios.length; index += 1) {
    trace.lineTo(position(index * stepCm), level(ratios[index]));
  }

  const area = new Path2D(trace);
  area.lineTo(right, bottom);
  area.lineTo(left, bottom);
  area.closePath();
  let peak = null;
  if (locationCm !== null) {
    const lowerSample = Math.max(0, Math.min(ratios.length - 1, Math.floor(locationCm / stepCm)));
    const upperSample = Math.min(lowerSample + 1, ratios.length - 1);
    const fraction = locationCm / stepCm - lowerSample;
    const amplitude = ratios[lowerSample] + fraction * (ratios[upperSample] - ratios[lowerSample]);
    peak = { x: position(locationCm), y: level(amplitude), label: locationCm.toFixed(1) + " cm" };
  }
  cachedTrace = { trace, area, peak, stroke };
}

function resizeSignal() {
  const width = signalCanvas.clientWidth;
  const height = signalCanvas.clientHeight;
  if (width === 0 || height === 0) return;
  const displayScale = signalCanvas.getBoundingClientRect().width / width;
  const scale = Math.min(window.devicePixelRatio || 1, 2) * displayScale;
  const pixelWidth = Math.round(width * scale);
  const pixelHeight = Math.round(height * scale);
  if (chart?.width === width && chart.height === height && chart.scale === scale) return;

  signalGrid.width = signalCanvas.width = pixelWidth;
  signalGrid.height = signalCanvas.height = pixelHeight;
  const left = 32;
  const right = width - 12;
  const top = 14;
  const bottom = height - 45;
  chart = {
    width, height, scale, left, right, top, bottom,
    position: (distance) => left + distance / pipeLengthCm * (right - left),
    level: (amplitude) => bottom - amplitude / selectedAxis.maximum * (bottom - top),
  };
  drawSignalGrid();
  cacheSignalTrace();
  if (!sweepFrame) drawSignal();
}

function drawSignal(reveal = 1) {
  if (!chart) return;
  const ctx = signalContext;
  const { scale, left, right, top, bottom } = chart;
  const { trace, area, peak, stroke } = cachedTrace;
  const edge = left + (right - left) * reveal;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, signalCanvas.width, signalCanvas.height);
  ctx.drawImage(signalGrid, 0, 0);
  ctx.setTransform(scale, 0, 0, scale, 0, 0);

  ctx.save();
  if (reveal < 1) {
    ctx.beginPath();
    ctx.rect(left, top, edge - left, bottom - top + 1);
    ctx.clip();
  }
  ctx.fillStyle = stroke;
  ctx.globalAlpha = .11;
  ctx.fill(area);
  ctx.globalAlpha = 1;
  ctx.strokeStyle = stroke;
  ctx.lineWidth = 1.7;
  ctx.lineJoin = "round";
  ctx.stroke(trace);
  ctx.restore();

  if (reveal < 1) {
    ctx.fillStyle = stroke + "7a";
    ctx.fillRect(edge, top, 1, bottom - top);
  }
  if (peak && peak.x <= edge) {
    const { x, y, label } = peak;
    ctx.beginPath();
    ctx.strokeStyle = "#a7bd82";
    ctx.lineWidth = 1;
    ctx.moveTo(x, y + 5);
    ctx.lineTo(x, bottom);
    ctx.stroke();
    ctx.beginPath();
    ctx.fillStyle = stroke;
    ctx.arc(x, y, 3.5, 0, 2 * Math.PI);
    ctx.fill();
    ctx.font = "11px Cascadia Mono, Consolas, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const tagWidth = ctx.measureText(label).width + 14;
    const tagX = Math.max(left + tagWidth / 2, Math.min(right - tagWidth / 2, x));
    const tagY = Math.max(top + 10, y - 16);
    ctx.fillStyle = "#2d3b26";
    ctx.fillRect(tagX - tagWidth / 2, tagY - 9, tagWidth, 18);
    ctx.fillStyle = stroke;
    ctx.fillText(label, tagX, tagY);
  }
}

function finishSweep() {
  window.cancelAnimationFrame(sweepFrame);
  sweepFrame = undefined;
  sweepTrail?.cancel();
  delete replayButton.dataset.running;
  drawSignal();
}

function animateSignal() {
  firstSweepObserver?.disconnect();
  if (reduceMotion.matches || document.hidden) {
    finishSweep();
    return;
  }
  window.cancelAnimationFrame(sweepFrame);
  sweepTrail?.cancel();
  sweepTrail = pipeSweep.animate?.([
    { opacity: .8, transform: "scaleX(0)" },
    { opacity: 0, transform: "scaleX(1)" },
  ], { duration: sweepDuration, easing: "cubic-bezier(.2,.72,.25,1)" });
  replayButton.dataset.running = "";
  const startedAt = performance.now();
  drawSignal(0);
  function drawFrame(now) {
    const progress = Math.max(0, (now - startedAt) / sweepDuration);
    if (progress >= 1) {
      finishSweep();
      return;
    }
    drawSignal(1 - (1 - progress) ** 2);
    sweepFrame = window.requestAnimationFrame(drawFrame);
  }
  sweepFrame = window.requestAnimationFrame(drawFrame);
}

function selectScan(key, play = true) {
  selectedTrace = traces[key];
  selectedAxis = amplitudeAxes[key];
  for (const button of scanButtons) {
    button.setAttribute("aria-pressed", String(button.dataset.scan === key));
  }
  const { locationCm, status, keptSweepIndices, totalSweeps, agreementFraction, interiorPeakRatio, clippingPercent } = selectedTrace;
  const keptSweeps = keptSweepIndices.length;
  const hasLocation = locationCm !== null;
  const clipped = status === "inconclusive";
  const peakLabel = interiorPeakRatio.toFixed(2) + "×";
  scanPanel.dataset.verdict = status;
  signalAxisRange.textContent = " · 0–" + selectedAxis.maximum + "×";
  readingValue.hidden = !hasLocation;
  pipePeak.hidden = !hasLocation;
  extraMetric.hidden = !(hasLocation || clipped);
  readingStatus.textContent = scanVerdicts[status];
  keptSweepsValue.textContent = keptSweeps + " of " + totalSweeps + " kept";
  mobileScanVerdict.textContent = scanVerdicts[status];
  const mobileLocation = hasLocation ? locationCm.toFixed(1) + "\u00a0cm · " : "";
  mobileScanSweeps.textContent = mobileLocation + keptSweeps + " of " + totalSweeps + " sweeps kept";
  sweepResults.replaceChildren(...Array.from({ length: totalSweeps }, (_, index) => {
    const result = document.createElement("li");
    const kept = keptSweepIndices.includes(index);
    result.dataset.kept = String(kept);
    result.setAttribute("aria-label", "Sweep " + (index + 1) + " " + (kept ? "kept" : "rejected"));
    const mark = document.createElement("span");
    mark.setAttribute("aria-hidden", "true");
    mark.textContent = (index + 1) + " " + (kept ? "✓" : "×");
    result.append(mark);
    return result;
  }));
  interiorPeakValue.textContent = peakLabel;

  if (hasLocation) {
    const locationLabel = locationCm.toFixed(1);
    readingValue.textContent = locationLabel;
    const unit = document.createElement("span");
    unit.textContent = " cm";
    readingValue.append(unit);
    const agreeingSweeps = Math.round(agreementFraction * keptSweeps);
    readingDetail.textContent = agreeingSweeps + " of " + keptSweeps + " aligned sweeps agreed on the peak. The model placed the obstruction at " + reflectogramDemo.obstructionInputCm + " cm.";
    signalDescription.textContent = "A peak at " + locationLabel + " centimeters reaches " + peakLabel + " the candidate threshold.";
    pipePeak.style.setProperty("--peak-position", 100 * locationCm / pipeLengthCm + "%");
    extraMetricLabel.textContent = "Calculated round-trip delay";
    const delayMs = 2 * (locationCm / 100) / soundSpeedMps * 1000;
    extraMetricValue.textContent = delayMs.toFixed(2) + " ms";
  } else if (clipped) {
    readingDetail.textContent = "The overloaded input produces a large peak at the sensor. The recording clipped, so the DSP withheld a location.";
    signalDescription.textContent = "A large near-end peak at the sensor dominates the graph. The capture failed the clipping and sweep quality checks.";
    extraMetricLabel.textContent = "Samples clipped";
    extraMetricValue.textContent = clippingPercent.toFixed(2) + "%";
  } else {
    readingDetail.textContent = "The empty-pipe control passed its quality checks. The interior trace stays below the candidate threshold.";
    signalDescription.textContent = "The interior trace remains below the candidate threshold from " + nearEndCm + " to " + farEndStartCm.toFixed(1) + " centimeters.";
  }
  if (chart) {
    drawSignalGrid();
    cacheSignalTrace();
  }
  if (play) animateSignal();
}

if (signalContext) {
  signalCanvas.hidden = false;
  signalKey.hidden = false;
  signalOrigin.hidden = false;
  scanControls.hidden = false;
  replayButton.hidden = false;
  signalMetrics.hidden = false;
  sweepCheck.hidden = false;
  mobileScanResult.hidden = false;
  pipeProfile.hidden = false;
  pipeProfile.style.setProperty("--near-margin", 100 * nearEndCm / pipeLengthCm + "%");
  pipeProfile.style.setProperty("--far-margin", 100 * farEndStartCm / pipeLengthCm + "%");
  replayButton.addEventListener("click", animateSignal);
  scanControls.addEventListener("click", (event) => {
    const button = event.target.closest("[data-scan]");
    if (button) selectScan(button.dataset.scan);
  });
  selectScan("obstruction", false);
  resizeSignal();
  if ("ResizeObserver" in window) {
    new ResizeObserver(resizeSignal).observe(signalCanvas);
  } else {
    window.addEventListener("resize", resizeSignal);
  }
  if ("IntersectionObserver" in window && !reduceMotion.matches) {
    firstSweepObserver = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) animateSignal();
    }, { threshold: .35 });
    firstSweepObserver.observe(signalCanvas);
  }
  reduceMotion.addEventListener("change", () => { if (reduceMotion.matches) finishSweep(); });
  document.addEventListener("visibilitychange", () => { if (document.hidden && sweepFrame) finishSweep(); });
}

const siteHeader = document.querySelector(".site-header");
const navigationSections = Array.from(document.querySelectorAll(".site-nav a"), (link) => [
  link, document.querySelector(link.hash),
]);
let headerHeight;
let activeNavLink;
let navigationFrame;

function updateNavigation() {
  navigationFrame = undefined;
  const readingLine = headerHeight + Math.min(128, window.innerHeight * .2);
  let current;
  for (const [link, section] of navigationSections) {
    if (section.getBoundingClientRect().top <= readingLine) current = link;
  }
  if (window.scrollY > 0 && window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2) {
    current = navigationSections.at(-1)[0];
  }
  if (current === activeNavLink) return;
  activeNavLink?.removeAttribute("aria-current");
  current?.setAttribute("aria-current", "location");
  activeNavLink = current;
}

function alignNavigation() {
  const styles = getComputedStyle(siteHeader);
  const layoutHeight = siteHeader.offsetHeight;
  const stickyInset = styles.position === "sticky"
    ? Math.max(0, layoutHeight + Math.min(0, Number.parseFloat(styles.top) || 0))
    : 0;
  headerHeight = stickyInset * siteHeader.getBoundingClientRect().height / layoutHeight;
  document.documentElement.style.setProperty("--site-header-height", stickyInset + "px");
  updateNavigation();
}

alignNavigation();
window.addEventListener("scroll", () => {
  if (!navigationFrame) navigationFrame = window.requestAnimationFrame(updateNavigation);
}, { passive: true });
window.addEventListener("resize", alignNavigation);
if ("ResizeObserver" in window) new ResizeObserver(alignNavigation).observe(siteHeader);

const terminal = document.querySelector(".terminal");
const installControls = terminal.querySelector("[data-install-controls]");
const installButtons = installControls.querySelectorAll("[data-install]");
const snippets = terminal.querySelectorAll("[data-snippet]");
const copyButton = terminal.querySelector("[data-copy]");
const copyStatus = terminal.querySelector("[data-copy-status]");
let activeSnippet;
let copyFeedbackTimer;

function selectInstall(key) {
  for (const button of installButtons) {
    button.setAttribute("aria-pressed", String(button.dataset.install === key));
  }
  for (const snippet of snippets) {
    snippet.hidden = snippet.dataset.snippet !== key;
    if (!snippet.hidden) activeSnippet = snippet;
  }
  window.clearTimeout(copyFeedbackTimer);
  copyButton.textContent = "Copy";
  copyStatus.textContent = "";
}

function copyWithSelection(text) {
  const previousFocus = document.activeElement;
  const field = document.createElement("textarea");
  field.className = "visually-hidden";
  field.value = text;
  field.setAttribute("readonly", "");
  document.body.append(field);
  field.select();
  try {
    return document.execCommand("copy");
  } finally {
    field.remove();
    previousFocus?.focus({ preventScroll: true });
  }
}

async function copyCommands() {
  const text = activeSnippet.querySelector("code").textContent;
  let copied = false;
  try {
    if (!navigator.clipboard?.writeText) throw new Error("Clipboard API unavailable");
    await navigator.clipboard.writeText(text);
    copied = true;
  } catch {
    try {
      copied = copyWithSelection(text);
    } catch {
      copied = false;
    }
  }

  if (copied) {
    copyButton.textContent = "Copied";
    copyStatus.textContent = "Setup commands copied to the clipboard.";
  } else {
    copyButton.textContent = "Select text";
    copyStatus.textContent = "Clipboard unavailable. Select and copy the commands manually.";
    activeSnippet.querySelector("pre").focus();
  }
  window.clearTimeout(copyFeedbackTimer);
  copyFeedbackTimer = window.setTimeout(() => { copyButton.textContent = "Copy"; }, 2300);
}

terminal.classList.add("is-interactive");
installControls.hidden = false;
copyButton.hidden = false;
selectInstall("posix");
installControls.addEventListener("click", (event) => {
  const button = event.target.closest("[data-install]");
  if (button) selectInstall(button.dataset.install);
});
copyButton.addEventListener("click", copyCommands);
