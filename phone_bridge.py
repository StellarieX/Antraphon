"""ANTRAPHON iPhone / Mobile Browser Full-Duplex HTTPS Companion Server.

Enables using an iPhone's own speaker AND microphone directly via iOS Safari Web Audio
(ScriptProcessorNode), streaming raw float32 PCM over local Wi-Fi to the deterministic
ANTRAPHON DSP pipeline running on macOS/Windows.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import replace
from ipaddress import IPv4Address
import json
import secrets
import ssl
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from antraphon.bridge_tls import ensure_self_signed_cert, write_private_file
from antraphon.calibration import (
    attach_cap_calibration,
    build_open_calibration,
    load_active_calibration,
    validate_calibration_compatibility,
)
from antraphon.config import AudioDeviceConfig, DetectionConfig, ExcitationConfig, InspectionPosition, PipeGeometry
from antraphon.detection import analyze_scan
from antraphon.diagnostics import build_ai_measurement_packet, run_multimodal_diagnostics
from antraphon.dsp import crop_around_direct, deconvolve_sweep, process_sweep_segments
from antraphon.excitation import (
    band_advisory,
    build_playback_schedule,
    generate_excitation,
    segment_continuous_recording,
)
from antraphon.plots import generate_all_scan_plots
from antraphon.storage import create_scan_id, save_scan_artifacts

APP_ROOT = Path(__file__).resolve().parent
RUNS_DIR = APP_ROOT / "runs"
ASSETS_LOGO = APP_ROOT / "assets" / "ANTRAPHON_Logo.png"
_BRIDGE_WORK_LOCK = threading.Lock()


def _logo_data_uri() -> str:
    if not ASSETS_LOGO.is_file():
        return ""
    b64 = base64.b64encode(ASSETS_LOGO.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _make_phone_audio_config(sample_rate_hz: int, track_settings: dict[str, Any]) -> AudioDeviceConfig:
    ec = track_settings.get("echoCancellation", "unknown")
    ns = track_settings.get("noiseSuppression", "unknown")
    agc = track_settings.get("autoGainControl", "unknown")
    return AudioDeviceConfig(
        input_id=None,
        output_id=None,
        input_name="iPhone Browser Microphone (WebAudio)",
        output_name="iPhone Browser Speaker (WebAudio)",
        host_api_name="WebAudio-Safari",
        sample_rate_hz=int(sample_rate_hz),
        input_channels=1,
        output_channels=1,
        selected_input_channel=0,
        selected_output_channel=0,
        audio_mode=f"webaudio_ec={ec}_ns={ns}_agc={agc}",
        dtype="float32",
        gain_note="iphone_hardware_volume",
    )


def _build_phone_html() -> str:
    logo_uri = _logo_data_uri()
    logo_img = (
        f'<img src="{logo_uri}" alt="ANTRAPHON" class="logo" />'
        if logo_uri
        else '<span class="logo-text">ANTRAPHON</span>'
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1" />
<title>ANTRAPHON — Phone Sensor</title>
<style>
  :root {{
    --bg: #F7F7F5;
    --card: #FFFFFF;
    --border: #E4E4E0;
    --ink: #111111;
    --muted: #57534E;
    --ready: #0F766E;
    --alert: #B91C1C;
    --warn: #B45309;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", sans-serif;
    padding: 14px;
    max-width: 680px;
    margin-inline: auto;
  }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
    margin-bottom: 14px;
  }}
  .masthead {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }}
  .logo {{ height: 34px; width: auto; display: block; }}
  .logo-text {{ font-weight: 700; letter-spacing: 0.12em; font-size: 1.1rem; }}
  .pill {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.72rem;
    color: var(--muted);
    text-align: right;
  }}
  .row {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-bottom: 10px;
  }}
  label {{
    display: block;
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
    margin-bottom: 4px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  input {{
    width: 100%;
    padding: 10px 11px;
    border: 1px solid #D4D4CE;
    border-radius: 7px;
    font-size: 1rem;
    background: #FFFFFF;
    color: var(--ink);
  }}
  button {{
    width: 100%;
    padding: 13px 14px;
    border-radius: 8px;
    border: 1px solid #D4D4CE;
    background: #FFFFFF;
    color: var(--ink);
    font-size: 0.96rem;
    font-weight: 600;
    cursor: pointer;
    margin-top: 8px;
    -webkit-tap-highlight-color: transparent;
  }}
  button.primary {{
    background: var(--ink);
    color: #FFFFFF;
    border-color: var(--ink);
  }}
  button.subtle {{
    font-size: 0.84rem;
    padding: 9px 12px;
    color: var(--muted);
  }}
  button:disabled {{ opacity: 0.4; cursor: not-allowed; }}
  .status {{
    font-size: 0.85rem;
    padding: 10px 12px;
    border-radius: 8px;
    background: #FAFAF8;
    border: 1px solid var(--border);
    margin-top: 10px;
    line-height: 1.45;
  }}
  .dot {{
    display: inline-block;
    width: 8px; height: 8px;
    border-radius: 50%;
    margin-right: 7px;
    background: #A1A1AA;
  }}
  .dot.ok {{ background: var(--ready); }}
  .dot.err {{ background: var(--alert); }}
  .dot.busy {{ background: var(--warn); }}
  .result-banner {{
    border-left: 4px solid var(--ink);
    padding: 12px 14px;
    background: #FAFAF8;
    border-radius: 8px;
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 12px;
  }}
  .result-banner.detected {{ border-left-color: var(--alert); }}
  .result-banner.clear {{ border-left-color: var(--ready); }}
  .result-banner.inconclusive {{ border-left-color: var(--warn); }}
  .big-val {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 1.45rem;
    font-weight: 700;
  }}
  .metrics {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 8px;
    margin-bottom: 12px;
  }}
  .metric {{
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 9px 10px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.85rem;
  }}
  .metric span {{
    display: block;
    font-size: 0.68rem;
    color: var(--muted);
    text-transform: uppercase;
    margin-bottom: 2px;
  }}
  img.plot {{
    width: 100%;
    border-radius: 6px;
    border: 1px solid var(--border);
    margin-top: 8px;
    display: block;
  }}
  details summary {{
    font-size: 0.85rem;
    font-weight: 600;
    color: var(--muted);
    cursor: pointer;
    padding: 4px 0;
  }}
  .warn-list {{
    font-size: 0.8rem;
    color: var(--muted);
    padding-left: 18px;
    margin: 8px 0 0 0;
  }}
</style>
</head>
<body>

<div class="card masthead">
  {logo_img}
  <div class="pill">
    <strong>iPhone Full-Duplex Sensor</strong><br />
    <span id="audioMeta">Tap any button to enable mic + speaker</span>
  </div>
</div>

<div class="card">
  <div class="row">
    <div>
      <label for="lengthCm">Pipe Length (cm)</label>
      <input id="lengthCm" type="number" step="1" value="50" min="15" max="1000" />
    </div>
    <div>
      <label for="diameterMm">Inner Diameter (mm)</label>
      <input id="diameterMm" type="number" step="1" value="25" min="5" max="300" />
    </div>
  </div>

  <button id="btnCal" onclick="runCapture('calibrate')">1. Calibrate Empty Pipe (Fast 2s)</button>
  <button id="btnScan" class="primary" onclick="runCapture('scan')" disabled>2. Scan Pipe (Fast 2s)</button>
  <button id="btnCouple" class="subtle" onclick="runCapture('coupling-check')">Check Coupling Quality (1s SNR &amp; Peak)</button>

  <div class="status" id="statusBox">
    <span class="dot" id="statusDot"></span>
    <span id="statusText">Rest iPhone &amp; open 25 mm pipe on a flat desk (~5 mm gap, 50–70% volume), then tap <strong>1. Calibrate Empty Pipe</strong>.</span>
  </div>

  <details style="margin-top: 12px;">
    <summary>Advanced Settings &amp; Rigid Cap Anchor</summary>
    <div class="row" style="margin-top: 10px;">
      <div>
        <label for="tempC">Room Temp (°C)</label>
        <input id="tempC" type="number" step="0.5" value="25" />
      </div>
      <div>
        <label for="standoffCm">Standoff S (cm)</label>
        <input id="standoffCm" type="number" step="1" value="0" />
      </div>
    </div>
    <div class="row">
      <div>
        <label for="fStart">Sweep Start (Hz)</label>
        <input id="fStart" type="number" step="100" value="1000" />
      </div>
      <div>
        <label for="fEnd">Sweep End (Hz)</label>
        <input id="fEnd" type="number" step="100" value="4800" />
      </div>
    </div>
    <div class="row">
      <div>
        <label for="reps">Repetitions</label>
        <input id="reps" type="number" step="1" value="5" min="3" max="9" />
      </div>
      <div>
        <label for="ampDbfs">Level (dBFS)</label>
        <input id="ampDbfs" type="number" step="1" value="-10" min="-24" max="-4" />
      </div>
    </div>
    <div class="row">
      <div>
        <label for="inspectionId">Inspection ID (optional)</label>
        <input id="inspectionId" type="text" maxlength="80" placeholder="Same ID for both pipe ends" />
      </div>
      <div>
        <label for="pipeEnd">Pipe End (A or B)</label>
        <input id="pipeEnd" type="text" maxlength="1" />
      </div>
    </div>
    <button id="btnCap" class="subtle" onclick="runCapture('calibrate-cap')" disabled>Attach Far-End Rigid Cap Anchor (recommended)</button>
    <button id="btnPing" class="subtle" onclick="playTestTone()">Play 1s Speaker Check Tone</button>
  </details>
</div>

<div class="card" id="resultCard" style="display:none;">
  <div class="result-banner" id="resBanner">
    <div>
      <div style="font-size:0.72rem;font-family:ui-monospace,monospace;color:#71717A;" id="resKicker"></div>
      <div style="font-size:1.1rem;font-weight:650;" id="resTitle"></div>
    </div>
    <div class="big-val" id="resVal"></div>
  </div>
  <div class="metrics">
    <div class="metric"><span>Occlusion</span><strong id="mOcc">—</strong></div>
    <div class="metric"><span>Spread</span><strong id="mSpread">—</strong></div>
    <div class="metric"><span>Cancellation</span><strong id="mCancel">—</strong></div>
    <div class="metric"><span>Sweeps Kept</span><strong id="mSweeps">—</strong></div>
  </div>
  <div id="resSummary" style="font-size:0.88rem;line-height:1.45;margin-bottom:8px;"></div>
  <img id="imgSchematic" class="plot" alt="Pipe schematic" />
  <img id="imgSheet" class="plot" alt="Acoustic diagnostic sheet" />
  <ul class="warn-list" id="warnList"></ul>
</div>

<script>
let audioCtx = null;
let micStream = null;
let micSettings = {{}};
let calibrated = false;

function setStatus(kind, message) {{
  document.getElementById('statusDot').className = 'dot ' + kind;
  document.getElementById('statusText').textContent = message;
}}

function setBusy(busy) {{
  document.getElementById('btnCal').disabled = busy;
  document.getElementById('btnScan').disabled = busy || !calibrated;
  document.getElementById('btnCap').disabled = busy || !calibrated;
  document.getElementById('btnCouple').disabled = busy;
  document.getElementById('btnPing').disabled = busy;
}}

async function ensureAudio() {{
  if (!micStream) {{
    micStream = await navigator.mediaDevices.getUserMedia({{
      audio: {{
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
        channelCount: 1,
      }},
      video: false,
    }});
    const track = micStream.getAudioTracks()[0];
    micSettings = track.getSettings ? track.getSettings() : {{}};
  }}
  if (!audioCtx) {{
    const AudioContextCls = window.AudioContext || window.webkitAudioContext;
    audioCtx = new AudioContextCls();
  }}
  // iOS Safari often suspends AudioContext right after getUserMedia activates the mic session
  if (audioCtx.state !== 'running') {{
    await audioCtx.resume();
  }}
  document.getElementById('audioMeta').textContent =
    `fs=${{Math.round(audioCtx.sampleRate)}} Hz · EC=${{micSettings.echoCancellation}} · AGC=${{micSettings.autoGainControl}}`;
  return audioCtx;
}}

async function playTestTone() {{
  try {{
    const ctx = await ensureAudio();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.frequency.value = 1800;
    gain.gain.value = 0.25;
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.8);
    setStatus('ok', 'Played 1.8 kHz check tone — hold whichever iPhone speaker played right next to the open pipe entrance.');
  }} catch (err) {{
    setStatus('err', 'Audio check failed: ' + err.message);
  }}
}}

async function captureFullDuplex(playbackFloat32, sampleRate) {{
  const ctx = await ensureAudio();
  if (ctx.state !== 'running') {{
    await ctx.resume();
  }}
  const chunks = [];
  let totalFrames = 0;
  let peakAbs = 0;
  let recording = true;
  let sourceNode = null;
  let sp = null;
  let tinyGain = null;
  let player = null;

  try {{
    sourceNode = ctx.createMediaStreamSource(micStream);
    // Use ScriptProcessorNode directly: iOS Safari's Blob AudioWorklet often delivers all-zero input frames
    sp = ctx.createScriptProcessor(4096, 1, 1);
    sp.onaudioprocess = (ev) => {{
      if (!recording) return;
      const ch0 = ev.inputBuffer.getChannelData(0);
      const copy = new Float32Array(ch0.length);
      for (let i = 0; i < ch0.length; i++) {{
        const v = ch0[i];
        copy[i] = v;
        const a = Math.abs(v);
        if (a > peakAbs) peakAbs = a;
      }}
      chunks.push(copy);
      totalFrames += copy.length;
    }};
    sourceNode.connect(sp);
    // Tiny non-zero gain (-100 dB, inaudible) prevents WebKit from pruning a 0-gain sink branch
    tinyGain = ctx.createGain();
    tinyGain.gain.value = 1e-5;
    sp.connect(tinyGain);
    tinyGain.connect(ctx.destination);

    const playBuf = ctx.createBuffer(1, playbackFloat32.length, sampleRate);
    playBuf.copyToChannel(playbackFloat32, 0);
    player = ctx.createBufferSource();
    player.buffer = playBuf;
    player.connect(ctx.destination);

    const durationMs = (playbackFloat32.length / sampleRate) * 1000;
    const deadlineMs = performance.now() + durationMs + 900;
    player.start(ctx.currentTime + 0.06);

    while (totalFrames < playbackFloat32.length && performance.now() < deadlineMs) {{
      await new Promise((resolve) => setTimeout(resolve, 30));
    }}
    await new Promise((resolve) => setTimeout(resolve, 80));
  }} finally {{
    recording = false;
    try {{ if (sp) sp.onaudioprocess = null; }} catch (_) {{}}
    try {{ if (player) player.stop(); }} catch (_) {{}}
    try {{ if (player) player.disconnect(); }} catch (_) {{}}
    try {{ if (sourceNode) sourceNode.disconnect(); }} catch (_) {{}}
    try {{ if (sp) sp.disconnect(); }} catch (_) {{}}
    try {{ if (tinyGain) tinyGain.disconnect(); }} catch (_) {{}}
  }}

  const merged = new Float32Array(totalFrames);
  let offset = 0;
  for (const c of chunks) {{
    merged.set(c, offset);
    offset += c.length;
  }}
  return {{ pcm: merged, peakAbs }};
}}

async function runCapture(action) {{
  setBusy(true);
  try {{
    if (action === 'scan') document.getElementById('resultCard').style.display = 'none';
    if (!pairingToken) throw new Error('Open the current pairing QR code on the desktop.');
    const ctx = await ensureAudio();
    const fs = Math.round(ctx.sampleRate);
    const repsVal = action === 'coupling-check' ? '1' : document.getElementById('reps').value;
    const params = new URLSearchParams({{
      fs: String(fs),
      length_cm: document.getElementById('lengthCm').value,
      diameter_mm: document.getElementById('diameterMm').value,
      standoff_cm: document.getElementById('standoffCm').value,
      temp_c: document.getElementById('tempC').value,
      f_start: document.getElementById('fStart').value,
      f_end: document.getElementById('fEnd').value,
      repetitions: repsVal,
      amp_dbfs: document.getElementById('ampDbfs').value,
    }});

    if (action === 'scan') {{
      const inspectionId = document.getElementById('inspectionId').value.trim();
      const pipeEnd = document.getElementById('pipeEnd').value.trim().toUpperCase();
      if ((inspectionId || pipeEnd) && (!inspectionId || (pipeEnd !== 'A' && pipeEnd !== 'B'))) {{
        throw new Error('Enter an inspection ID and pipe end A or B to label this scan.');
      }}
      params.set('inspection_id', inspectionId);
      params.set('pipe_end', pipeEnd);
    }}

    setStatus('busy', 'Fetching sweep waveform at ' + fs + ' Hz...');
    const schedResp = await apiFetch('/api/schedule?' + params.toString());
    if (!schedResp.ok) throw new Error(await schedResp.text());
    const schedBuf = await schedResp.arrayBuffer();
    const playback = new Float32Array(schedBuf);

    if (action !== 'coupling-check') {{
      setStatus('busy', 'Hands off phone — starting sweep in 0.5s...');
      await new Promise(r => setTimeout(r, 550));
    }}
    setStatus('busy', 'Playing sweeps and recording with the iPhone microphone. Hold still.');
    const cap = await captureFullDuplex(playback, fs);

    setStatus('busy', `Captured ${{cap.pcm.length}} samples (mic peak: ${{cap.peakAbs.toFixed(4)}}). Analyzing...`);
    params.set('track_settings', JSON.stringify(micSettings));
    const resp = await apiFetch('/api/' + action + '?' + params.toString(), {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/octet-stream' }},
      body: cap.pcm.buffer,
    }});
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || 'Server processing failed');

    const reqFStart = Number(document.getElementById('fStart').value);
    const reqFEnd = Number(document.getElementById('fEnd').value);
    let clampedNote = '';
    const retBand = (data.excitation && Number.isFinite(data.excitation.f_start_hz) && Number.isFinite(data.excitation.f_end_hz))
      ? [Number(data.excitation.f_start_hz), Number(data.excitation.f_end_hz)]
      : ((data.measurement && Array.isArray(data.measurement.chirp_band_hz) && data.measurement.chirp_band_hz.length === 2)
          ? [Number(data.measurement.chirp_band_hz[0]), Number(data.measurement.chirp_band_hz[1])]
          : null);
    if (retBand && Number.isFinite(retBand[0]) && Number.isFinite(retBand[1])) {{
      if (Math.abs(retBand[0] - reqFStart) > 0.5 || Math.abs(retBand[1] - reqFEnd) > 0.5) {{
        document.getElementById('fStart').value = String(Math.round(retBand[0]));
        document.getElementById('fEnd').value = String(Math.round(retBand[1]));
        clampedNote = ` Band clamped to ${{Math.round(retBand[0])}}–${{Math.round(retBand[1])}} Hz for pipe diameter.`;
      }}
    }}

    if (action === 'coupling-check') {{
      const kind = data.good ? 'ok' : 'err';
      setStatus(kind, `Coupling ${{data.verdict}} · SNR: ${{data.direct_snr_db}} dB · Peak: ${{data.peak_abs}} · ${{data.advice}}`);
    }} else if (action === 'calibrate') {{
      calibrated = Boolean(data.valid);
      if (calibrated) {{
        setStatus('ok', `Empty-pipe baseline calibrated. Cancellation: ${{data.quality_metrics.median_cancellation_db}} dB · SNR: ${{data.quality_metrics.direct_snr_db}} dB. Ready to scan.${{clampedNote}}`);
      }} else {{
        setStatus('err', 'Calibration failed quality check: ' + (data.warnings || []).join('; '));
      }}
    }} else if (action === 'calibrate-cap') {{
      if (data.cap_valid) {{
        setStatus('ok', `Rigid cap locked at t_cap = ${{(data.t_cap_s * 1000).toFixed(2)}} ms. Remove cap and scan.`);
      }} else {{
        setStatus('err', 'Cap response weak: ' + (data.warnings || []).join('; '));
      }}
    }} else if (action === 'scan') {{
      await renderScanResult(data);
      setStatus('ok', `Scan complete! Mirrored live to desktop console.${{clampedNote}}`);
    }}
  }} catch (err) {{
    setStatus('err', 'Error: ' + err.message);
  }} finally {{
    setBusy(false);
  }}
}}

const pairingFragment = new URLSearchParams(location.hash.slice(1)).get('token');
const pairingToken = pairingFragment || sessionStorage.getItem('antraphon-pairing');
if (pairingFragment) {{
  sessionStorage.setItem('antraphon-pairing', pairingFragment);
  history.replaceState(null, '', location.pathname + location.search);
}}

function apiFetch(url, options = {{}}) {{
  const headers = new Headers(options.headers);
  if (pairingToken) headers.set('Authorization', 'Bearer ' + pairingToken);
  return fetch(url, {{...options, headers, cache: 'no-store'}});
}}

async function showScanPlot(elementId, scanId, filename) {{
  const response = await apiFetch('/api/plot/' + encodeURIComponent(scanId) + '/' + filename);
  if (!response.ok) throw new Error('Scan plot unavailable.');
  const img = document.getElementById(elementId);
  if (img.src.startsWith('blob:')) URL.revokeObjectURL(img.src);
  img.src = URL.createObjectURL(await response.blob());
}}

async function renderScanResult(data) {{
  const m = data.measurement;
  const d = data.diagnostics;
  const card = document.getElementById('resultCard');
  card.style.display = 'block';

  const banner = document.getElementById('resBanner');
  const shadow = m.far_end_shadowing_ratio;
  const occText = m.occlusion_severity || '';
  const hasFarCand = (m.candidate_peaks || []).some(c => c.region === 'far_end_region');
  const boundaryStatus = ['anomaly_suspected', 'no_detectable_anomaly'].includes(m.dsp_status);
  const nearAdvisory = boundaryStatus && occText.startsWith('Near-End');
  const farAdvisory = boundaryStatus && !nearAdvisory && ((shadow !== null && shadow >= 0.20) || hasFarCand || occText.startsWith('Far-End'));
  let cls = 'inconclusive', title = 'Inconclusive Scan', val = 'RETRY';
  if (m.dsp_status === 'anomaly_detected' && m.estimated_location_cm !== null) {{
    cls = 'detected';
    title = 'Obstruction Detected';
    val = m.estimated_location_cm.toFixed(1) + ' cm';
  }} else if (nearAdvisory) {{
    cls = 'inconclusive';
    title = 'Near-End Dead-Zone Activity';
    val = 'CHECK NEAR END';
  }} else if (farAdvisory) {{
    cls = 'inconclusive';
    title = 'No Internal Peak — Far-End Attenuation';
    val = 'CHECK FAR END';
  }} else if (m.dsp_status === 'anomaly_suspected') {{
    title = 'Possible Boundary Change';
    val = 'CHECK PIPE ENDS';
  }} else if (m.dsp_status === 'no_detectable_anomaly') {{
    cls = 'clear';
    title = 'No Detectable Anomaly';
    val = 'CLEAR';
  }}
  banner.className = 'result-banner ' + cls;
  document.getElementById('resKicker').textContent = m.scan_id + ' · ' + (m.quality_metrics.range_origin_mode || '');
  document.getElementById('resTitle').textContent = title;
  document.getElementById('resVal').textContent = val;

  document.getElementById('mOcc').textContent = m.occlusion_severity || '—';
  document.getElementById('mSpread').textContent = m.repeatability_spread_cm !== null ? m.repeatability_spread_cm + ' cm' : '—';
  document.getElementById('mCancel').textContent = (m.quality_metrics.direct_cancellation_db ?? '—') + ' dB';
  document.getElementById('mSweeps').textContent = (m.quality_metrics.kept_sweeps ?? '?') + ' / ' + (m.quality_metrics.total_sweeps ?? '?');
  document.getElementById('resSummary').textContent = d.summary || '';

  await Promise.all([
    showScanPlot('imgSchematic', m.scan_id, 'pipe_schematic.png'),
    showScanPlot('imgSheet', m.scan_id, 'diagnostic_sheet.png'),
  ]);

  const ul = document.getElementById('warnList');
  ul.innerHTML = '';
  for (const w of (m.warnings || [])) {{
    const li = document.createElement('li');
    li.textContent = w;
    ul.appendChild(li);
  }}
}}

// Check if a phone calibration is already active on load
apiFetch('/api/status').then(r => {{
  if (!r.ok) throw new Error('Open the current pairing QR code on the desktop.');
  return r.json();
}}).then(st => {{
  if (st.calibrated) {{
    calibrated = true;
    const syncField = (id, val) => {{
      if (val !== undefined && val !== null && Number.isFinite(Number(val))) {{
        const el = document.getElementById(id);
        if (el) el.value = String(val);
      }}
    }};
    syncField('lengthCm', st.length_cm);
    syncField('diameterMm', st.diameter_mm);
    syncField('standoffCm', st.standoff_cm);
    syncField('tempC', st.temperature_c);
    syncField('fStart', st.f_start_hz);
    syncField('fEnd', st.f_end_hz);
    syncField('reps', st.repetitions);
    syncField('ampDbfs', st.amplitude_dbfs);
    document.getElementById('btnScan').disabled = false;
    document.getElementById('btnCap').disabled = false;
    setStatus('ok', `Active baseline loaded (L=${{st.length_cm}} cm, ${{st.sample_rate_hz}} Hz). Ready to scan or recalibrate.`);
  }}
}}).catch(err => setStatus('err', err.message));
</script>
</body>
</html>
"""


def _parse_query(path: str) -> tuple[str, dict[str, str]]:
    parsed = urllib.parse.urlsplit(path)
    qs = {k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()}
    return parsed.path, qs


def _build_configs_from_qs(qs: dict[str, str]) -> tuple[PipeGeometry, ExcitationConfig, AudioDeviceConfig]:
    fs = int(float(qs.get("fs", "48000")))
    repetitions = int(qs.get("repetitions", "5"))
    if not 8000 <= fs <= 192000 or not 1 <= repetitions <= 9:
        raise ValueError("Sample rate or repetition count is outside the phone capture range.")
    geometry = PipeGeometry(
        length_cm=float(qs.get("length_cm", "50.0")),
        inner_diameter_mm=float(qs.get("diameter_mm", "25.0")),
        standoff_cm=float(qs.get("standoff_cm", "0.0")),
        temperature_c=float(qs.get("temp_c", "25.0")),
        temperature_assumed=False,
        fixture_id="iphone-webaudio",
    )
    geometry.validate()
    exc = ExcitationConfig.for_geometry(
        geometry=geometry,
        sample_rate_hz=fs,
        method="ess",
        f_start_hz=float(qs.get("f_start", "1000.0")),
        f_end_hz=float(qs.get("f_end", "4800.0")),
        repetitions=repetitions,
        amplitude_dbfs=float(qs.get("amp_dbfs", "-10.0")),
    )
    exc.validate_for_geometry(geometry)
    track_settings: dict[str, Any] = {}
    if "track_settings" in qs:
        try:
            track_settings = json.loads(qs["track_settings"])
        except json.JSONDecodeError:
            track_settings = {}
    audio_cfg = _make_phone_audio_config(fs, track_settings)
    return geometry, exc, audio_cfg


class PhoneBridgeHandler(BaseHTTPRequestHandler):
    runs_dir: Path = RUNS_DIR
    pairing_token: str = ""
    timeout = 10.0

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _authorize(self) -> bool:
        authorization = self.headers.get("Authorization", "").encode("utf-8")
        expected = f"Bearer {self.pairing_token}".encode("ascii")
        if self.pairing_token and secrets.compare_digest(authorization, expected):
            return True
        self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Pair using the current desktop QR code."})
        return False

    def do_GET(self) -> None:  # noqa: N802
        route, qs = _parse_query(self.path)
        if route in ("/", "/index.html"):
            html = _build_phone_html().encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(html)
            return

        if not self._authorize():
            return

        if route == "/api/status":
            try:
                cal = load_active_calibration(self.runs_dir)
                compatible, _ = validate_calibration_compatibility(cal)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "calibrated": bool(compatible and cal.audio.host_api_name == "WebAudio-Safari"),
                        "calibration_id": cal.calibration_id,
                        "length_cm": cal.geometry.length_cm,
                        "diameter_mm": cal.geometry.inner_diameter_mm,
                        "standoff_cm": cal.geometry.standoff_cm,
                        "temperature_c": cal.geometry.temperature_c,
                        "f_start_hz": cal.excitation.f_start_hz,
                        "f_end_hz": cal.excitation.f_end_hz,
                        "repetitions": cal.excitation.repetitions,
                        "amplitude_dbfs": cal.excitation.amplitude_dbfs,
                        "sample_rate_hz": cal.audio.sample_rate_hz,
                    },
                )
            except Exception:
                self._send_json(HTTPStatus.OK, {"calibrated": False})
            return

        if route == "/api/schedule":
            try:
                _, exc, _ = _build_configs_from_qs(qs)
                sweep = generate_excitation(exc)
                schedule = build_playback_schedule(sweep, repetitions=exc.repetitions, output_channels=1)
                pcm = np.ascontiguousarray(schedule.playback_2d[:, 0], dtype="<f4").tobytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(pcm)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(pcm)
            except Exception as exc_err:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc_err)})
            return

        if route.startswith("/api/plot/"):
            parts = route[len("/api/plot/") :].split("/")
            if len(parts) == 2 and parts[1].endswith(".png"):
                scans = (self.runs_dir / "scans").resolve()
                img_path = (scans / parts[0] / parts[1]).resolve()
                if img_path.is_relative_to(scans) and img_path.is_file():
                    data = img_path.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(data)
                    return
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        route, qs = _parse_query(self.path)
        if not self._authorize():
            return
        if route not in ("/api/coupling-check", "/api/calibrate", "/api/calibrate-cap", "/api/scan"):
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            content_len = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            content_len = 0
        if not 0 < content_len <= 60_000_000 or content_len % 4:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid PCM payload size."})
            return

        try:
            body = self.rfile.read(content_len)
            if len(body) != content_len:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Incomplete PCM upload."})
                return
            rec = np.frombuffer(body, dtype="<f4")
            geometry, exc, audio_cfg = _build_configs_from_qs(qs)
            det_cfg = DetectionConfig.for_geometry(geometry, webaudio=True)
            sweep = generate_excitation(exc)
            schedule = build_playback_schedule(sweep, repetitions=exc.repetitions, output_channels=1)
            expected_samples = len(schedule.mono_reference)
            if len(rec) < expected_samples or not np.all(np.isfinite(rec)):
                self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {
                    "dsp_status": "inconclusive",
                    "error": "Inconclusive capture. The recording is short or invalid. Keep Safari open and retry.",
                })
                return
            mono = rec[:expected_samples].astype(np.float64)
            raw_2d = mono[:, None].astype(np.float32)

            peak_abs = float(np.max(np.abs(mono))) if len(mono) else 0.0
            rms = float(np.sqrt(np.mean(mono**2))) if len(mono) else 0.0
            clip_frac = float(np.mean(np.abs(mono) >= det_cfg.clip_threshold)) if len(mono) else 0.0
            is_silent = peak_abs < 1e-4 or rms < 1e-5

            if route == "/api/coupling-check":
                segs = segment_continuous_recording(mono, schedule)
                dec = deconvolve_sweep(
                    segs[0].samples,
                    sweep=sweep,
                    local_pre_roll_samples=segs[0].local_pre_roll_samples,
                    bandpass_hz=(exc.f_start_hz, exc.f_end_hz),
                )
                ir_w, t_w = crop_around_direct(dec, pre_s=0.005, post_s=0.030)
                q_mask = t_w < -0.0015
                q_noise = (
                    1.4826 * float(np.median(np.abs(ir_w[q_mask] - np.median(ir_w[q_mask]))))
                    if np.any(q_mask)
                    else 1e-6
                )
                d_peak = float(np.max(np.abs(ir_w[np.abs(t_w) <= 0.0015])))
                snr_db = 20.0 * float(np.log10(max(d_peak, 1e-12) / max(q_noise, 1e-12)))
                clipped = clip_frac > det_cfg.max_clipping_fraction
                good = (not is_silent) and (not clipped) and snr_db >= 20.0
                if is_silent:
                    verdict, advice = "SILENT", "Check mic permission and raise phone volume."
                elif clipped:
                    verdict, advice = "CLIPPED", "Lower phone volume slightly to avoid distortion."
                elif snr_db < 20.0:
                    verdict, advice = "WEAK", "Move phone bottom edge closer to pipe mouth (~5 mm gap) or increase volume."
                else:
                    verdict, advice = "GOOD", "Hold fixture steady and tap 1. Calibrate Empty Pipe."
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "good": good,
                        "verdict": verdict,
                        "peak_abs": round(peak_abs, 4),
                        "direct_snr_db": round(snr_db, 1),
                        "clipped": clipped,
                        "silent": is_silent,
                        "advice": advice,
                    },
                )
                return

            if route == "/api/calibrate":
                with _BRIDGE_WORK_LOCK:
                    session, _ = build_open_calibration(
                        raw_audio=raw_2d,
                        selected_mono=mono,
                        schedule=schedule,
                        sweep=sweep,
                        audio_cfg=audio_cfg,
                        geometry=geometry,
                        det_cfg=det_cfg,
                        runs_dir=self.runs_dir,
                        mode="live",
                        clip_fraction=clip_frac,
                        is_silent=is_silent,
                        activate=True,
                    )
                self._send_json(HTTPStatus.OK, session.to_manifest_dict())
                return

            if route == "/api/calibrate-cap":
                with _BRIDGE_WORK_LOCK:
                    session = load_active_calibration(self.runs_dir)
                    ok, reasons = validate_calibration_compatibility(
                        session, audio_cfg=audio_cfg, geometry=geometry, excitation=exc
                    )
                    if not ok:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Recalibrate empty pipe first: " + "; ".join(reasons)})
                        return
                    _, cap_data = attach_cap_calibration(
                        open_session=session,
                        raw_audio=raw_2d,
                        selected_mono=mono,
                        schedule=schedule,
                        sweep=sweep,
                        audio_cfg=session.audio,
                        det_cfg=DetectionConfig.for_geometry(session.geometry, webaudio=True),
                        runs_dir=self.runs_dir,
                        activate=True,
                    )
                self._send_json(HTTPStatus.OK, cap_data.to_dict())
                return

            if route == "/api/scan":
                inspection = InspectionPosition.parse(qs.get("inspection_id", ""), qs.get("pipe_end", ""))
                with _BRIDGE_WORK_LOCK:
                    session = load_active_calibration(self.runs_dir)
                    ok, reasons = validate_calibration_compatibility(
                        session, audio_cfg=audio_cfg, geometry=geometry, excitation=exc
                    )
                    if not ok:
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"error": "Recalibrate empty pipe first: " + "; ".join(reasons)},
                        )
                        return

                    scan_det_cfg = DetectionConfig.for_geometry(geometry, webaudio=True)
                    segments = segment_continuous_recording(mono, schedule)
                    clip_flags = [
                        bool(
                            np.mean(np.abs(s.samples) >= scan_det_cfg.clip_threshold)
                            > scan_det_cfg.max_clipping_fraction
                        )
                        for s in segments
                    ]
                    assert session.h_base is not None and session.baseline_mad is not None
                    scan_agg, _ = process_sweep_segments(
                        segments=segments,
                        sweep=sweep,
                        det_cfg=scan_det_cfg,
                        ref_ir=session.h_base,
                        window_post_s=session.window_post_s,
                        window_pre_s=session.window_pre_s,
                        clip_flags=clip_flags,
                    )
                    scan_id = create_scan_id("live")
                    result = analyze_scan(
                        scan_id=scan_id,
                        mode="live",
                        scan_agg=scan_agg,
                        h_base=session.h_base,
                        baseline_mad=session.baseline_mad,
                        geometry=geometry,
                        excitation=exc,
                        det_cfg=scan_det_cfg,
                        calibration_valid=session.valid,
                        t_cap_s=(
                            session.cap.t_cap_s if (session.cap and session.cap.cap_valid) else None
                        ),
                        cap_reference_valid=bool(session.cap and session.cap.cap_valid),
                        cap_peak_amplitude=(
                            session.cap.cap_peak_amplitude
                            if (session.cap and session.cap.cap_valid)
                            else None
                        ),
                        raw_clipping_fraction=clip_frac,
                        raw_is_silent=is_silent,
                        extra_warnings=band_advisory(session.excitation, geometry),
                        baseline_temperature_c=session.geometry.temperature_c,
                        inspection=inspection,
                    )
                    scan_dir = self.runs_dir / "scans" / scan_id
                    plots = generate_all_scan_plots(result, geometry, exc, scan_dir)
                    packet = build_ai_measurement_packet(result, geometry, exc)
                    report = run_multimodal_diagnostics(
                        packet=packet,
                        image_paths=[plots["diagnostic_sheet"]],
                        opt_in_external_upload=False,
                    )
                    scan_session = replace(session, geometry=geometry)
                    save_scan_artifacts(
                        self.runs_dir,
                        result,
                        scan_session,
                        raw_2d,
                        report.to_dict(),
                        plot_paths=plots,
                        baseline_temperature_c=session.geometry.temperature_c,
                    )
                self._send_json(
                    HTTPStatus.OK,
                    {"measurement": packet, "diagnostics": report.to_dict()},
                )
                return

            self.send_error(HTTPStatus.NOT_FOUND)
        except TimeoutError:
            self._send_json(HTTPStatus.REQUEST_TIMEOUT, {"error": "PCM upload timed out."})
        except Exception as exc_err:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc_err)})


def run_server(port: int = 8502, runs_dir: Path = RUNS_DIR, host: str = "127.0.0.1") -> None:
    address = IPv4Address(host)
    if address.is_unspecified or address.is_multicast:
        raise ValueError("Choose a specific local IPv4 interface with --host.")
    cert_path, key_path = ensure_self_signed_cert(runs_dir / ".certs", host)
    token = secrets.token_urlsafe(32)

    class PairedHandler(PhoneBridgeHandler):
        pairing_token = token

    PairedHandler.runs_dir = runs_dir
    with ThreadingHTTPServer((host, port), PairedHandler) as server:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert_path, key_path)
        server.socket = ctx.wrap_socket(server.socket, server_side=True, do_handshake_on_connect=False)

        url = f"https://{host}:{server.server_port}"
        pairing = runs_dir / ".phone-pairing.json"
        payload = json.dumps({"url": url, "token": token}).encode("utf-8")
        write_private_file(pairing, payload)
        print(f"ANTRAPHON HTTPS bridge listening on {url}. Open the desktop pairing QR code.", flush=True)
        try:
            server.serve_forever()
        finally:
            if pairing.exists() and pairing.read_bytes() == payload:
                pairing.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="ANTRAPHON iPhone WebAudio HTTPS companion server.")
    parser.add_argument("--host", default="127.0.0.1", help="Local IPv4 address of the hotspot or LAN interface")
    parser.add_argument("--port", type=int, default=8502)
    parser.add_argument("--runs-dir", default=str(RUNS_DIR))
    args = parser.parse_args()
    run_server(port=args.port, runs_dir=Path(args.runs_dir), host=args.host)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
