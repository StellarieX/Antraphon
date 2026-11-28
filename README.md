<p align="center">
  <img src="assets/ANTRAPHON_Logo.png" alt="ANTRAPHON" width="420" />
</p>

<p align="center">
  <strong>Listen beyond the visible.</strong><br />
  AI-assisted acoustic pipe reflectometry using commodity speaker and microphone hardware.
</p>

---

## Overview

**ANTRAPHON** is an acoustic non-destructive testing (NDT) system for dry, air-filled PVC pipes. Using a standard laptop speaker and microphone—or a smartphone browser companion over local HTTPS—it injects a Farina exponential sine sweep (ESS), records full-duplex PCM reflections, runs deterministic differential reflectometry to estimate the location and empirical occlusion severity of an internal obstruction, renders interactive Acoustic X-Ray and spectral evidence views, exports self-contained printable NDT Field Inspection Reports, and optionally sends acoustic diagnostic sheets plus structured DSP measurements to a vision-capable model for interpretation.

- **Offline-first deterministic DSP:** All excitation, inverse filtering, sub-sample fractional alignment, baseline subtraction, peak detection, quality gates, and plotting run 100% locally with zero API keys required.
- **Honest reliability gates:** Returns one of three explicit states—`anomaly_detected`, `no_detectable_anomaly`, or `inconclusive`—and refuses to fabricate distances when calibration, SNR, clipping, or sweep stability fails.
- **Authoritative measurements:** Optional multimodal AI assists with interpreting visual and numerical evidence, flagging confounders, and suggesting follow-up tests, without ever overriding measured DSP status or distance.

## Key Capabilities

| Layer | Implementation |
| :--- | :--- |
| **Excitation & Scheduling** | Geometry-adaptive Farina ESS ($K = T / \ln(f_2/f_1)$; fast `0.30 s` sweeps / `~2.2 s` total capture for short pipes $\le 75\text{ cm}$) with normalized self-convolution inverse filter and `linear_chirp` fallback; circular-duct cutoff advisory ($f_c = 1.841 c / (\pi D)$); overlap-checked continuous duplex scheduling. |
| **Audio Acquisition** | Native full-duplex PCM via `sounddevice` (PortAudio), WASAPI-preferred discovery on Windows, explicit input/output channel and rate negotiation, multichannel mic-array preservation without downmixing, two-level (`+6 dB`) integrity self-test, plus an HTTPS iPhone/mobile Web Audio companion (`phone_bridge.py`) with 1-second live acoustic coupling pre-check. |
| **Core DSP** | Linear `fftconvolve` deconvolution, negative-lag 2nd/3rd harmonic diagnostics, filter-before-crop zero-phase bandpass (`sosfiltfilt`), coarse + parabolic + bounded least-squares fractional-delay alignment, pre-normalization `A5/A1` sweep drift monitoring, median/MAD aggregation, and rate-scaled short-window STFT mapping. |
| **Detection & Severity** | Cap-anchored range conversion ($t_0 = t_{\text{cap}} - 2L/c$, no double standoff subtraction), direct-origin fallback, band-limited sidelobe suppression, far-end-only rejection, tentative reverberation-multiple tagging ($p=0$, $p=-S$), dual-feature empirical **Occlusion Severity** (reflection amplitude + far-end shadowing attenuation), atomic `runs/active_calibration.json` manifests, and metadata-isolated WAV replay. |
| **Console, Reports & AI** | Minimal local Streamlit console (`app.py`) with interactive Plotly **Acoustic X-Ray**, **Multi-Scan Comparison**, **Blind Verification Scorecard** (live MAE & false-positive tracking), QR pairing & live phone mirror, 4 exportable Matplotlib PNGs + 3-panel sheet, opt-in Gemini/OpenAI vision adapter with offline fallback, 1-click printable **HTML Field Inspection Report** (`antraphon/report.py`), and ZIP bundle export. |

## Repository Layout

```text
.
├── app.py                     # Streamlit local instrument UI (with QR & live phone mirror)
├── probe.py                   # CLI hardware probe: devices, selftest, calibrate, scan, replay
├── phone_bridge.py            # Local HTTPS Web Audio companion for phone speaker + mic capture
├── antraphon/
│   ├── config.py              # Acoustic physics constants & geometry-adaptive dataclasses
│   ├── audio.py               # PortAudio device discovery, negotiation, duplex I/O, self-test
│   ├── excitation.py          # Farina ESS, linear chirp fallback, duplex schedules, segmentation
│   ├── dsp.py                 # Inverse filtering, fractional alignment, drift check, STFT
│   ├── detection.py           # Range conversion, sidelobe/reverb guards, quality gates
│   ├── calibration.py         # Atomic calibration manifests & compatibility validation
│   ├── plots.py               # Static PNGs + interactive Plotly X-Ray & comparison views
│   ├── report.py              # Self-contained printable HTML Field Inspection Report generator
│   ├── diagnostics.py         # Optional Gemini/OpenAI vision adapter + offline fallback
│   ├── simulation.py          # Deterministic seeded synthetic pipe simulator (for tests)
│   └── storage.py             # Scan persistence, curves, verification log, replay & ZIP export
├── tests/                     # 24 automated deterministic pytest unit & integration tests
├── docs/
│   └── ARCHITECTURE.md        # Detailed DSP mathematics, pipeline & safety boundaries
├── assets/
│   └── ANTRAPHON_Logo.png     # Approved monochrome brand mark
├── .streamlit/config.toml     # Restraint daylight instrument theme
├── DEMO_CHECKLIST.md          # Step-by-step physical validation & live demo protocol
├── STATUS.md                  # Implemented, software-tested & hardware-validated ledger
├── pyproject.toml
├── requirements.txt
└── .env.example
```

## Quick Start

### Windows (PowerShell)

```powershell
git clone https://github.com/StellarieX/Antraphon.git
cd Antraphon
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
git clone https://github.com/StellarieX/Antraphon.git
cd Antraphon
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Usage

### 1. CLI Hardware Validation (Recommended First Step)

Validate real speaker/microphone acoustics before running the dashboard:

```bash
# List audio devices (prefer matching non-Bluetooth WASAPI devices on Windows)
python probe.py devices

# Two-level (+6 dB) audio linearity & clipping self-test
python probe.py selftest --input-id <IN> --output-id <OUT>

# Raw WAV capture smoke test
python probe.py record --input-id <IN> --output-id <OUT> --output runs/smoke.wav

# Calibrate empty pipe (replace with your actual measured dimensions)
python probe.py calibrate --input-id <IN> --output-id <OUT> --length-cm 50 --diameter-mm 20 --standoff-cm 0 --temp-c 25

# Optional: hold a flat rigid cap over the far end and attach empirical timing anchor
python probe.py calibrate-cap

# Insert a rigid stopper and scan
python probe.py scan --export-zip

# Replay any archived scan using strictly its own saved calibration metadata
python probe.py replay --wav runs/scans/<SCAN_ID>/raw.wav
```

To verify the software pipeline end-to-end without hardware (explicitly badged `SYNTHETIC`):

```bash
python probe.py synthetic-demo --length-cm 50 --diameter-mm 20 --obstruction-cm 25 --reverberations
```

### 2. Local Instrument Dashboard (Streamlit)

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501`:
1. Enter your measured **Pipe Length (cm)** (default `50 cm`, `20 mm ID`, `1–8 kHz ESS`, `25 °C` — adjustable under *Instrument Settings & Calibration Tools*).
2. Keep both pipe ends open near the speaker and mic, and press **1. Calibrate Empty Pipe**.
3. Insert an obstruction inside the resolvable region and press **2. Scan Pipe**.

### 3. Optional iPhone / Smartphone Sensor Companion

When coupling a small pipe (e.g. `20 mm` ID) is physically easier with a smartphone's adjacent bottom speaker and microphone, launch the local HTTPS bridge alongside Streamlit:

```bash
python phone_bridge.py --port 8502
```

Scan the QR code displayed inside `http://localhost:8501` (same Wi-Fi or Personal Hotspot) to open the mobile sensor UI in Safari. Captures stream raw float32 PCM to the local ANTRAPHON DSP engine and mirror results live back onto the desktop dashboard.

## Optional Multimodal AI Diagnostics

No API key is required for scanning or local deterministic reports. To enable opt-in vision analysis of the generated 3-panel diagnostic PNG sheet:

1. Copy `.env.example` to `.env`.
2. Set `ANTRAPHON_AI_PROVIDER` (`gemini` or `openai`), `ANTRAPHON_AI_MODEL` (an explicit model ID available to your account), and the matching API key (`GEMINI_API_KEY` or `OPENAI_API_KEY`).
3. Enable the opt-in checkbox in the dashboard or pass `--enable-ai` to `probe.py scan`.

Raw microphone WAVs are never uploaded. Note that acoustic spectrograms can still contain indirect traces of ambient speech, so external upload is strictly opt-in.

## Automated Tests

```bash
python -m pytest -q
```

The test suite runs deterministically without physical audio hardware (24 tests covering 44.1/48 kHz range conversion, ESS harmonic separation, fast short-pipe sweep scheduling, fractional vs. integer alignment, pre-normalization sweep drift, reverberation multiples with and without standoff, polarity preservation, far-end-only rejection, dual-feature occlusion severity, quality gates, short 50 cm / 20 mm pipe tuning, mocked stereo/mic-array negotiation, manifest persistence/invalidation, isolated replay, interactive Plotly builders, printable HTML inspection reports, blind verification logging, ZIP export, and AI error fallback).

## Scientific Scope & Limitations

- **In scope:** Single detectable internal obstruction in a dry, air-filled straight PVC pipe outside the near-end dead zone; conservative quality gating; repeatable differential reflectometry; offline-capable DSP; opt-in multimodal evidence explanation.
- **Out of scope:** Industrial-grade metrology, millimeter accuracy, hairline cracks, water-filled pipes, operational borewells, confirmed leak detection, or unvalidated defect-material classification.
- See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [DEMO_CHECKLIST.md](DEMO_CHECKLIST.md), and [STATUS.md](STATUS.md) for physical experiment methodology, resolution tradeoffs, and measured validation status.

## Troubleshooting

- **Windows audio enhancements / AEC / AGC:** Disable *Audio Enhancements*, *AGC*, *Noise Suppression*, and *Acoustic Echo Cancellation* in Sound Device Properties and re-run `python probe.py selftest`.
- **Bluetooth audio:** Avoid Bluetooth headsets due to codec latency and voice-band filtering.
- **Phone companion unreachable over campus Wi-Fi:** Connect the laptop to your phone's Personal Hotspot and allow Python through your OS firewall on port `8502`.

## References

- Angelo Farina, *Simultaneous Measurement of Impulse Response and Distortion with a Swept-Sine Technique*, AES 108th Convention (2000).
- `python-sounddevice` documentation: https://python-sounddevice.readthedocs.io/
- SciPy Signal Processing documentation: https://docs.scipy.org/doc/scipy/reference/signal.html
- *On the use of power reflection ratio and phase change to determine the geometry of a blockage in a pipe*, Applied Acoustics 87 (2015).

## License

MIT License — see [LICENSE](LICENSE).
