<p align="center">
  <img src="assets/ANTRAPHON_Logo.png" alt="ANTRAPHON" width="420" />
</p>

<p align="center">
  <strong>Listen beyond the visible.</strong><br />
  Non-destructive acoustic pipe reflectometry and dual-end ultrasonic-style diagnostics using commodity smartphone and laptop audio hardware.
</p>

<p align="center">
  <a href="#measured-hardware-validation">Hardware Validation</a> •
  <a href="#key-capabilities">DSP &amp; Architecture</a> •
  <a href="#dual-end-acoustic-fusion">Dual-End Fusion</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#automated-tests">27 Automated Tests</a>
</p>

---

## Overview

**ANTRAPHON** is an offline-first, non-destructive testing (NDT) acoustic reflectometry instrument for dry, air-filled pipes, conduits, and ducts. Commercial pipe inspection relies on invasive CCTV crawlers (`$5k–$50k`), rigid borescopes that jam at bends, or specialized ultrasonic transducers (`$2k+`). ANTRAPHON achieves sub-decimeter obstruction localization and empirical occlusion severity grading at **`$0` marginal hardware cost** using an ordinary smartphone (`48 kHz` full-duplex Web Audio over local HTTPS) or laptop speaker/microphone pair.

In a **~2.2-second acoustic sweep**, ANTRAPHON injects a band-limited **Farina Exponential Sine Sweep (ESS)**, performs linear inverse-filter deconvolution, cancels the direct speaker-to-microphone blast by up to **40.8 dB** via sub-sample fractional-delay alignment, subtracts an empty-pipe baseline, renders an interactive **Acoustic X-Ray Pipe Profile** and **Dual-End Fusion** map, and exports self-contained printable **HTML Field Inspection Reports** plus portable **Diagnostic ZIP Bundles** ready for out-of-pipeline multimodal AI interpretation.

### Core Engineering Principles
- **Deterministic Offline-First Signal Processing:** All excitation synthesis, deconvolution, fractional alignment, noise estimation, peak validation, far-end shadowing, and dual-end fusion execute 100% locally with zero cloud or API-key dependencies.
- **Zero-Contradiction Reliability Gates:** Every scan outputs an explicit deterministic status (`anomaly_detected`, `no_detectable_anomaly`, or `inconclusive`), complemented by an always-on **Far-End Attenuation (`CHECK FAR END`)** advisory whenever exit-end shadowing exceeds `20%`—eliminating false "Clear" banners when an obstruction sits near the far end.
- **Anti-Hallucination AI Boundary:** Exported diagnostic bundles (`ai_packet.json`, 3-panel `diagnostic_sheet.png`, `pipe_schematic.png`, `raw.wav`, `inspection_report.html`, and `FRONTIER_AI_PROMPT.txt`) enforce that deterministic DSP measurements remain strictly authoritative while external multimodal models provide physical reasoning, confounder analysis, and next-step verification guidance.

---

## Measured Hardware Validation

Measured on a real **`50.0 cm × 25.0 mm` ID dry PVC pipe** at `25 °C` (`c ≈ 346.5 m/s`, `48 kHz`, `1.0–4.8 kHz` ESS) using an iPhone over local HTTPS (`phone_bridge.py`) mirrored live to macOS:

| Test Scenario | Real Physical Object | Deterministic Verdict | Measured Location (Spread) | Occlusion / Advisory | Direct Cancellation | Sweeps Kept |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Control 1–3** | Empty open pipe (3 runs) | `no_detectable_anomaly` | — (`0/3` false positives) | `Clear` (`0–6.7%` shadowing) | `18.6 – 26.5 dB` | `5 / 5` |
| **Low Occlusion** | Thin fabric ID-card lanyard strap | `anomaly_detected` | **`29.2 cm`** (`± 0.36 cm`, `7.7 σ`) | **`Low (Minor Discontinuity)`** | **`40.84 dB`** | `5 / 5` |
| **Moderate Occlusion** | Rigid ballpoint pen (~12% bore area) | `anomaly_detected` | **`20.2 cm`** (`± 1.44 cm`, `12.6 σ`) | **`Moderate (Partial)`** | **`31.05 dB`** | `5 / 5` |
| **Near-Exit Shadowing** | Pen positioned near far end (~40 cm) | `no_detectable_anomaly` | Far-end margin (`43–50 cm`) | **`Far-End Attenuation (37%)` — `CHECK FAR END`** | `22.24 dB` | `5 / 5` |
| **Coupling Fault Guard** | Intentionally shifted phone fixture | `inconclusive` | `null` (honestly rejected) | `RETRY` | Rejected (`0 / 5`) | `0 / 5` |

---

## Key Capabilities

| Layer | Engineering Implementation |
| :--- | :--- |
| **Excitation & Acoustic Physics** | Geometry-adaptive **Farina Exponential Sine Sweep (ESS)** ($K = T / \ln(f_2/f_1)$; fast `0.30 s` sweeps / `~2.2 s` total capture for short pipes $\le 75\text{ cm}$) with signed self-convolution zero-lag normalization, `linear_chirp` fallback, plane-wave circular-duct first-mode cutoff advisory ($f_c = 1.841 c / (\pi D)$), and overlap-checked continuous duplex scheduling. |
| **Multi-Platform Acquisition** | Native full-duplex PCM via `sounddevice` (PortAudio, WASAPI-preferred on Windows, Core Audio auto-fallback on macOS), explicit channel/rate negotiation, multichannel mic-array preservation, `+6 dB` linearity self-test, plus an HTTPS **Smartphone Full-Duplex Web Audio Bridge** (`phone_bridge.py`, `ScriptProcessorNode` `48 kHz` float32 PCM, `1.0–4.8 kHz` mobile-passband optimization, WebAudio AGC gain tolerance, and 1-second live **Coupling Quality Check**). |
| **Core DSP Engine** | Linear `fftconvolve` deconvolution, negative-lag 2nd/3rd nonlinear harmonic separation diagnostics, 2nd-order Butterworth zero-phase filter-before-crop (`sosfiltfilt`), positive-peak-preferred coarse + parabolic + bounded least-squares **sub-sample fractional-delay alignment**, pre-normalization `A5/A1` sweep drift check, outlier rejection, robust median/MAD aggregation, and rate-scaled short-window **STFT distance-frequency mapping**. |
| **Detection, Severity & Fusion** | Signal-free short-pipe noise estimation (preventing obstruction self-masking), rigid-cap acoustic length anchoring ($t_0 = t_{\text{cap}} - 2L/c$, zero double standoff subtraction), band-limited Gibbs sidelobe suppression, tentative reverberation-multiple annotation ($p=0$, $p=-S$), always-on **Far-End Shadowing** attenuation & dual-feature **Occlusion Severity** (`Low` / `Moderate` / `High` / `Far-End Attenuation`), and **Dual-End Acoustic Fusion** (`End A + End B`). |
| **Instrument Console & Reports** | Daylight Swiss-instrument Streamlit console (`app.py`) with QR pairing & 2-second live mobile mirror, interactive Plotly **Acoustic X-Ray Pipe Profile** (masked near-end dead zone & far-end margin), hoverable **Differential Reflectogram**, **3-Panel Diagnostic Sheet**, **Dual-End Fusion**, **Multi-Scan Comparison**, **Blind Verification Scorecard** (live MAE & FP% tracking), 1-click printable **HTML Field Inspection Report**, and portable **AI-Ready ZIP Bundle** (`FRONTIER_AI_PROMPT.txt` included). |

---

## Dual-End Acoustic Fusion

Single-ended acoustic reflectometry inherently has a near-end speaker-to-microphone dead zone (`0–9 cm`) and a far-end open-termination margin (`43–50 cm` on a `50 cm` pipe). ANTRAPHON’s **Dual-End Acoustic Fusion** (`fuse_bidirectional_scans` in `antraphon/detection.py`) combines a scan from **End A** (`0 → L`) with an opposite-end scan from **End B** (coordinate-flipped via $x_A = L - x_B$ and threshold-normalized):

- **Cross-Verification:** Independently confirms mid-pipe obstructions from both directions and reports the agreement spread $\Delta = |x_A - (L - x_B)|$.
- **Boundary Recovery:** Obstructions sitting inside End A’s far-end shadowing zone (`CHECK FAR END`) are directly imaged cleanly from End B.
- **Dual-Obstruction / Extended-Span Detection:** Distinguishes a single point blockage from two separate obstructions or an extended object spanning multiple resolution cells.

---

## Repository Layout

```text
.
├── app.py                     # Streamlit diagnostic console (QR pairing, live mirror, Dual-End Fusion)
├── probe.py                   # CLI hardware probe: devices, selftest, calibrate, calibrate-cap, scan, replay
├── phone_bridge.py            # Local HTTPS Web Audio companion for smartphone full-duplex capture
├── antraphon/
│   ├── config.py              # Acoustic physics constants & geometry/WebAudio-adaptive configs
│   ├── audio.py               # PortAudio device discovery, negotiation, duplex I/O, +6 dB self-test
│   ├── excitation.py          # Farina ESS, linear chirp fallback, duplex scheduling & segmentation
│   ├── dsp.py                 # Inverse filtering, fractional alignment, harmonic & drift diagnostics, STFT
│   ├── detection.py           # Range conversion, noise-floor guards, far-end shadowing, Dual-End Fusion
│   ├── calibration.py         # Atomic calibration manifests, rigid-cap anchoring & compatibility guards
│   ├── plots.py               # High-res Matplotlib sheets + interactive Plotly X-Ray, Fusion & Comparison
│   ├── report.py              # Self-contained printable HTML Field Inspection Report generator
│   ├── diagnostics.py         # Structured AI measurement packet + optional vision adapter & offline fallback
│   ├── simulation.py          # Deterministic seeded synthetic pipe simulator (for automated tests)
│   └── storage.py             # Scan persistence, curves.npz, scorecard log, isolated replay & ZIP export
├── tests/                     # 27 deterministic pytest unit & integration tests
├── docs/
│   └── ARCHITECTURE.md        # DSP mathematics, noise estimation, Dual-End Fusion & safety boundaries
├── assets/
│   └── ANTRAPHON_Logo.png     # Monochrome instrument brand mark
├── .streamlit/config.toml     # Daylight Swiss-instrument Streamlit theme
├── DEMO_CHECKLIST.md          # Physical validation protocol & live inspection sequence
├── STATUS.md                  # Implemented, software-tested & hardware-validated ledger
├── pyproject.toml
├── requirements.txt
└── .env.example
```

---

## Quick Start

### macOS / Linux
```bash
git clone https://github.com/StellarieX/Antraphon.git
cd Antraphon
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Windows (PowerShell)
```powershell
git clone https://github.com/StellarieX/Antraphon.git
cd Antraphon
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Usage

### 1. Live Desktop Console + Smartphone Sensor (Recommended)
Start both the local diagnostic console and the HTTPS mobile sensor bridge:
```bash
python -m streamlit run app.py --server.port 8501
python phone_bridge.py --port 8502
```
1. Open `http://localhost:8501` on your laptop and scan the displayed QR code on your smartphone (same Wi-Fi or Personal Hotspot) to open `https://<LAN_IP>:8502`.
2. Rest the smartphone and dry open pipe (`50 cm × 25 mm` default) on a flat surface (`~5 mm` gap) and tap **Check Coupling Quality** (`> 25 dB` SNR, zero clipping).
3. Tap **1. Calibrate Empty Pipe** (optionally hold a flat rigid card/book over the far end and tap **Attach Far-End Rigid Cap Anchor**).
4. Insert an obstruction and tap **2. Scan Pipe** — the **Acoustic X-Ray**, **Differential Reflectogram**, **3-Panel Diagnostic Sheet**, and **Summary & Export** update live on the laptop.
5. For near-end or far-end obstructions (or cross-verification), scan from the opposite end and open the **Dual-End Fusion** tab.

### 2. CLI Hardware Validation & Offline Replay
```bash
# List audio devices (non-Bluetooth WASAPI / Core Audio recommended)
python probe.py devices

# Two-level (+6 dB) acoustic linearity & clipping self-test
python probe.py selftest --input-id <IN> --output-id <OUT>

# Calibrate empty pipe (50 cm × 25 mm at 25 °C)
python probe.py calibrate --input-id <IN> --output-id <OUT> --length-cm 50 --diameter-mm 25 --standoff-cm 0 --temp-c 25

# Optional: attach far-end rigid-cap acoustic length anchor
python probe.py calibrate-cap

# Run live scan and export portable ZIP bundle
python probe.py scan --export-zip

# Replay any saved WAV strictly using its own archived calibration metadata
python probe.py replay --wav runs/scans/<SCAN_ID>/raw.wav

# Deterministic synthetic pipeline check (explicitly badged SYNTHETIC)
python probe.py synthetic-demo --length-cm 50 --diameter-mm 25 --obstruction-cm 25 --reverberations
```

---

## Out-of-Pipeline Frontier AI Analysis & Optional Vision API

Every scan provides a 1-click **`Export ZIP (For AI)`** bundle containing:
- `ai_packet.json` & `scan_metadata.json` (authoritative DSP metrics, quality gates, geometry, calibration)
- `diagnostic_sheet.png` & `pipe_schematic.png` (3-panel signed/differential/STFT visual proof)
- `inspection_report.html` (printable field inspection sheet)
- `raw.wav` (archival float32 PCM)
- `FRONTIER_AI_PROMPT.txt` (physics-grounded, anti-hallucination analysis prompt)

Drop the ZIP into any multimodal frontier model for deep inspection without requiring API keys inside the app. (For automated CLI/headless pipelines, optional external vision-API credentials can still be configured via `.env` — see `.env.example`.)

---

## Automated Tests

```bash
python -m pytest -q
```

Runs **27 deterministic automated tests** without audio hardware, covering:
- `44.1 kHz` / `48 kHz` lag-to-distance & cap-anchored range conversion (no double standoff subtraction)
- Farina ESS self-convolution zero-lag normalization & negative-lag 2nd/3rd harmonic separation
- Fractional-delay alignment vs. integer alignment, positive-peak preference & true polarity-inversion rejection
- WebAudio AGC scalar gain tolerance (`[0.08, 12.0]`) vs. strict desktop bounds (`[0.5, 2.0]`)
- Short-pipe (`50 cm × 25 mm`) signal-free noise estimation (preventing obstruction self-masking)
- Dual-feature occlusion severity, far-end-only rejection, reverberation-multiple annotation (`p=0`, `p=-S`)
- **Dual-End Acoustic Fusion** cross-verification & far-end blind-zone recovery
- Atomic calibration manifests, compatibility invalidation, metadata-isolated WAV replay, Plotly builders, HTML report generation, Blind Verification Scorecard, and ZIP export

---

## Target Applications & Scientific Scope

- **Target Domains:** Residential & municipal plumbing blockage triage, HVAC ductwork inspection, underground/wall-embedded electrical conduit screening, industrial pneumatic & dry gas lines, and pre-excavation localization.
- **Current Scope:** Dry, air-filled straight pipes/ducts; single or dual-end obstruction localization outside extreme end-cap coupling regions; empirical occlusion severity (`Low` / `Moderate` / `High` / `Far-End Attenuation`); conservative quality gating.
- **Explicit Boundaries:** Not certified for industrial metrology, hairline wall cracks, liquid-filled pipes, or uncalibrated material/leak classification. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [STATUS.md](STATUS.md).

---

## References

- Angelo Farina, *Simultaneous Measurement of Impulse Response and Distortion with a Swept-Sine Technique*, AES 108th Convention (2000).
- *On the use of power reflection ratio and phase change to determine the geometry of a blockage in a pipe*, Applied Acoustics 87 (2015).
- `python-sounddevice` documentation: https://python-sounddevice.readthedocs.io/
- SciPy Signal Processing documentation: https://docs.scipy.org/doc/scipy/reference/signal.html

## License

MIT License — see [LICENSE](LICENSE).
