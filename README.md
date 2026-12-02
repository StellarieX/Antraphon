<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/ANTRAPHON_Logo_dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/ANTRAPHON_Logo_light.png" />
    <img src="assets/ANTRAPHON_Logo_light.png" alt="ANTRAPHON" width="400" />
  </picture>
</p>

<p align="center">
  <strong>Listen beyond the visible.</strong><br />
  Software-defined acoustic sensing and non-destructive pipe reflectometry using commodity smartphone and laptop audio hardware.
</p>

<p align="center">
  <a href="#empirical-hardware-validation">Hardware Benchmarks</a> •
  <a href="docs/BENCHMARKS.md">Full 18-Run Ledger</a> •
  <a href="#key-capabilities">DSP &amp; Architecture</a> •
  <a href="#dual-end-acoustic-fusion">Dual-End Fusion</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#automated-tests">Automated Tests</a>
</p>

---

## Overview

**ANTRAPHON** is an offline-first, software-defined non-destructive testing (NDT) acoustic reflectometry instrument for dry, air-filled pipes, HVAC ducts, and electrical conduits. While industrial acoustic reflectometers, CCTV crawlers, and ultrasonic NDT rigs require dedicated hardware and specialized deployment, ANTRAPHON repurposes existing smartphone (`48 kHz` full-duplex Web Audio over local HTTPS) or laptop speakers and microphones at **`$0` incremental dedicated sensor cost**.

In a **~2.2-second acoustic acquisition after calibration**, ANTRAPHON transmits a band-limited **Farina Exponential Sine Sweep (ESS)**, performs linear inverse-filter deconvolution, cancels the direct speaker-to-microphone blast by up to **41.3 dB** via sub-sample fractional-delay alignment, subtracts an empty-pipe baseline, renders computational acoustic imaging (**Acoustic X-Ray Pipe Profile**, signed/differential reflectograms, STFT distance-frequency maps, and **Dual-End Acoustic Fusion**), and exports self-contained printable **HTML Field Inspection Reports** plus portable **AI-Ready Diagnostic ZIP Bundles**.

### Core Engineering Principles
- **Deterministic Offline-First Edge Signal Processing:** All excitation synthesis, deconvolution, fractional alignment, signal-free noise estimation, peak validation, far-end shadowing, near-end dead-zone disambiguation, and dual-end fusion execute 100% locally with zero cloud dependencies.
- **Uncertainty-Aware Reliability Gates:** A scan reports `anomaly_detected`, `anomaly_suspected`, `no_detectable_anomaly`, or `inconclusive`. Boundary evidence uses `anomaly_suspected` and withholds the distance estimate. A quality-gate failure uses `inconclusive`.
- **Evidence-Constrained Multimodal AI-Ready Workflow:** Exported diagnostic bundles (`ai_packet.json`, 3-panel `diagnostic_sheet.png`, `pipe_schematic.png`, `raw.wav`, `inspection_report.html`, and `FRONTIER_AI_PROMPT.txt`) keep deterministic DSP measurements strictly authoritative while enabling physics-grounded external multimodal interpretation.

---

## Empirical Hardware Validation

Evaluated across **18 real hardware runs** on a **`50.0 cm × 25.0 mm` ID dry PVC pipe** at `25 °C` (`c ≈ 346.5 m/s`, `48 kHz`, `1.0–4.8 kHz` ESS, nominal spatial resolution `4.56 cm`) using an iPhone over local HTTPS (`phone_bridge.py`) mirrored live to macOS. See [**`docs/BENCHMARKS.md`**](docs/BENCHMARKS.md) for the complete 18-run replay-verified ledger and uncertainty methodology.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks_minimal_dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks_minimal_light.png" />
    <img src="docs/assets/benchmarks_minimal_light.png" alt="ANTRAPHON Empirical Hardware Benchmarks" width="100%" />
  </picture>
</p>

| Validation Category (Runs) | Real Physical Objects Tested | Deterministic Verdict | Observed Measurement (Repeatability Spread) | Relative Severity / Advisory | Direct Cancellation | Sweeps Kept |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| **Empty Controls (5 runs)** | Empty open pipe | `no_detectable_anomaly` (`3/5`) / `anomaly_suspected` (`1/5`) / `inconclusive` (`1/5`) | **`0 / 5` internal false positives** | `3/5 Clear` · `1/5 Far-End Change Noted` · `1/5` gated (`11.30 dB` gain drop) | `11.3 – 30.3 dB` | `5 / 5` |
| **Near-End Dead Zone (2 runs)** | Plastic plug (`~3 cm`), dense block (`~5 cm`) | `anomaly_suspected` | **`95.5%` far-end attenuation** / **`15.5 σ`** @ `~6.1 cm` | **`CHECK NEAR END`** (Dead-Zone Disambiguation) | `14.0 – 15.6 dB` | `5 / 5` |
| **Interior Mid-Pipe (4 runs)** | Ballpoint pen (3 runs), dense snack block (1 gated `inconclusive`) | `anomaly_detected` (`3/4`) / `inconclusive` (`1/4` @ `11.85 dB`) | **`13.7 cm`**, **`18.8 cm`** (`2.17 cm`), **`20.2 cm`** (`1.44 cm`) | **`Moderate (Partial)`** (`6.2 σ – 17.6 σ`) | `11.9 – 30.7 dB` | `5 / 5` |
| **Low-Profile Interior (1 run)** | Thin fabric ID-card lanyard strap | `anomaly_detected` | **`29.2 cm`** (`0.36 cm` spread, `7.7 σ`) | **`Low (Minor Discontinuity)`** | **`41.27 dB`** | `5 / 5` |
| **Far-End Exit Zone (3 runs)** | Pen near exit (`~40 cm`), ID strap + metal hook, pen at exit | `anomaly_suspected` | **`36.8%`** & **`41.0%`** far-end drop / `10.1 σ` exit diff | **`CHECK FAR END`** (Far-End Attenuation / Change) | `21.5 – 25.9 dB` | `5 / 5` |
| **Fault Rejection Gates (3 runs)** | Shifted fixture, standing-wave ring (`11.3 dB`), Sweep-0 tap | `inconclusive` | `null` (honestly rejected, `0` false positives) | **`RETRY`** (`0/5` sweeps, `<12 dB` cancel, or `<5/5` agreement) | `Gated` | `0/5 – 5/5` |

> **Methodology note:** Repeatability spread (`max−min` across sweeps) is reported separately from nominal spatial resolution (`4.56 cm`) and independently ruler-verified localization accuracy; see [docs/BENCHMARKS.md](docs/BENCHMARKS.md#4-scientific-boundaries--uncertainty-notes).

---

## Key Capabilities

| Layer | Engineering Implementation |
| :--- | :--- |
| **Excitation & Acoustic Physics** | Geometry-adaptive **Farina Exponential Sine Sweep (ESS)** ($K = T / \ln(f_2/f_1)$; fast `0.30 s` sweeps / `~2.2 s` total capture for short pipes $\le 75\text{ cm}$) with signed self-convolution zero-lag normalization, `linear_chirp` fallback, plane-wave circular-duct first-mode cutoff advisory ($f_c = 1.841 c / (\pi D)$), and overlap-checked continuous duplex scheduling. |
| **Multi-Platform Acquisition** | Native full-duplex PCM via `sounddevice` (PortAudio, WASAPI-preferred on Windows, Core Audio auto-fallback on macOS), explicit channel/rate negotiation, multichannel mic-array preservation, `+6 dB` linearity self-test, plus an HTTPS **Smartphone Full-Duplex Web Audio Bridge** (`phone_bridge.py`, `ScriptProcessorNode` `48 kHz` float32 PCM, `1.0–4.8 kHz` mobile-passband optimization, WebAudio AGC gain tolerance, and 1-second live **Coupling Quality Check**). |
| **Core DSP Engine** | Linear `fftconvolve` deconvolution, negative-lag 2nd/3rd nonlinear harmonic separation diagnostics, 2nd-order Butterworth zero-phase filter-before-crop (`sosfiltfilt`), positive-peak-preferred coarse + parabolic + bounded least-squares **sub-sample fractional-delay alignment**, pre-normalization `A5/A1` sweep drift check, outlier rejection, robust median/MAD aggregation, and rate-scaled short-window **STFT distance-frequency mapping**. |
| **Detection, Severity & Fusion** | Signal-free short-pipe noise estimation (preventing obstruction self-masking), rigid-cap acoustic length anchoring ($t_0 = t_{\text{cap}} - 2L/c$, zero double standoff subtraction), band-limited Gibbs sidelobe suppression, tentative reverberation-multiple annotation ($p=0$, $p=-S$), always-on **Far-End Shadowing** attenuation & dual-feature **Occlusion Severity** (`Low` / `Moderate` / `High` / `Far-End Attenuation`), and **Dual-End Acoustic Fusion** (`End A + End B`). |
| **Instrument Console & Reports** | Daylight Swiss-instrument Streamlit console (`app.py`) with QR pairing & 2-second live mobile mirror, interactive Plotly **Acoustic X-Ray Pipe Profile** (masked near-end dead zone & far-end margin), hoverable **Differential Reflectogram**, **3-Panel Diagnostic Sheet**, **Dual-End Fusion**, **Multi-Scan Comparison**, **Field Verification Scorecard** (localization MAE, false positives, misses, and unresolved outcomes), 1-click printable **HTML Field Inspection Report**, and portable **AI-Ready ZIP Bundle** (`FRONTIER_AI_PROMPT.txt` included). |

---

## Dual-End Acoustic Fusion

Single-ended acoustic reflectometry inherently has a near-end speaker-to-microphone dead zone (`0–9 cm`) and a far-end open-termination margin (`43–50 cm` on a `50 cm` pipe). ANTRAPHON’s **Dual-End Acoustic Fusion** (`fuse_bidirectional_scans` in `antraphon/detection.py`) combines a scan from **End A** (`0 → L`) with an opposite-end scan from **End B** (coordinate-flipped via $x_A = L - x_B$ and threshold-normalized):

Calibrate separately at each end. Label both scans with the same inspection ID and select opposite pipe ends in the desktop console or phone settings. For CLI scans use `--inspection-id <ID> --pipe-end A` or `--pipe-end B`. Use a new ID if the pipe or its contents change. Older unlabeled archives remain available for individual inspection and replay.

- **Cross-verification:** Independent mid-pipe reflections that agree produce a fused position and an agreement difference $\Delta = |x_A - (L - x_B)|$.
- **Coverage:** The union of both measured regions can extend coverage. The console reports direct coverage and overlap separately and scopes a clear result to measured regions.
- **Separated peaks:** Widely separated positions are consistent with two obstructions or a single extended object and require physical verification.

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
├── tests/                     # Deterministic pytest unit and integration tests
├── docs/
│   ├── ARCHITECTURE.md        # DSP mathematics, noise estimation, Dual-End Fusion & safety boundaries
│   ├── BENCHMARKS.md          # Complete 18-run empirical hardware benchmark ledger & methodology
│   └── assets/
│       ├── benchmarks_minimal_dark.png   # Minimal transparent waveforms (dark mode)
│       └── benchmarks_minimal_light.png  # Minimal transparent waveforms (light mode)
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

## Product Website

The [product site](docs/index.html) includes an interactive scan walkthrough and an explorer for the 18 hardware benchmark runs. Serve it locally from the project root:

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in a browser.

After installing the project dependencies, run `python -m docs.generate_echo_demo` from the repository root to regenerate the website’s reflectogram from Antraphon’s deterministic simulator and DSP.

### Deploy the product site on Vercel

Import [StellarieX/Antraphon](https://github.com/StellarieX/Antraphon) in Vercel and keep the **Root Directory** at the repository root. [vercel.json](vercel.json) serves the static site from `docs/` and skips the install and build steps. The Streamlit instrument runs locally for audio capture.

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
python phone_bridge.py --host YOUR_LAPTOP_IP --port 8502
```
1. Replace `YOUR_LAPTOP_IP` with the laptop's IPv4 address on a network it shares with the phone. Use a personal hotspot if campus Wi-Fi isolates devices. Open `http://localhost:8501` on the laptop and scan the current private pairing QR code. The phone needs to trust the bridge certificate in `runs/.certs/phone_server.crt`. Trust the replacement certificate if the address changes or the bridge renews it.
2. Rest the smartphone and dry open pipe (`50 cm × 25 mm` default) on a flat surface (`~5 mm` gap) and tap **Check Coupling Quality** (`> 25 dB` SNR, zero clipping).
3. Tap **1. Calibrate Empty Pipe** (optionally hold a flat rigid card/book over the far end and tap **Attach Far-End Rigid Cap Anchor**).
4. Insert an obstruction and tap **2. Scan Pipe** — the **Acoustic X-Ray**, **Differential Reflectogram**, **3-Panel Diagnostic Sheet**, and **Summary & Export** update live on the laptop.
5. For near-end or far-end obstructions (or cross-verification), scan from the opposite end and open the **Dual-End Fusion** tab.

For live scans, the sweep end is limited to 80% of the first higher-order cutoff for the entered diameter. A narrower usable band reduces nominal spatial resolution. Recalibrate when the current temperature differs by 2 °C or more or the baseline is older than 24 hours. For CLI scans, pass `--temp-c` with the current pipe-air temperature.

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
- `raw.wav` (archival float32 PCM) and `baseline_snapshot.npz` (the baseline arrays needed to replay)
- `FRONTIER_AI_PROMPT.txt` (physics-grounded, evidence-constrained analysis prompt)

Extract the ZIP and pass the extracted directory to `python probe.py replay --wav <directory>`. The capture waveform configuration, baseline temperature, and acquisition identity travel with the bundle. The desktop console can replay archived scans and mirror the phone even when the host lacks a usable native audio pair.

For separate multimodal review, attach the ZIP and its prompt to the model of your choice. With optional CLI vision API access (`.env.example`), the model selects from predefined hypotheses and verification steps. The DSP supplies the verdict and measured location.

---

## Automated Tests

```bash
python -m pytest -q
```

Runs deterministic automated tests without audio hardware, covering:
- `44.1 kHz` / `48 kHz` lag-to-distance & cap-anchored range conversion (no double standoff subtraction)
- Farina ESS self-convolution zero-lag normalization & negative-lag 2nd/3rd harmonic separation
- Fractional-delay alignment vs. integer alignment, positive-peak preference & true polarity-inversion rejection
- WebAudio AGC scalar gain tolerance (`[0.08, 12.0]`) vs. strict desktop bounds (`[0.5, 2.0]`) & `5/5` WebAudio sweep agreement
- Short-pipe (`50 cm × 25 mm`) signal-free noise estimation, `12.0 dB` cancellation floor & standing-wave plateau rejection
- Dual-feature occlusion severity, near-end dead-zone disambiguation (`CHECK NEAR END`), far-end shadowing (`CHECK FAR END`), reverberation-multiple guard (`p=0`, `p=-S`, amplitude `<= 0.75 × primary`)
- **Dual-End Acoustic Fusion** cross-verification & boundary blind-zone mitigation
- Atomic calibration manifests, compatibility invalidation, metadata-isolated WAV replay, Plotly builders, HTML report generation, Blind Verification Scorecard, and ZIP export

---

## Target Applications & Scientific Scope

- **Target Domains:** Residential & municipal plumbing blockage triage, HVAC ductwork inspection, underground/wall-embedded electrical conduit screening, industrial pneumatic & dry gas lines, and pre-excavation localization.
- **Current Scope:** Bench evidence comes from one 50 cm × 25 mm dry PVC pipe. Localization accuracy, cross-session repeatability, other diameters, and installed networks need separate validation. Sweep spread measures within-capture repeatability. The occlusion labels describe acoustic evidence, with blockage area still to be calibrated.
- **Explicit Boundaries:** Not certified for industrial metrology, hairline wall cracks, liquid-filled pipes, or uncalibrated material/leak classification. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [STATUS.md](STATUS.md).

---

## References

- Angelo Farina, *Simultaneous Measurement of Impulse Response and Distortion with a Swept-Sine Technique*, AES 108th Convention (2000).
- *On the use of power reflection ratio and phase change to determine the geometry of a blockage in a pipe*, Applied Acoustics 87 (2015).
- `python-sounddevice` documentation: https://python-sounddevice.readthedocs.io/
- SciPy Signal Processing documentation: https://docs.scipy.org/doc/scipy/reference/signal.html

## License

MIT License — see [LICENSE](LICENSE).
