# Changelog

All notable releases of **ANTRAPHON** are documented in this file.

## [1.0.1] - 2026-11-29

### Fixed
- Cleanly formatted GitHub Release notes extraction via single-quoted tag annotations and `CHANGELOG.md`.

## [1.0.0] - 2026-11-29

### Added
- **Core Deterministic Acoustic Reflectometry Engine (`antraphon/`):**
  - Geometry-adaptive Farina Exponential Sine Sweep (ESS) excitation with signed self-convolution zero-lag normalization, `linear_chirp` fallback, and circular-duct plane-wave cutoff advisory.
  - Linear `fftconvolve` deconvolution, negative-lag 2nd/3rd nonlinear harmonic diagnostics, zero-phase Butterworth filter-before-crop (`sosfiltfilt`), positive-peak sub-sample fractional-delay alignment, pre-normalization `A5/A1` sweep drift monitoring, robust median/MAD aggregation, and short-window STFT mapping.
  - Signal-free short-pipe noise estimation preventing obstruction self-masking on short pipes (`<= 75 cm`).
  - Rigid-cap acoustic length anchoring (`t_pipe,0 = t_cap - 2L/c`), band-limited sidelobe suppression, tentative reverberation-multiple annotation (`p = 0`, `p = -S`), and strict 3-way quality gating (`anomaly_detected`, `no_detectable_anomaly`, `inconclusive`).
  - Always-on **Far-End Shadowing** attenuation and **`CHECK FAR END`** advisory (`>= 20%` attenuation) alongside dual-feature empirical **Occlusion Severity** (`Low` / `Moderate` / `High`).
  - **Dual-End Acoustic Fusion (`End A + End B`):** Coordinate-flipped bidirectional fusion (`x_A = L - x_B`) with threshold normalization, cross-verification spread (`Δ`), boundary recovery, and dual-obstruction / extended-span detection.
- **Multi-Platform Acquisition & Instrument Console:**
  - Native PortAudio CLI (`probe.py`) with WASAPI/Core Audio device discovery, `+6 dB` linearity self-test, calibration, scanning, metadata-isolated WAV replay, and labeled `synthetic-demo`.
  - Smartphone Full-Duplex HTTPS Web Audio companion (`phone_bridge.py`, `48 kHz` float32 PCM, `1.0–4.8 kHz` mobile-passband optimization, WebAudio AGC gain tolerance, 1-second **Coupling Quality Check**, and live desktop mirroring).
  - Daylight Swiss-instrument Streamlit console (`app.py`) with QR pairing, interactive Plotly **Acoustic X-Ray Pipe Profile**, **Differential Reflectogram**, **3-Panel Diagnostic Sheet**, **Dual-End Fusion**, **Multi-Scan Comparison**, **Blind Verification Scorecard**, printable **HTML Field Inspection Reports**, and portable **AI-Ready ZIP Bundles** (`FRONTIER_AI_PROMPT.txt` included).
- **Verification:**
  - 27 deterministic automated `pytest` tests and GitHub Actions CI.
  - Hardware-validated on a `50 cm × 25 mm` dry PVC pipe using iPhone WebAudio (`40.84 dB` peak direct cancellation, `0/3` empty-pipe false positives, `29.2 cm ± 0.36 cm` Low occlusion, `20.2 cm ± 1.44 cm` Moderate occlusion, and `37%` Far-End Attenuation detection).
