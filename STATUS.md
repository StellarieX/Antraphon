# ANTRAPHON Project Status

## Implemented

- **CLI Hardware Probe (`probe.py`):** `devices`, `selftest`, `record`, `calibrate`, `calibrate-cap`, `scan`, `replay`, and explicitly badged `synthetic-demo`.
- **Audio Layer (`antraphon/audio.py`):** WASAPI-preferred device discovery (deprioritizing Bluetooth and virtual/Continuity devices by default), explicit `check_input_settings`/`check_output_settings` negotiation, Core Audio automatic fallback recovery, multichannel mic-array preservation without silent downmixing, float32 WAV I/O, and two-level (`+6 dB`) linearity self-test.
- **Smartphone Full-Duplex Bridge (`phone_bridge.py`):** Local HTTPS Web Audio companion (`ScriptProcessorNode`, `48 kHz` float32 PCM, `1.0–4.8 kHz` mobile-passband default, fast `~2.2 s` short-pipe sweeps, main-screen 1-second **Coupling Quality Check**, synced **`CHECK FAR END`** advisory banner, and live mirroring to the desktop console).
- **Excitation & Scheduling (`antraphon/excitation.py`, `antraphon/config.py`):** Geometry-adaptive Farina ESS (`0.30 s` sweeps / `0.15 s` gaps for pipes $\le 75\text{ cm}$), signed self-convolution zero-lag normalization, `linear_chirp` fallback, plane-wave duct cutoff advisory, continuous duplex scheduling, and overlap-checked segmentation.
- **Core DSP (`antraphon/dsp.py`):** Linear `fftconvolve` deconvolution, negative-lag 2nd/3rd harmonic diagnostics, 2nd-order Butterworth filter-before-crop `sosfiltfilt`, positive-peak-preferred coarse + parabolic + bounded least-squares sub-sample fractional-delay alignment, backend-aware scalar gain bounds (`[0.08, 12.0]` for mobile WebAudio AGC vs. `[0.5, 2.0]` native PortAudio), pre-normalization `A5/A1` amplitude drift monitoring, outlier rejection, robust median/MAD aggregation, and rate-scaled short-window STFT mapping.
- **Detection, Severity & Dual-End Fusion (`antraphon/detection.py`, `antraphon/calibration.py`):** Signal-free short-pipe noise estimation (preventing self-masking), tightened rigid-cap anchor search, cap-anchored range conversion without double-subtracting standoff $S$, direct-origin fallback, band-limited sidelobe suppression, tentative `possible_reverberation_multiple` tagging ($p=0$, $p=-S$), always-on **Far-End Shadowing** & `CHECK FAR END` advisory ($\ge 20\%$ attenuation), dual-feature empirical **Occlusion Severity**, strict 3-way status gating, and **Dual-End Acoustic Fusion** (`fuse_bidirectional_scans`).
- **Console, Reports & Out-of-Pipeline AI Export (`app.py`, `antraphon/plots.py`, `antraphon/report.py`, `antraphon/storage.py`):** Daylight Swiss-instrument Streamlit console with QR pairing & live phone mirror, interactive Plotly **Acoustic X-Ray Pipe Profile** (masked near-end dead zone & far-end margin), hoverable **Differential Reflectogram**, **3-Panel Diagnostic Sheet**, **Dual-End Fusion** tab, **Multi-Scan Comparison**, **Blind Verification Scorecard** (live MAE & FP% tracking), printable HTML **Field Inspection Report**, and 1-click **AI-Ready ZIP Bundle** (`FRONTIER_AI_PROMPT.txt` bundled automatically).

## Software-Tested

- `python -m pytest -q`: **27 automated tests passing** covering 44.1/48 kHz range conversion, ESS harmonic separation, fast short-pipe sweep scheduling, fractional vs. integer alignment, WebAudio AGC gain scaling & polarity-inversion rejection, short-pipe non-self-masking detection, dual-feature occlusion severity, **Dual-End Acoustic Fusion** (cross-verification & near-exit recovery), mocked audio negotiation, atomic manifest persistence/invalidation, metadata-isolated WAV replay, interactive Plotly builders, printable HTML reports, Blind Verification Scorecard math, ZIP export, and offline AI fallback.
- `app.py`: verified via Streamlit `AppTest` with **0 exceptions** and **0 deprecation warnings**.
- `phone_bridge.py`: verified TLS startup, live iOS Safari full-duplex capture, `1s` coupling check, and live desktop mirroring.

## Hardware-Validated Results (Real `50 cm × 25 mm` Dry PVC Pipe, iPhone WebAudio @ `48 kHz`)

| Scan ID | Physical Condition | Verdict | Location (Spread) | Occlusion / Shadowing | Direct Cancellation | Sweeps |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `150617Z_077490` | Empty open pipe | `no_detectable_anomaly` | — | `Clear` (`0.0%`) | `24.3 dB` | `5/5` |
| `150633Z_1fcbf5` | Empty open pipe | `no_detectable_anomaly` | — | `Clear` (`6.7%`) | `26.5 dB` | `5/5` |
| `154357Z_93c83f` | Empty open pipe | `no_detectable_anomaly` | — | `Clear` | `18.6 dB` | `5/5` |
| `155727Z_7731eb` | Thin cloth ID-card strap | `anomaly_detected` | **`29.2 cm`** (`± 0.36 cm`, `7.7 σ`) | **`Low (Minor Discontinuity)`** | **`40.84 dB`** | `5/5` |
| `155110Z_6c0c12` | Rigid ballpoint pen (middle) | `anomaly_detected` | **`20.2 cm`** (`± 1.44 cm`, `12.6 σ`) | **`Moderate (Partial)`** | **`31.05 dB`** | `5/5` |
| `160432Z_ad6650` | Rigid pen near far end (~40 cm) | `no_detectable_anomaly` | Far-end zone | **`Far-End Attenuation (37%)` — `CHECK FAR END`** | `22.24 dB` | `5/5` |
| `150514Z_36c035` | Shifted phone fixture (coupling fault) | `inconclusive` | `null` | `RETRY` (honestly rejected) | Rejected | `0/5` |

## Pending Physical Validation

1. Log a high-occlusion rigid/crumpled plug (`High (Substantial Blockage)`) and a live **Dual-End Fusion** pair (`End A` + `End B`) with a **Far-End Rigid Cap Anchor** (`cap_valid: true`) in the Blind Verification Scorecard to complete a full 8-trial ruler-verified MAE table.
2. Validate native Windows WASAPI capture (`probe.py selftest` → `calibrate` → `scan`) on a Windows host.
