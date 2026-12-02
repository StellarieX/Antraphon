# ANTRAPHON Project Status

## Implemented

- **CLI Hardware Probe (`probe.py`):** `devices`, `selftest`, `record`, `calibrate`, `calibrate-cap`, `scan`, `replay`, and explicitly badged `synthetic-demo`.
- **Audio Layer (`antraphon/audio.py`):** WASAPI-preferred device discovery (deprioritizing Bluetooth and virtual/Continuity devices by default), explicit `check_input_settings`/`check_output_settings` negotiation, Core Audio automatic fallback recovery, multichannel mic-array preservation without silent downmixing, float32 WAV I/O, and two-level (`+6 dB`) linearity self-test.
- **Smartphone Full-Duplex Bridge (`phone_bridge.py`):** Local HTTPS Web Audio companion (`ScriptProcessorNode`, `48 kHz` float32 PCM, `1.0–4.8 kHz` mobile-passband default, `0.55 s` hands-off start delay eliminating button-tap transients, fast `~2.2 s` short-pipe sweeps, main-screen 1-second **Coupling Quality Check**, synced **`CHECK NEAR END` / `CHECK FAR END`** advisory banners, and live mirroring to the desktop console).
- **Excitation & Scheduling (`antraphon/excitation.py`, `antraphon/config.py`):** Geometry-adaptive Farina ESS (`0.30 s` sweeps / `0.15 s` gaps for pipes $\le 75\text{ cm}$), signed self-convolution zero-lag normalization, `linear_chirp` fallback, plane-wave duct cutoff advisory, continuous duplex scheduling, and overlap-checked segmentation.
- **Core DSP (`antraphon/dsp.py`):** Linear `fftconvolve` deconvolution, negative-lag 2nd/3rd harmonic diagnostics, 2nd-order Butterworth filter-before-crop `sosfiltfilt`, positive-peak-preferred coarse + parabolic + bounded least-squares sub-sample fractional-delay alignment, backend-aware scalar gain bounds (`[0.08, 12.0]` for mobile WebAudio AGC vs. `[0.5, 2.0]` native PortAudio), `12.0 dB` direct-cancellation floor, `5/5` (`>= 0.85`) WebAudio sweep agreement requirement, pre-normalization `A5/A1` amplitude drift monitoring, outlier rejection, robust median/MAD aggregation, and rate-scaled short-window STFT mapping.
- **Detection, Severity & Dual-End Fusion (`antraphon/detection.py`, `antraphon/calibration.py`):** Signal-free short-pipe noise estimation (preventing self-masking), standing-wave plateau guard (`median/max >= 0.78`), bounded prominence `wlen` (`6 × Δx_nominal`), tightened rigid-cap anchor search, cap-anchored range conversion without double-subtracting standoff $S$, direct-origin fallback, band-limited sidelobe suppression, amplitude-guarded `possible_reverberation_multiple` tagging ($p=0$, $p=-S$, `<= 0.75 × primary`), always-on **Far-End Shadowing**, **Near-End Dead-Zone Disambiguation** (`CHECK NEAR END` vs. `CHECK FAR END`), dual-feature empirical **Occlusion Severity**, four-outcome status gating, and **Dual-End Acoustic Fusion** (`fuse_bidirectional_scans`).
- **Console, Reports & Out-of-Pipeline AI Export (`app.py`, `antraphon/plots.py`, `antraphon/report.py`, `antraphon/storage.py`):** Daylight Swiss-instrument Streamlit console with QR pairing & live phone mirror, interactive Plotly **Acoustic X-Ray Pipe Profile** (persisted `far_end_start_cm` mask + near-end dead zone), hoverable **Differential Reflectogram**, **3-Panel Diagnostic Sheet**, **Dual-End Fusion** tab, **Multi-Scan Comparison**, **Field Verification Scorecard** (localization MAE, false positives, misses and unresolved outcomes), printable HTML **Field Inspection Report**, and 1-click **AI-Ready ZIP Bundle** (`FRONTIER_AI_PROMPT.txt` bundled automatically).

## Software-Tested

- `python -m pytest -q`: automated tests covering 44.1/48 kHz range conversion, ESS harmonic separation, fast short-pipe sweep scheduling, wide-pipe plane-wave clamping, temperature-compensated baseline resampling, fractional vs. integer alignment, scale-invariant direct cancellation depth, WebAudio AGC gain scaling & `5/5` sweep agreement, polarity-inversion rejection, short-pipe non-self-masking detection, `12.0 dB` cancellation & standing-wave plateau guards, `anomaly_suspected` boundary disambiguation, dual-feature occlusion severity, **Dual-End Acoustic Fusion** (including incomplete/suspected end guards), pure-Python TLS rotation, Bearer pairing auth, WebAudio `/api/status` sync, stalled-driver timeout protection, corrupt verification-log backup preservation, restricted vision-model hypothesis selection, mocked audio negotiation, atomic manifest persistence/invalidation, metadata-isolated WAV replay, interactive Plotly builders, printable HTML reports, and ZIP export.
- `app.py`: Streamlit `AppTest` covers headless replay, synthetic provenance, and stereo calibration and scanning.
- `phone_bridge.py`: verified TLS startup, live iOS Safari full-duplex capture, `1s` coupling check, `0.55 s` hands-off start delay, and live desktop mirroring.

## Hardware-Validated Results (18 Real Runs — `50 cm × 25 mm` Dry PVC Pipe, iPhone WebAudio @ `48 kHz`)

Recorded results from the original 18-run hardware campaign, methodology notes, and waveform plots are documented in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Group | Runs | Key Observed Outcomes (Replayed on Current `HEAD`) |
| :--- | :---: | :--- |
| **Clean Empty Controls** | `5` | `3/5` `no_detectable_anomaly` (**`0/5` internal false positives**; `3/5` `Clear`, `1/5` `anomaly_suspected` Far-End Change Noted, `1/5` gated `inconclusive` at `11.30 dB` under `alpha=0.163`; `11.30–30.25 dB` cancel) |
| **Interior Obstructions** | `5` | `4/4` quality-passing localized (`13.71 cm` `17.6 σ`, `18.77 cm` `6.2 σ`, `20.21 cm` `12.6 σ` `30.67 dB`, `29.23 cm` `7.7 σ` **`41.27 dB`** cancel); `1` gated `inconclusive` (`11.85 dB < 12.0 dB`) |
| **Near-End Dead Zone** | `2` | `2/2` flagged **`CHECK NEAR END`** — `~3 cm` plastic plug (**`95.5%`** far-end attenuation, `13.2 σ`) & `~5 cm` dense block (`15.5 σ` @ `~6.1 cm`) |
| **Far-End Exit Zone** | `3` | `3/3` flagged **`CHECK FAR END`** — `36.8%` & `41.0%` far-end attenuation + `10.1 σ` exit-zone change |
| **Fault Rejection Gates** | `3` | `3/3` honestly rejected as `inconclusive` (`RETRY`) — shifted fixture (`0/5` sweeps), standing-wave ring (`11.28 dB`), Sweep-0 tap (`4/5` agreement) |

## Pending Physical Validation

1. Collect a multi-point **ruler-verified blind localization benchmark** (`3–4` interior positions with exact front-face ruler distances and rigid-cap acoustic length anchoring `cap_valid: true`) plus a live **Dual-End Fusion** (`End A` + `End B`) pair to log formal localization MAE in the Field Verification Scorecard.
2. Validate native Windows WASAPI capture (`probe.py selftest` → `calibrate` → `scan`) on a Windows host.
