# ANTRAPHON Project Status

## Implemented

- **CLI Hardware Probe (`probe.py`):** `devices`, `selftest`, `record`, `calibrate`, `calibrate-cap`, `scan`, `replay`, and labeled `synthetic-demo`.
- **Audio Layer (`antraphon/audio.py`):** WASAPI-preferred device discovery (deprioritizing Bluetooth and Continuity/virtual devices by default), explicit `check_input_settings`/`check_output_settings` negotiation, multichannel mic-array preservation without silent downmixing, duplex-open fallback recovery, raw float32 WAV I/O, and two-level (`+6 dB`) integrity self-test.
- **Phone Full-Duplex Bridge (`phone_bridge.py`):** Local HTTPS Web Audio companion enabling an iPhone/smartphone to act as both speaker and microphone (`48 kHz` float32 PCM, `echoCancellation: false`), streaming directly to the local ANTRAPHON DSP engine and mirroring scans to the desktop dashboard.
- **Excitation & Scheduling (`antraphon/excitation.py`):** Farina exponential sine sweep (ESS) with normalized self-convolution inverse filter, `linear_chirp` fallback, circular-duct cutoff advisory, continuous multi-sweep duplex scheduling, and overlap-checked segmentation.
- **Core DSP (`antraphon/dsp.py`):** Linear `fftconvolve` deconvolution, negative-lag 2nd/3rd harmonic diagnostics, 2nd-order Butterworth filter-before-crop `sosfiltfilt`, coarse + parabolic + bounded least-squares fractional-delay alignment, pre-normalization `A5/A1` amplitude drift monitoring, outlier rejection, robust median/MAD aggregation, and rate-scaled short-window STFT mapping.
- **Detection & Quality Gates (`antraphon/detection.py`, `antraphon/config.py`):** Geometry-adaptive short-pipe preset (`DetectionConfig.for_geometry`, tightening direct alignment to `±0.45 ms` and STFT to `nperseg=32` for pipes $\le 75\text{ cm}$), cap-anchored range conversion without double-subtracting standoff $S$, direct-origin fallback, band-limited sidelobe suppression, far-end-only rejection, tentative `possible_reverberation_multiple` annotation for $p=0$ and $p=-S$, per-sweep repeatability checks, and strict 3-way status (`anomaly_detected`, `no_detectable_anomaly`, `inconclusive`).
- **Calibration & Storage (`antraphon/calibration.py`, `antraphon/storage.py`):** Atomic `runs/active_calibration.json` manifest with schema version and waveform SHA-256, immutable calibration files, device re-enumeration and compatibility validation, cap-to-open compatibility guard, metadata-isolated WAV replay, `latest_scan.json` mirror pointer, and portable ZIP bundle export.
- **Visualizations & Multimodal Diagnostics (`antraphon/plots.py`, `antraphon/diagnostics.py`):** Exportable signed reflectogram, differential reflectogram, distance-frequency STFT map, scaled pipe schematic, composite 3-panel diagnostic sheet with explicit `LIVE`/`REPLAY`/`SYNTHETIC` badges, optional Gemini/OpenAI vision adapter configured exclusively via environment variables with strict JSON schema validation, and deterministic offline fallback.
- **Dashboard (`app.py`, `.streamlit/config.toml`):** Clean daylight instrument UI using the unmodified `assets/ANTRAPHON_Logo.png` asset, automatic local audio fallback on PortAudio errors, QR code pairing and live mirror for phone scans, opt-in AI upload controls with scan-ID caching, and ZIP export.

## Software-Tested

- `python -m pytest -q`: **21 automated tests passing** covering 44.1/48 kHz range conversion, ESS self-convolution and harmonic separation, fractional vs. integer alignment, pre-normalization sweep drift, reverberation multiples with/without standoff, arbitrary latency shifts, polarity preservation, far-end-only rejection, empty-pipe/clipping/silence/SNR/calibration quality gates, short 50 cm / 20 mm pipe localization (`20`, `25`, `35 cm`), `linear_chirp` fallback under moderate seeded noise, continuous vs. isolated segmentation, STFT window footprints, mocked stereo/mic-array negotiation and duplex fallback, two-level self-test, cross-process manifest persistence/invalidation, isolated replay, ZIP export, and AI error/malformed-JSON fallback.
- `probe.py devices`, `probe.py synthetic-demo`, and `probe.py replay`: verified end-to-end CLI execution, PNG rendering, and ZIP export.
- `app.py`: verified via Streamlit `AppTest` with zero exceptions.
- `phone_bridge.py`: verified TLS startup, HTML serving, schedule binary streaming, and live phone upload handling.

## Hardware Observations (Partial Physical Testing)

- **Empty-pipe iPhone WebAudio calibration (50 cm × 20 mm PVC pipe, 1–8 kHz ESS, 48 kHz):** Achieved `5/5` kept sweeps, `43.58 dB` direct SNR, `27.21 dB` median direct-window cancellation, and `+1.78 dB` sweep drift (`cal_20261128T140954Z_4d910402`).
- **Quality gate verification on real hardware:** An earlier live scan (`scan_live_20261128T135544Z_ace807`) exhibited `-25.72 dB` adaptive attenuation across sweeps; the quality gate rejected all 5 sweeps and reported `inconclusive` rather than fabricating a location estimate.

## Pending Physical Validation

1. Complete blind rigid-stopper localization trials at 2–3 well-separated positions (`18–38 cm` on the 50 cm pipe) with rigid-cap anchor attached, logging measured vs. predicted errors per `DEMO_CHECKLIST.md`.
2. Run 5 independent empty-pipe scans to measure empirical false-positive rate.
3. Validate native Windows WASAPI capture (`probe.py selftest` -> `calibrate` -> `scan`) on the target Windows host.
