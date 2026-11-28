# ANTRAPHON Architecture & DSP Specification

## 1. System Overview

ANTRAPHON decouples deterministic acoustic non-destructive testing (NDT) signal processing (`antraphon/`) from acquisition and operator interfaces (`probe.py`, `app.py`, `phone_bridge.py`) and out-of-pipeline/optional multimodal interpretation (`antraphon/diagnostics.py`, `FRONTIER_AI_PROMPT.txt`).

```text
  Native PortAudio (WASAPI / Core Audio)  OR  Smartphone HTTPS Web Audio (48 kHz float32 PCM)
                                     │
                                     ▼
  antraphon/excitation.py   ── Geometry-adaptive Farina ESS / linear chirp, duplex schedule, segmenter
                                     │
                                     ▼
  antraphon/dsp.py          ── Linear fftconvolve, 2nd/3rd harmonic check, zero-phase sosfiltfilt,
                                     │  positive-peak sub-sample fractional alignment, WebAudio AGC scaling,
                                     │  A5/A1 sweep drift check, median/MAD aggregation, short-window STFT
                                     ▼
  antraphon/calibration.py  ── Atomic active_calibration.json + immutable open & rigid-cap .npz/.wav
                                     │
                                     ▼
  antraphon/detection.py    ── Signal-free short-pipe noise floor, cap-anchored range mapping,
                                     │  sidelobe & reverberation guards, always-on far-end shadowing,
                                     │  empirical occlusion severity, quality gates & Dual-End Acoustic Fusion
                                     │
                                     ├──▶ antraphon/plots.py      ── Interactive Plotly X-Ray, Fusion & Matplotlib sheets
                                     ├──▶ antraphon/report.py     ── Self-contained printable HTML Field Inspection Report
                                     ├──▶ antraphon/storage.py    ── curves.npz, scorecard log, isolated replay & AI ZIP
                                     └──▶ antraphon/diagnostics.py── Authoritative JSON packet + offline/optional vision adapter
```

## 2. Acoustic Physics & Excitation (`excitation.py`, `config.py`)

### Farina Exponential Sine Sweep (ESS)

For sweep duration $T$, sample rate $f_s$, and frequency band $[f_1, f_2]$:

$$K = \frac{T}{\ln(f_2 / f_1)}, \qquad x(t) = w(t)\,\sin\!\left(2\pi f_1 K\left(e^{t/K} - 1\right)\right)$$

$$x_{\text{inv}}[n] = \frac{x[N - 1 - n]\,e^{-n/(f_s K)}}{P_{\text{self}}}$$

where $w(t)$ is a cosine fade taper (`10–15 ms`) and $P_{\text{self}}$ is the signed peak of the linear self-convolution $\text{fftconvolve}(x, x_{\text{inv,raw}})$ at its measured peak index `zero_lag_index`. Normalizing by the signed peak guarantees that a positive unit impulse convolves to $+1.0$ at lag `0`, preserving physical reflection polarity.

### Plane-Wave Cutoff, Passband & Nominal Spatial Resolution

In a circular air-filled duct of inner diameter $D$ (meters) with dry-air sound speed $c = 331.3 + 0.606\,T_{\text{C}}$:

$$f_{\text{cutoff}} = \frac{1.841\,c}{\pi D}, \qquad \Delta x_{\text{nominal}} \approx \frac{c}{2 (f_2 - f_1)}$$

- For a **`25 mm` ID** pipe at `25 °C` ($c \approx 346.5\text{ m/s}$), $f_{\text{cutoff}} \approx 8.12\text{ kHz}$, keeping both desktop sweeps (`1–6.4 kHz`) and smartphone Web Audio sweeps (`1.0–4.8 kHz`, matching the empirical `~4.8 kHz` mobile browser microphone passband) strictly within the pure plane-wave regime.
- At `1.0–4.8 kHz` (`3.8 kHz` effective bandwidth), $\Delta x_{\text{nominal}} \approx 4.56\text{ cm}$ with fast `0.30 s` sweeps (`~2.2 s` total 5-sweep capture) for pipes $\le 75\text{ cm}$.

## 3. Deconvolution, Fractional Alignment & AGC Handling (`dsp.py`, `config.py`)

1. **Per-sweep linear deconvolution:** Continuous multi-sweep captures are sliced using exact transmit onset indices (rejecting overlapping schedules). Each slice is deconvolved independently via `scipy.signal.fftconvolve(segment, x_inv, mode="full")` on an explicit lag axis corrected for `zero_lag_index` and local pre-roll.
2. **Harmonic separation diagnostics:** In weakly nonlinear acoustic chains, $k$-th order distortion arrives at negative lag $-K \ln(k)$ ahead of the linear response; ANTRAPHON inspects 2nd and 3rd harmonic windows as diagnostic indicators.
3. **Filter-before-crop:** A 2nd-order Butterworth zero-phase bandpass (`sosfiltfilt`, effective 4th order) is applied to the full padded deconvolved response before cropping to the pipe window, preventing edge artifacts and minimizing Gibbs sidelobe ringing.
4. **Positive-peak sub-sample fractional-delay alignment:** Each sweep is aligned to the reference direct-coupling window (`±0.45 ms` on short pipes $\le 75\text{ cm}$) using cross-correlation (preferring the strong positive correlation peak to prevent carrier half-cycle polarity flips while still catching genuine inversions), 3-point parabolic interpolation, and bounded scalar least-squares refinement via a zero-padded FFT phase ramp (`y[n] = x(n - delta)`).
5. **Backend-aware scalar gain bounds & sweep agreement:** Direct-window scalar gain $\alpha = \frac{d_{\text{aligned}} \cdot d_{\text{ref}}}{d_{\text{ref}} \cdot d_{\text{ref}}}$ uses tight bounds `[0.5, 2.0]` on native PortAudio captures and widened scalar bounds `[0.08, 12.0]` on `WebAudio-Safari` captures to tolerate non-disableable mobile AGC level steps while enforcing strict waveform shape correlation ($\ge 0.70$), positive polarity, a direct-window cancellation floor ($\ge 12.0\text{ dB}$), and `5/5` (`>= 0.85`) sweep agreement on mobile WebAudio captures (paired with a `0.55 s` hands-off start delay in `phone_bridge.py` to prevent button-tap transients).
6. **Pre-normalization sweep drift monitoring:** Raw direct-path peaks are compared across repetitions ($\text{drift}_{\text{dB}} = 20\log_{10}(A_5 / A_1)$) to flag adaptive echo suppression, AGC ramping, or fixture movement.

## 4. Noise Estimation, Detection, Shadowing & Dual-End Fusion (`detection.py`)

### Signal-Free Short-Pipe Noise Floor & Standing-Wave Guards
- On short pipes ($\text{internal span} \le 75\text{ cm}$), a real obstruction and its band-limited pulse can occupy a large fraction of the interior window (`9–43 cm`), causing interior-window MAD estimates to treat the reflection itself as noise (self-masking). ANTRAPHON therefore estimates `noise_sigma` strictly from signal-free sources on short pipes: empty-pipe `baseline_mad`, current-scan sweep-to-sweep `scan_agg.mad`, pre-arrival differential quiet window (`time_s < -1.5 ms`), and late tail (`x > L + 20 cm`).
- **Standing-wave plateau guard:** If the internal differential envelope forms an elevated flat plateau (`median / max >= 0.78` while `max >= 0.85 × threshold`), the capture is rejected as `inconclusive` rather than picking a spurious peak on a broadband coupling ring.
- **Bounded peak prominence:** `scipy.signal.find_peaks` uses a bounded prominence window (`wlen = 6 × Δx_nominal`) so closely spaced reflections are evaluated locally.

### Range Conversion & Candidate Guards
- **Cap-anchored range (preferred when valid rigid-cap calibration exists):**
  $$t_{\text{pipe,0}} = t_{\text{cap}} - \frac{2L}{c}, \qquad x = \frac{c\,(t - t_{\text{pipe,0}})}{2}$$
  Standoff length $S$ is never subtracted a second time in this branch.
- **Direct-approximate fallback:** $x = \frac{c\,(t - t_{\text{direct}})}{2} - S$, explicitly flagged with higher absolute-origin uncertainty.
- **Sidelobe & reverberation guards:** Ringing sidelobes within $\pm 3.0\,\Delta x_{\text{nominal}}$ of peaks $\ge 2.2\times$ taller are suppressed; secondary peaks matching $x_k = p + k(x_1 - p)$ for $k \in \{2, 3\}$ and entrance planes $p \in \{0, -S\}$ with amplitude $\le 0.75 \times A_{\text{primary}}$ are preserved and annotated as `possible_reverberation_multiple`.
- **Always-on Far-End Shadowing & Near-End Dead-Zone Disambiguation:** Every valid scan computes fractional open-end echo attenuation (`far_end_shadowing_ratio`) and inspects near-end dead-zone energy:
  - **`CHECK NEAR END`:** Triggered when near-end echo energy crosses `10 σ` alongside `>= 50%` far-end attenuation (`Near-End Blockage Suspected (XX% Shadowing)`) or crosses `12 σ` with clean `>= 14 dB` cancellation (`Near-End Echo in Dead Zone (~X.X cm)`).
  - **`CHECK FAR END`:** Triggered when no interior peak crosses `6 σ` and far-end attenuation is `>= 20%` (`Far-End Attenuation (XX%)`) or a far-end differential peak occurs (`Far-End Change Noted`).
- **Dual-Feature Empirical Occlusion Severity:** Combines reflection amplitude and far-end shadowing into `Low (Minor Discontinuity)`, `Moderate (Partial)`, or `High (Substantial Blockage)`.
- **Empirical Hardware Validation:** See [docs/BENCHMARKS.md](BENCHMARKS.md) for the complete 18-run hardware benchmark ledger and waveform evidence.

### Dual-End Acoustic Fusion (`fuse_bidirectional_scans`)
Combines an **End A** scan ($0 \to L$) with an opposite-end **End B** scan mapped into End-A coordinates ($x_A = L - x_B$):
- Each differential envelope is normalized by its own detection threshold ($E_{\text{norm}} = E / \tau$) so scans with differing gains combine cleanly.
- Valid internal regions from End A ($[\text{near}_A, \text{far}_A]$) and flipped End B ($[L - \text{far}_B, L - \text{near}_B]$) merge via element-wise maximum in the overlap zone, yielding:
  - `cross_verified_single`: both ends agree within tolerance ($\Delta \le \max(2.2\,\Delta x_{\text{nominal}}, 8\text{ cm})$), reporting averaged location and cross-check $\Delta$.
  - `dual_obstruction_or_span`: distinct reflections from End A and End B indicating two obstructions or an extended object.
  - `single_end_confirmed`: obstruction inside one end’s boundary margin directly pinpointed from the opposite end (with optional shadowing corroboration).

## 5. Persistence, Isolation & AI Safety Boundary (`calibration.py`, `storage.py`, `diagnostics.py`)

- `runs/active_calibration.json` is written atomically (`tempfile` + `os.fsync` + `os.replace`) and references immutable calibration `.npz`/`.wav` artifacts under `runs/calibrations/<id>/`.
- Failed calibration or rigid-cap attempts never overwrite an existing valid manifest.
- WAV replay loads strictly the archived `scan_metadata.json` and `baseline_snapshot.npz` bundled inside the scan directory and never borrows the active live calibration.
- Exported ZIP bundles package `ai_packet.json`, `scan_metadata.json`, `diagnostic_sheet.png`, `pipe_schematic.png`, `inspection_report.html`, `raw.wav`, and `FRONTIER_AI_PROMPT.txt` for out-of-pipeline multimodal analysis; `dsp_status`, `estimated_location_cm`, `occlusion_severity`, and `far_end_shadowing_ratio` remain owned solely by deterministic DSP.
