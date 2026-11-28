# ANTRAPHON Architecture & DSP Specification

## 1. System Overview

ANTRAPHON decouples deterministic acoustic signal processing (`antraphon/`) from user interfaces (`probe.py`, `app.py`, `phone_bridge.py`) and optional external vision-model interpretation (`antraphon/diagnostics.py`).

```text
  Hardware / WebAudio Capture (float32 PCM)
        │
        ▼
  antraphon/excitation.py   ── Farina ESS / linear chirp, duplex schedule, segmenter
        │
        ▼
  antraphon/dsp.py          ── Linear fftconvolve, harmonic check, sosfiltfilt,
        │                      fractional delay alignment, drift & median/MAD
        ▼
  antraphon/calibration.py  ── Atomic active_calibration.json + immutable open/cap .npz
        │
        ▼
  antraphon/detection.py    ── Range mapping, sidelobe/reverb guards, quality gates
        │
        ├──▶ antraphon/plots.py        ── Signed, differential, STFT, schematic PNGs
        ├──▶ antraphon/storage.py      ── Archived scan metadata, replay, ZIP export
        └──▶ antraphon/diagnostics.py  ── Opt-in vision API or offline fallback JSON
```

## 2. Acoustic Physics & Excitation (`excitation.py`, `config.py`)

### Farina Exponential Sine Sweep (ESS)

For sweep duration $T$, sample rate $f_s$, and frequency band $[f_1, f_2]$:

$$K = \frac{T}{\ln(f_2 / f_1)}, \qquad x(t) = w(t)\,\sin\!\left(2\pi f_1 K\left(e^{t/K} - 1\right)\right)$$

$$x_{\text{inv}}[n] = \frac{x[N - 1 - n]\,e^{-n/(f_s K)}}{P_{\text{self}}}$$

where $w(t)$ is a cosine fade taper (~15 ms) and $P_{\text{self}}$ is the signed peak of the linear self-convolution $\text{fftconvolve}(x, x_{\text{inv,raw}})$ at its measured peak index `zero_lag_index`. Normalizing by the signed peak guarantees that a positive unit impulse convolves to $+1.0$ at lag `0`, preserving echo polarity.

### Duct Mode Cutoff & Resolution

In a circular air-filled duct of inner diameter $D$ (meters) with dry-air sound speed $c = 331.3 + 0.606\,T_{\text{C}}$:

$$f_{\text{cutoff}} = \frac{1.841\,c}{\pi D}, \qquad \Delta x_{\text{nominal}} \approx \frac{c}{2 (f_2 - f_1)}$$

For a 20 mm inner diameter pipe at 25 °C ($c \approx 346.5\text{ m/s}$), $f_{\text{cutoff}} \approx 10.15\text{ kHz}$, so a `1–8 kHz` sweep stays below 85% of cutoff while achieving $\Delta x_{\text{nominal}} \approx 2.47\text{ cm}$.

## 3. Deconvolution, Alignment & Drift (`dsp.py`)

1. **Per-sweep linear deconvolution:** Continuous multi-sweep captures are sliced using exact transmit onset indices (rejecting overlapping schedules). Each slice is deconvolved independently via `scipy.signal.fftconvolve(segment, x_inv, mode="full")` on an explicit time axis corrected for `zero_lag_index` and local pre-roll.
2. **Harmonic separation diagnostics:** In weakly nonlinear systems, $k$-th order harmonic distortion arrives at negative lag $-K \ln(k)$ ahead of the linear response. ANTRAPHON inspects 2nd and 3rd harmonic windows as diagnostic indicators without claiming calibrated THD.
3. **Filter-before-crop:** Optional 2nd-order Butterworth zero-phase bandpass (`sosfiltfilt`, effective 4th order) is applied to the full deconvolved waveform before cropping to the physical pipe window, avoiding filter-edge artifacts and minimizing Gibbs ringing sidelobes.
4. **Fractional-delay alignment & bounded scaling:** Every sweep is aligned to the reference direct-coupling window using coarse cross-correlation, parabolic 3-point interpolation, and bounded scalar least-squares refinement via a zero-padded FFT phase ramp (`y[n] = x(n - delta)`). Gain $\alpha = \frac{d_{\text{aligned}} \cdot d_{\text{ref}}}{d_{\text{ref}} \cdot d_{\text{ref}}}$ is fit exclusively on the direct window after alignment and checked against `[0.5, 2.0]` and sign reversal.
5. **Short-pipe adaptation (`DetectionConfig.for_geometry`):** For pipes $\le 75\text{ cm}$, the direct alignment window tightens to `±0.45 ms` (`< 8 cm` round-trip) so internal echoes inside a 50 cm pipe never bias direct-window gain fitting, and the STFT window tightens to `nperseg=32` at 48 kHz (`~11.5 cm` footprint).
6. **Pre-normalization drift monitoring:** Raw direct-path peak amplitudes are compared across repetitions ($\text{drift}_{\text{dB}} = 20\log_{10}(A_5 / A_1)$ with noise-floor guard). Drops $\ge 3\text{ dB}$ raise a warning of possible adaptive echo suppression, AGC, limiting, or fixture coupling drift.

## 4. Range Conversion & Candidate Detection (`detection.py`)

- **Cap-anchored range (preferred when valid rigid cap exists):**
  $$t_{\text{pipe,0}} = t_{\text{cap}} - \frac{2L}{c}, \qquad x = \frac{c\,(t - t_{\text{pipe,0}})}{2}$$
  Standoff length $S$ is never subtracted a second time in this branch.
- **Direct-approximate fallback:** $x = \frac{c\,(t - t_{\text{direct}})}{2} - S$, explicitly flagged with higher absolute-origin uncertainty.
- **Sidelobe suppression:** Smaller peaks within $\pm 3.0\,\Delta x_{\text{nominal}}$ of a peak $\ge 2.2\times$ taller are suppressed as band-limited ringing sidelobes.
- **Far-end-only rejection:** Changes confined to the far-end region ($x > L - \text{margin}$) are annotated as `far_end_change` and rejected as internal obstructions.
- **Reverberation guard:** For the earliest credible internal reflector $x_1$, secondary candidates matching $x_k = p + k(x_1 - p)$ for $k \in \{2, 3\}$ with plausible entrance reflection planes $p = 0$ (pipe mouth) or $p = -S$ (upstream standoff mouth) are preserved and labeled `possible_reverberation_multiple`.
- **Quality gates:** Invalid calibration, silence, clipping (`>0.1%`), insufficient valid sweeps, low direct SNR (`<12 dB`), poor direct cancellation (`<8 dB`), or failed per-sweep repeatability force `dsp_status = "inconclusive"` with `estimated_location_cm = None`.

## 5. Persistence & Isolation (`calibration.py`, `storage.py`)

- `runs/active_calibration.json` is written atomically (`tempfile` + `os.fsync` + `os.replace`) and references immutable calibration `.npz`/`.wav` artifacts under `runs/calibrations/<id>/`.
- Failed calibration or cap attempts never overwrite an existing valid manifest.
- Live device re-enumeration validates `(device_name, host_api_name)` and device indices, invalidating stale sessions on hardware, rate, channel, excitation-band, or geometry changes.
- Replay (`probe.py replay` / UI) loads strictly the archived `scan_metadata.json` and `baseline_snapshot.npz` bundled inside the scan directory and never borrows the active live calibration.

## 6. Multimodal AI Safety Boundary (`diagnostics.py`)

- External image transmission is disabled by default and requires explicit user opt-in.
- Only generated PNG diagnostic plots and the compact structured JSON packet (never raw audio WAVs, never hidden ground truth) are sent.
- Model responses are strictly validated against the 5-key JSON schema (`summary`, `observations`, `possible_explanations`, `limitations`, `recommended_next_test`). Any timeout, SDK failure, or malformed JSON falls back cleanly to a clearly labeled deterministic offline report.
- `authoritative_dsp_status` and `authoritative_location_cm` are owned solely by `detection.py` and cannot be modified by the model.
