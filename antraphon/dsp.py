"""Core numerical DSP pipeline: ESS inverse filtering, fractional alignment, baseline, STFT."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy import optimize, signal

from antraphon.config import DetectionConfig
from antraphon.excitation import SegmentSlice, SweepSignal


@dataclass
class HarmonicDiagnostics:
    """Diagnostic indicators for 2nd and 3rd harmonic arrivals separated by ESS."""

    h2_ratio_db: float | None
    h3_ratio_db: float | None
    h2_lag_s: float | None
    h3_lag_s: float | None
    overlap_warning: str | None = None


@dataclass
class DeconvolvedSweep:
    """Signed deconvolved impulse response on an explicit time axis."""

    ir: np.ndarray
    time_s: np.ndarray
    sample_rate_hz: int
    direct_index: int
    direct_time_s: float
    direct_peak_raw: float
    harmonics: HarmonicDiagnostics
    bandpass_applied: bool


@dataclass
class AlignedSweep:
    """Single sweep after coarse + fractional alignment and bounded direct-window scaling."""

    sweep_index: int
    ir_raw: np.ndarray
    ir_aligned: np.ndarray
    ir_scaled: np.ndarray
    time_s: np.ndarray
    shift_samples: float
    shift_ms: float
    gain_alpha: float
    residual_ratio: float
    cancellation_db: float
    correlation_peak: float
    polarity_reversed: bool
    valid: bool
    rejection_reason: str | None = None


@dataclass
class DriftDiagnostics:
    """Raw (pre-normalization) amplitude drift across repeated equal-gain sweeps."""

    raw_direct_peaks: list[float]
    first_peak: float
    fifth_peak: float | None
    drift_db: float | None
    noise_floor: float
    warning: str | None = None


@dataclass
class AggregatedResponse:
    """Robust median impulse response and variability across repeated sweeps."""

    h_median: np.ndarray
    mad: np.ndarray
    time_s: np.ndarray
    aligned_sweeps: list[AlignedSweep]
    kept_indices: list[int]
    rejected_indices: list[int]
    median_cancellation_db: float
    median_gain_alpha: float
    max_shift_ms: float
    drift: DriftDiagnostics


@dataclass
class SpectralReflectogram:
    """Short-time Fourier transform (STFT) distance-frequency acoustic map."""

    power_db: np.ndarray  # shape (n_freqs, n_times)
    freqs_hz: np.ndarray
    time_s: np.ndarray
    distance_cm: np.ndarray
    nperseg: int
    hop: int
    nfft: int
    window_footprint_cm: float
    unpadded_df_hz: float
    sample_rate_hz: int


def _next_pow2(n: int) -> int:
    return 1 << (max(1, n) - 1).bit_length()


def fractional_shift(x: np.ndarray, shift_samples: float) -> np.ndarray:
    """Shift a 1-D signal by ``shift_samples`` using a zero-padded FFT phase ramp.

    Sign convention:
        ``y[n] = x(n - shift_samples)``
    A positive ``shift_samples`` delays the signal (moves a peak to larger index).
    A negative ``shift_samples`` advances the signal (moves a delayed peak back to reference).
    """
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    if n == 0 or abs(shift_samples) < 1e-12:
        return arr.copy()

    pad = max(64, int(math.ceil(abs(shift_samples))) + 32)
    nfft = _next_pow2(n + 2 * pad)
    spectrum = np.fft.rfft(arr, n=nfft)
    freqs = np.fft.rfftfreq(nfft)
    phase_ramp = np.exp(-2j * np.pi * freqs * float(shift_samples))
    shifted = np.fft.irfft(spectrum * phase_ramp, n=nfft)
    return shifted[:n].astype(np.float64)


def _design_bandpass_sos(
    low_hz: float, high_hz: float, fs: int, order: int = 4
) -> np.ndarray:
    nyq = 0.5 * fs
    low = max(20.0, low_hz) / nyq
    high = min(0.98 * nyq, high_hz) / nyq
    if not (0.0 < low < high < 1.0):
        raise ValueError(f"Invalid bandpass range [{low_hz}, {high_hz}] Hz for fs={fs} Hz.")
    return signal.butter(order, [low, high], btype="bandpass", output="sos")


def deconvolve_sweep(
    segment: np.ndarray,
    sweep: SweepSignal,
    local_pre_roll_samples: int,
    bandpass_hz: tuple[float, float] | None = None,
    direct_search_window_s: tuple[float, float] = (-0.05, 0.25),
) -> DeconvolvedSweep:
    """Deconvolve one sweep segment via linear ESS inverse filtering or linear chirp correlation.

    Maintains signed response and explicit time axis corrected for the measured
    self-convolution peak index and transmit pre-roll. Optional zero-phase
    bandpass (`sosfiltfilt`) is applied to the full padded response *before* any
    cropping to the pipe window.
    """
    seg = np.asarray(segment, dtype=np.float64)
    if seg.ndim != 1 or len(seg) < len(sweep.waveform):
        raise ValueError("Segment must be a 1-D array at least as long as the sweep waveform.")

    fs = sweep.sample_rate_hz
    if sweep.config.method == "ess":
        ir = signal.fftconvolve(seg, sweep.inverse_filter, mode="full")
        lags = np.arange(len(ir), dtype=np.int64) - sweep.zero_lag_index - int(local_pre_roll_samples)
    else:
        energy = float(np.dot(sweep.waveform, sweep.waveform))
        ir = signal.correlate(seg, sweep.waveform, mode="full", method="fft") / max(energy, 1e-12)
        lags = signal.correlation_lags(len(seg), len(sweep.waveform), mode="full") - int(
            local_pre_roll_samples
        )

    time_s = lags.astype(np.float64) / fs

    bandpass_applied = False
    if bandpass_hz is not None:
        sos = _design_bandpass_sos(bandpass_hz[0], bandpass_hz[1], fs, order=2)
        min_len = 3 * (2 * sos.shape[0] + 1) + 1
        if len(ir) <= min_len:
            raise ValueError(
                f"Deconvolved segment too short ({len(ir)} samples) for zero-phase sosfiltfilt "
                f"(requires > {min_len} samples)."
            )
        ir = signal.sosfiltfilt(sos, ir)
        bandpass_applied = True

    # Locate direct arrival in plausible latency search window
    lo_t, hi_t = direct_search_window_s
    search_mask = (time_s >= lo_t) & (time_s <= hi_t)
    if not np.any(search_mask):
        direct_idx = int(np.argmax(np.abs(ir)))
    else:
        masked_indices = np.flatnonzero(search_mask)
        direct_idx = int(masked_indices[np.argmax(np.abs(ir[masked_indices]))])

    direct_time_s = float(time_s[direct_idx])
    direct_peak_raw = float(np.abs(ir[direct_idx]))
    harmonics = _extract_harmonic_diagnostics(ir, time_s, direct_time_s, direct_peak_raw, sweep)

    return DeconvolvedSweep(
        ir=ir,
        time_s=time_s,
        sample_rate_hz=fs,
        direct_index=direct_idx,
        direct_time_s=direct_time_s,
        direct_peak_raw=direct_peak_raw,
        harmonics=harmonics,
        bandpass_applied=bandpass_applied,
    )


def _extract_harmonic_diagnostics(
    ir: np.ndarray,
    time_s: np.ndarray,
    direct_time_s: float,
    direct_peak_raw: float,
    sweep: SweepSignal,
) -> HarmonicDiagnostics:
    if sweep.k_rate is None or direct_peak_raw < 1e-12:
        return HarmonicDiagnostics(
            h2_ratio_db=None,
            h3_ratio_db=None,
            h2_lag_s=None,
            h3_lag_s=None,
            overlap_warning="Harmonic separation applies to ESS excitation only."
            if sweep.k_rate is None
            else None,
        )

    h2_dt = -sweep.k_rate * math.log(2.0)
    h3_dt = -sweep.k_rate * math.log(3.0)
    h2_center = direct_time_s + h2_dt
    h3_center = direct_time_s + h3_dt
    half_win = 0.015  # +/- 15 ms diagnostic window around theoretical harmonic lag

    overlap_notes: list[str] = []
    if abs(h2_dt) < 0.08:
        overlap_notes.append(
            f"Short ESS K-rate places 2nd harmonic close ({h2_dt * 1000:.1f} ms) to linear arrival."
        )

    def _measure_harmonic(center_s: float, label: str) -> tuple[float | None, float | None]:
        mask = (time_s >= center_s - half_win) & (time_s <= center_s + half_win)
        if not np.any(mask):
            overlap_notes.append(f"{label} expected lag ({center_s:.3f} s) falls outside capture window.")
            return None, center_s
        peak = float(np.max(np.abs(ir[mask])))
        ratio_db = 20.0 * math.log10(max(peak, 1e-12) / direct_peak_raw)
        return ratio_db, center_s

    h2_db, h2_lag = _measure_harmonic(h2_center, "2nd harmonic")
    h3_db, h3_lag = _measure_harmonic(h3_center, "3rd harmonic")
    return HarmonicDiagnostics(
        h2_ratio_db=h2_db,
        h3_ratio_db=h3_db,
        h2_lag_s=h2_lag,
        h3_lag_s=h3_lag,
        overlap_warning="; ".join(overlap_notes) if overlap_notes else None,
    )


def crop_around_direct(
    deconv: DeconvolvedSweep,
    pre_s: float = 0.005,
    post_s: float = 0.060,
    anchor_time_s: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a fixed-length window relative to ``anchor_time_s`` (or direct arrival).

    Returns ``(ir_win, rel_time_s)`` where ``rel_time_s == 0.0`` corresponds to ``anchor_time_s``.
    """
    fs = deconv.sample_rate_hz
    pre_n = int(round(pre_s * fs))
    post_n = int(round(post_s * fs))
    total_n = pre_n + post_n + 1

    if anchor_time_s is None:
        center_idx = deconv.direct_index
    else:
        center_idx = int(np.argmin(np.abs(deconv.time_s - anchor_time_s)))

    start_idx = center_idx - pre_n
    end_idx = center_idx + post_n + 1

    out = np.zeros(total_n, dtype=np.float64)
    src_start = max(0, start_idx)
    src_end = min(len(deconv.ir), end_idx)
    dst_start = src_start - start_idx
    dst_end = dst_start + (src_end - src_start)
    if src_end > src_start:
        out[dst_start:dst_end] = deconv.ir[src_start:src_end]

    rel_time_s = (np.arange(total_n, dtype=np.float64) - pre_n) / fs
    return out, rel_time_s


def estimate_fractional_delay(
    sig: np.ndarray,
    ref: np.ndarray,
    max_lag_samples: int,
    refine_lsq: bool = True,
) -> tuple[float, float]:
    """Estimate fractional sample lag of ``sig`` relative to ``ref``.

    Returns ``(lag_samples, peak_norm_corr)`` where positive ``lag_samples`` means
    ``sig`` arrives LATER than ``ref``, so ``fractional_shift(sig, -lag_samples)``
    aligns ``sig`` onto ``ref``.
    """
    s = np.asarray(sig, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    if len(s) != len(r) or len(s) < 5:
        raise ValueError("sig and ref must be 1-D arrays of equal length >= 5.")

    s_norm = float(np.linalg.norm(s))
    r_norm = float(np.linalg.norm(r))
    if s_norm < 1e-12 or r_norm < 1e-12:
        return 0.0, 0.0

    corr = signal.correlate(s, r, mode="full", method="fft") / (s_norm * r_norm)
    lags = signal.correlation_lags(len(s), len(r), mode="full")
    max_lag = max(1, min(int(max_lag_samples), len(s) - 2))
    valid_mask = np.abs(lags) <= max_lag
    valid_indices = np.flatnonzero(valid_mask)
    abs_best = int(valid_indices[np.argmax(np.abs(corr[valid_indices]))])
    pos_best = int(valid_indices[np.argmax(corr[valid_indices])])
    abs_corr_val = float(corr[abs_best])
    pos_corr_val = float(corr[pos_best])
    # Prefer the positive correlation peak when it is strong and close to the
    # absolute maximum so band-limited carrier half-cycles do not falsely flip
    # onto an adjacent negative sidelobe (while still detecting true inversions).
    if pos_corr_val >= 0.70 and pos_corr_val >= abs(abs_corr_val) - 0.08:
        local_best = pos_best
    else:
        local_best = abs_best
    coarse_lag = float(lags[local_best])
    peak_corr = float(corr[local_best])

    # Parabolic interpolation around the coarse peak
    frac_offset = 0.0
    if 0 < local_best < len(corr) - 1:
        y_m = abs(float(corr[local_best - 1]))
        y_0 = abs(float(corr[local_best]))
        y_p = abs(float(corr[local_best + 1]))
        denom = y_m - 2.0 * y_0 + y_p
        if abs(denom) > 1e-12:
            frac_offset = float(np.clip(0.5 * (y_m - y_p) / denom, -0.5, 0.5))

    lag_est = coarse_lag + frac_offset

    if refine_lsq:
        ref_energy = float(np.dot(r, r))
        # Bounded scalar least-squares refinement around parabolic estimate
        def _residual_energy(delta: float) -> float:
            aligned = fractional_shift(s, -delta)
            alpha = float(np.dot(aligned, r)) / ref_energy
            diff = aligned - alpha * r
            return float(np.dot(diff, diff))

        res = optimize.minimize_scalar(
            _residual_energy,
            bounds=(lag_est - 0.6, lag_est + 0.6),
            method="bounded",
            options={"xatol": 1e-4, "maxiter": 40},
        )
        if res.success and np.isfinite(res.x):
            lag_est = float(res.x)

    return lag_est, peak_corr


def align_and_scale_sweep(
    ir: np.ndarray,
    time_s: np.ndarray,
    ref_ir: np.ndarray,
    direct_slice: slice,
    sweep_index: int = 0,
    max_shift_samples: int = 200,
    gain_bounds: tuple[float, float] = (0.5, 2.0),
    min_corr: float = 0.70,
    fs: int = 48000,
) -> AlignedSweep:
    """Align ``ir`` to ``ref_ir`` on the direct window and apply bounded gain fit."""
    d_ref = ref_ir[direct_slice]
    d_ref_energy = float(np.dot(d_ref, d_ref))
    if d_ref_energy < 1e-12:
        return AlignedSweep(
            sweep_index=sweep_index,
            ir_raw=ir.copy(),
            ir_aligned=ir.copy(),
            ir_scaled=ir.copy(),
            time_s=time_s,
            shift_samples=0.0,
            shift_ms=0.0,
            gain_alpha=0.0,
            residual_ratio=1.0,
            cancellation_db=0.0,
            correlation_peak=0.0,
            polarity_reversed=False,
            valid=False,
            rejection_reason="Degenerate direct reference template.",
        )

    # First coarse align full direct neighborhood to tolerate arbitrary latency jitter
    lag_samples, corr_peak = estimate_fractional_delay(
        ir[direct_slice], d_ref, max_lag_samples=min(max_shift_samples, len(d_ref) - 2), refine_lsq=True
    )
    ir_aligned = fractional_shift(ir, -lag_samples)

    # If shift was near window boundary, do a wider search on full IR
    if abs(corr_peak) < min_corr and max_shift_samples > len(d_ref) // 2:
        wide_lag, wide_corr = estimate_fractional_delay(
            ir, ref_ir, max_lag_samples=max_shift_samples, refine_lsq=False
        )
        if abs(wide_corr) > abs(corr_peak):
            coarse_shifted = fractional_shift(ir, -wide_lag)
            fine_lag, corr_peak = estimate_fractional_delay(
                coarse_shifted[direct_slice],
                d_ref,
                max_lag_samples=min(32, len(d_ref) - 2),
                refine_lsq=True,
            )
            lag_samples = wide_lag + fine_lag
            ir_aligned = fractional_shift(ir, -lag_samples)

    d_aligned = ir_aligned[direct_slice]
    alpha = float(np.dot(d_aligned, d_ref) / d_ref_energy)
    polarity_reversed = alpha < 0.0

    # Residual and cancellation depth on the direct-reference window (scale-invariant to gain alpha)
    if abs(alpha) > 1e-9:
        residual = d_aligned - alpha * d_ref
        denom = abs(alpha) * math.sqrt(d_ref_energy)
        if denom > 1e-18:
            residual_ratio = float(np.linalg.norm(residual) / denom)
            cancellation_db = -20.0 * math.log10(max(residual_ratio, 1e-12))
        else:
            residual_ratio = 1.0
            cancellation_db = 0.0
    else:
        residual_ratio = 1.0
        cancellation_db = 0.0

    reasons: list[str] = []
    if polarity_reversed:
        reasons.append(f"Polarity reversal detected on direct window (alpha={alpha:.3f}).")
    elif not (gain_bounds[0] <= alpha <= gain_bounds[1]):
        reasons.append(
            f"Direct-window gain alpha={alpha:.3f} outside bounds [{gain_bounds[0]}, {gain_bounds[1]}]."
        )
    if abs(corr_peak) < min_corr:
        reasons.append(f"Poor direct-window correlation ({corr_peak:.3f} < {min_corr:.2f}).")

    valid = len(reasons) == 0
    ir_scaled = (ir_aligned / alpha) if (valid and abs(alpha) > 1e-9) else ir_aligned.copy()

    return AlignedSweep(
        sweep_index=sweep_index,
        ir_raw=ir.copy(),
        ir_aligned=ir_aligned,
        ir_scaled=ir_scaled,
        time_s=time_s,
        shift_samples=float(lag_samples),
        shift_ms=float(lag_samples / fs * 1000.0),
        gain_alpha=float(alpha),
        residual_ratio=residual_ratio,
        cancellation_db=float(cancellation_db),
        correlation_peak=float(corr_peak),
        polarity_reversed=polarity_reversed,
        valid=valid,
        rejection_reason="; ".join(reasons) if reasons else None,
    )


def compute_sweep_drift(
    raw_direct_peaks: Sequence[float],
    noise_floor: float,
    warning_drop_db: float = 3.0,
) -> DriftDiagnostics:
    """Measure raw (pre-gain-normalization) direct-reference amplitude drift across sweeps.

    Computes ``drift_db = 20 * log10(A5 / A1)`` with a noise-floor guard. A drop of
    roughly 3 dB or more warns of possible adaptive echo suppression, AGC, limiting,
    or other time-varying processing/coupling without claiming confirmed AEC.
    """
    peaks = [float(p) for p in raw_direct_peaks]
    guard = max(float(noise_floor), 1e-9)
    if not peaks:
        return DriftDiagnostics(
            raw_direct_peaks=[],
            first_peak=0.0,
            fifth_peak=None,
            drift_db=None,
            noise_floor=guard,
            warning="No sweeps available for amplitude drift check.",
        )

    a1 = peaks[0]
    ref_idx = 4 if len(peaks) >= 5 else (len(peaks) - 1)
    a_later = peaks[ref_idx] if len(peaks) >= 2 else None

    if a_later is None:
        return DriftDiagnostics(
            raw_direct_peaks=peaks,
            first_peak=a1,
            fifth_peak=None,
            drift_db=None,
            noise_floor=guard,
            warning=None,
        )

    if a1 <= 2.0 * guard:
        return DriftDiagnostics(
            raw_direct_peaks=peaks,
            first_peak=a1,
            fifth_peak=a_later,
            drift_db=None,
            noise_floor=guard,
            warning="Initial direct-path amplitude is near the noise floor; drift trend unreliable.",
        )

    drift_db = 20.0 * math.log10(max(a_later, guard) / max(a1, guard))
    warning: str | None = None
    if drift_db <= -abs(warning_drop_db):
        warning = (
            f"Raw direct-reference amplitude dropped {drift_db:.2f} dB from sweep 1 to "
            f"sweep {ref_idx + 1} (pre-normalization): possible adaptive echo suppression, "
            "AGC, limiting, or other time-varying processing/coupling (not confirmed AEC)."
        )
    elif drift_db >= abs(warning_drop_db):
        warning = (
            f"Raw direct-reference amplitude increased +{drift_db:.2f} dB from sweep 1 to "
            f"sweep {ref_idx + 1}: possible AGC or fixture coupling shift."
        )

    return DriftDiagnostics(
        raw_direct_peaks=peaks,
        first_peak=a1,
        fifth_peak=a_later,
        drift_db=float(drift_db),
        noise_floor=guard,
        warning=warning,
    )


def compute_direct_window_slice(
    rel_time_s: np.ndarray, pre_ms: float = 0.8, post_ms: float = 2.0
) -> slice:
    """Return index slice covering [-pre_ms, +post_ms] around rel_time_s == 0."""
    pre_s = -abs(pre_ms) / 1000.0
    post_s = abs(post_ms) / 1000.0
    indices = np.flatnonzero((rel_time_s >= pre_s) & (rel_time_s <= post_s))
    if len(indices) < 5:
        center = int(np.argmin(np.abs(rel_time_s)))
        lo = max(0, center - 8)
        hi = min(len(rel_time_s), center + 16)
        return slice(lo, hi)
    return slice(int(indices[0]), int(indices[-1]) + 1)


def process_sweep_segments(
    segments: list[SegmentSlice],
    sweep: SweepSignal,
    det_cfg: DetectionConfig,
    ref_ir: np.ndarray | None = None,
    window_post_s: float = 0.060,
    window_pre_s: float = 0.005,
    clip_flags: Sequence[bool] | None = None,
) -> tuple[AggregatedResponse, list[DeconvolvedSweep]]:
    """Deconvolve, align, reject outliers, and robustly average repeated sweeps."""
    if not segments:
        raise ValueError("No sweep segments provided for processing.")

    bandpass = (
        (sweep.config.f_start_hz, sweep.config.f_end_hz) if det_cfg.apply_bandpass else None
    )
    deconvs: list[DeconvolvedSweep] = []
    cropped_irs: list[np.ndarray] = []
    rel_time_s: np.ndarray | None = None
    raw_direct_peaks: list[float] = []
    noise_estimates: list[float] = []

    for seg in segments:
        d = deconvolve_sweep(
            seg.samples,
            sweep=sweep,
            local_pre_roll_samples=seg.local_pre_roll_samples,
            bandpass_hz=bandpass,
        )
        deconvs.append(d)
        raw_direct_peaks.append(d.direct_peak_raw)
        ir_win, t_win = crop_around_direct(d, pre_s=window_pre_s, post_s=window_post_s)
        cropped_irs.append(ir_win)
        rel_time_s = t_win
        # Estimate noise floor from pre-direct quiet margin
        quiet_cutoff_s = max(0.0015, 3.0 / max(sweep.config.effective_bandwidth_hz, 1.0))
        quiet_mask = t_win < -quiet_cutoff_s
        if np.any(quiet_mask):
            q_mad = 1.4826 * float(np.median(np.abs(ir_win[quiet_mask] - np.median(ir_win[quiet_mask]))))
            noise_estimates.append(q_mad)

    assert rel_time_s is not None
    direct_slice = compute_direct_window_slice(
        rel_time_s, pre_ms=det_cfg.direct_window_pre_ms, post_ms=det_cfg.direct_window_post_ms
    )
    noise_floor = float(np.median(noise_estimates)) if noise_estimates else 1e-6
    drift = compute_sweep_drift(raw_direct_peaks, noise_floor=noise_floor)

    # Choose alignment reference: supplied baseline direct template or first valid sweep
    if ref_ir is None:
        # Use median-energy sweep as initial reference to avoid picking an outlier
        ref_idx = int(np.argsort(raw_direct_peaks)[len(raw_direct_peaks) // 2])
        template_ir = cropped_irs[ref_idx].copy()
    else:
        template_ir = np.asarray(ref_ir, dtype=np.float64)
        if len(template_ir) != len(rel_time_s):
            raise ValueError(
                f"Reference IR length ({len(template_ir)}) does not match window length ({len(rel_time_s)})."
            )

    max_shift_samples = int(round((det_cfg.max_alignment_shift_ms / 1000.0) * sweep.sample_rate_hz))
    aligned_list: list[AlignedSweep] = []
    for idx, ir_win in enumerate(cropped_irs):
        is_clipped = bool(clip_flags[idx]) if (clip_flags is not None and idx < len(clip_flags)) else False
        aligned = align_and_scale_sweep(
            ir=ir_win,
            time_s=rel_time_s,
            ref_ir=template_ir,
            direct_slice=direct_slice,
            sweep_index=idx,
            max_shift_samples=max_shift_samples,
            gain_bounds=det_cfg.gain_bounds,
            fs=sweep.sample_rate_hz,
        )
        if is_clipped:
            aligned.valid = False
            aligned.rejection_reason = (
                f"{aligned.rejection_reason}; Clipping detected"
                if aligned.rejection_reason
                else "Clipping detected in raw segment."
            )
        aligned_list.append(aligned)

    # Outlier rejection on residual ratio among otherwise valid sweeps
    valid_sweeps = [a for a in aligned_list if a.valid]
    if len(valid_sweeps) >= 4:
        res_vals = np.array([a.residual_ratio for a in valid_sweeps], dtype=np.float64)
        med_res = float(np.median(res_vals))
        mad_res = 1.4826 * float(np.median(np.abs(res_vals - med_res)))
        cutoff = max(med_res + 4.0 * mad_res, med_res * 3.0 + 0.05)
        for a in valid_sweeps:
            if a.residual_ratio > cutoff and a.residual_ratio > 0.25:
                a.valid = False
                a.rejection_reason = (
                    f"Residual outlier ({a.residual_ratio:.3f} > {cutoff:.3f})."
                )

    kept = [a for a in aligned_list if a.valid]
    kept_indices = [a.sweep_index for a in kept]
    rejected_indices = [a.sweep_index for a in aligned_list if not a.valid]

    if kept:
        stack = np.vstack([a.ir_scaled for a in kept])
        h_median = np.median(stack, axis=0)
        mad = 1.4826 * np.median(np.abs(stack - h_median[None, :]), axis=0)
        med_cancel = float(np.median([a.cancellation_db for a in kept]))
        med_gain = float(np.median([a.gain_alpha for a in kept]))
        max_shift = float(np.max([abs(a.shift_ms) for a in kept]))
    else:
        # Preserve median of raw aligned arrays for diagnostic inspection, flagged via empty kept_indices
        stack = np.vstack([a.ir_aligned for a in aligned_list])
        h_median = np.median(stack, axis=0)
        mad = 1.4826 * np.median(np.abs(stack - h_median[None, :]), axis=0)
        med_cancel = 0.0
        med_gain = float(np.median([a.gain_alpha for a in aligned_list])) if aligned_list else 0.0
        max_shift = float(np.max([abs(a.shift_ms) for a in aligned_list])) if aligned_list else 0.0

    return (
        AggregatedResponse(
            h_median=h_median,
            mad=mad,
            time_s=rel_time_s,
            aligned_sweeps=aligned_list,
            kept_indices=kept_indices,
            rejected_indices=rejected_indices,
            median_cancellation_db=med_cancel,
            median_gain_alpha=med_gain,
            max_shift_ms=max_shift,
            drift=drift,
        ),
        deconvs,
    )


def compute_differential(scan_ir: np.ndarray, baseline_ir: np.ndarray) -> np.ndarray:
    """Compute signed differential reflectogram h_delta = h_scan - h_base."""
    s = np.asarray(scan_ir, dtype=np.float64)
    b = np.asarray(baseline_ir, dtype=np.float64)
    if s.shape != b.shape:
        raise ValueError(f"Shape mismatch between scan ({s.shape}) and baseline ({b.shape}).")
    return s - b


def compute_envelope(x: np.ndarray, use_hilbert: bool = True) -> np.ndarray:
    """Compute magnitude or analytic-signal Hilbert envelope."""
    arr = np.asarray(x, dtype=np.float64)
    if use_hilbert and len(arr) >= 8:
        return np.abs(signal.hilbert(arr))
    return np.abs(arr)


def compute_stft_reflectogram(
    h_delta: np.ndarray,
    time_s: np.ndarray,
    sample_rate_hz: int,
    time_to_distance_cm: Callable[[np.ndarray], np.ndarray],
    sound_speed_m_s: float = 343.42,
    nperseg_at_48k: int = 64,
    hop: int = 3,
    nfft: int = 256,
) -> SpectralReflectogram:
    """Compute short-window STFT distance-frequency acoustic map on aligned h_delta.

    Window length scales proportionally with ``sample_rate_hz`` (e.g., 64 samples at 48 kHz,
    ~59 samples at 44.1 kHz) so the physical round-trip window footprint stays consistent.
    Window centers map directly through ``time_to_distance_cm``.
    """
    arr = np.asarray(h_delta, dtype=np.float64)
    if len(arr) < 4:
        raise ValueError("Signal too short for STFT reflectogram (need at least 4 samples).")
    t_axis = np.asarray(time_s, dtype=np.float64)
    nperseg = max(16, int(round(nperseg_at_48k * (sample_rate_hz / 48000.0))))
    nperseg = max(2, min(nperseg, len(arr)))
    hop_clamped = max(1, min(int(hop), nperseg - 1))
    noverlap = min(nperseg - 1, max(0, nperseg - hop_clamped))
    nfft_eff = max(int(nfft), nperseg)

    freqs, stft_t, zxx = signal.stft(
        arr,
        fs=sample_rate_hz,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft_eff,
        boundary="zeros",
        padded=True,
    )
    t0 = float(t_axis[0]) if len(t_axis) else 0.0
    center_time_s = t0 + stft_t
    distance_cm = np.asarray(time_to_distance_cm(center_time_s), dtype=np.float64)

    mag = np.abs(zxx)
    ref_mag = max(float(np.max(mag)), 1e-12)
    power_db = 20.0 * np.log10(np.maximum(mag, ref_mag * 1e-4) / ref_mag)

    window_footprint_cm = sound_speed_m_s * (nperseg / sample_rate_hz) / 2.0 * 100.0
    unpadded_df_hz = sample_rate_hz / nperseg

    return SpectralReflectogram(
        power_db=power_db,
        freqs_hz=freqs,
        time_s=center_time_s,
        distance_cm=distance_cm,
        nperseg=nperseg,
        hop=hop_clamped,
        nfft=nfft_eff,
        window_footprint_cm=float(window_footprint_cm),
        unpadded_df_hz=float(unpadded_df_hz),
        sample_rate_hz=sample_rate_hz,
    )
