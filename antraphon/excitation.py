"""Acoustic sweep excitation, Farina ESS inverse filtering, and duplex scheduling."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np
from scipy import signal

from antraphon.config import ExcitationConfig, PipeGeometry


@dataclass
class SweepSignal:
    """Single excitation sweep and its calibrated inverse filter / reference."""

    waveform: np.ndarray  # float64 1-D mono transmit signal
    inverse_filter: np.ndarray  # float64 1-D inverse (ESS) or matched reference (linear)
    sample_rate_hz: int
    config: ExcitationConfig
    k_rate: float | None  # T / ln(f2 / f1) for ESS, None for linear chirp
    zero_lag_index: int  # Measured linear self-convolution peak index
    self_conv_peak: float
    waveform_sha256: str
    effective_bandwidth_hz: float


@dataclass
class PlaybackSchedule:
    """Continuous or multi-sweep duplex playback schedule with exact onset indices."""

    playback_2d: np.ndarray  # float32 (N_total, output_channels)
    mono_reference: np.ndarray  # float64 (N_total,)
    sample_rate_hz: int
    onset_indices: list[int]
    sweep_samples: int
    pre_roll_samples: int
    post_roll_samples: int
    inter_sweep_gap_samples: int
    output_channels: int
    selected_output_channel: int
    repetitions: int


@dataclass
class SegmentSlice:
    """One extracted repetition segment from a continuous recording."""

    sweep_index: int
    samples: np.ndarray  # float64 1-D mono segment
    segment_start_sample: int
    onset_sample: int
    local_pre_roll_samples: int


def _cosine_taper(num_samples: int, fade_samples: int) -> np.ndarray:
    taper = np.ones(num_samples, dtype=np.float64)
    if fade_samples <= 0:
        return taper
    fade_samples = min(fade_samples, num_samples // 2)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_samples, dtype=np.float64) / fade_samples))
    taper[:fade_samples] = ramp
    taper[-fade_samples:] = ramp[::-1]
    return taper


def _hash_waveform(waveform: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(waveform, dtype=np.float64).tobytes()).hexdigest()


def generate_ess(config: ExcitationConfig) -> SweepSignal:
    """Generate a Farina exponential sine sweep and normalized inverse filter.

    Equations:
        K = T / ln(f2 / f1)
        x(t) = taper(t) * sin(2 * pi * f1 * K * expm1(t / K))
        x_inv[n] = x[N - 1 - n] * exp(-n / (fs * K))

    The inverse filter is normalized by the signed peak of the linear self-convolution
    ``fftconvolve(x, x_inv_raw, mode="full")`` and records the exact measured
    ``zero_lag_index`` (never assuming index 0).
    """
    config.validate()
    fs = config.sample_rate_hz
    n_samples = int(round(config.duration_s * fs))
    duration_exact = n_samples / fs
    t = np.arange(n_samples, dtype=np.float64) / fs

    k_rate = duration_exact / math.log(config.f_end_hz / config.f_start_hz)
    phase = 2.0 * math.pi * config.f_start_hz * k_rate * np.expm1(t / k_rate)
    fade_samples = int(round((config.fade_ms / 1000.0) * fs))
    taper = _cosine_taper(n_samples, fade_samples)

    amp = 10.0 ** (config.amplitude_dbfs / 20.0)
    x = amp * taper * np.sin(phase)

    n_idx = np.arange(n_samples, dtype=np.float64)
    x_inv_raw = x[::-1] * np.exp(-n_idx / (fs * k_rate))

    self_conv = signal.fftconvolve(x, x_inv_raw, mode="full")
    zero_lag_index = int(np.argmax(np.abs(self_conv)))
    raw_peak = float(self_conv[zero_lag_index])
    if abs(raw_peak) < 1e-12:
        raise RuntimeError("Degenerate ESS self-convolution peak.")

    # Preserve sign so a positive unit impulse convolves to +1.0 at lag 0.
    x_inv = x_inv_raw / raw_peak
    self_conv_peak = float(signal.fftconvolve(x, x_inv, mode="full")[zero_lag_index])

    return SweepSignal(
        waveform=x,
        inverse_filter=x_inv,
        sample_rate_hz=fs,
        config=config,
        k_rate=k_rate,
        zero_lag_index=zero_lag_index,
        self_conv_peak=self_conv_peak,
        waveform_sha256=_hash_waveform(x),
        effective_bandwidth_hz=config.effective_bandwidth_hz,
    )


def generate_linear_chirp(config: ExcitationConfig) -> SweepSignal:
    """Generate a fallback linear chirp with normalized matched correlation reference."""
    config.validate()
    fs = config.sample_rate_hz
    n_samples = int(round(config.duration_s * fs))
    duration_exact = n_samples / fs
    t = np.arange(n_samples, dtype=np.float64) / fs

    fade_samples = int(round((config.fade_ms / 1000.0) * fs))
    taper = _cosine_taper(n_samples, fade_samples)
    amp = 10.0 ** (config.amplitude_dbfs / 20.0)

    raw_chirp = signal.chirp(
        t,
        f0=config.f_start_hz,
        f1=config.f_end_hz,
        t1=duration_exact,
        method="linear",
    )
    x = amp * taper * raw_chirp
    energy = float(np.dot(x, x))
    if energy < 1e-12:
        raise RuntimeError("Degenerate linear chirp energy.")

    # For linear correlation fallback, inverse_filter stores normalized time-reversed chirp
    # and zero_lag_index corresponds to zero lag in fftconvolve / correlate.
    x_inv = x[::-1] / energy
    self_conv = signal.fftconvolve(x, x_inv, mode="full")
    zero_lag_index = int(np.argmax(np.abs(self_conv)))

    return SweepSignal(
        waveform=x,
        inverse_filter=x_inv,
        sample_rate_hz=fs,
        config=config,
        k_rate=None,
        zero_lag_index=zero_lag_index,
        self_conv_peak=float(self_conv[zero_lag_index]),
        waveform_sha256=_hash_waveform(x),
        effective_bandwidth_hz=config.effective_bandwidth_hz,
    )


def generate_excitation(config: ExcitationConfig) -> SweepSignal:
    """Dispatch to ESS (default) or linear chirp fallback."""
    if config.method == "ess":
        return generate_ess(config)
    if config.method == "linear_chirp":
        return generate_linear_chirp(config)
    raise ValueError(f"Unsupported excitation method: {config.method}")


def band_advisory(config: ExcitationConfig, geometry: PipeGeometry) -> list[str]:
    """Check excitation band against duct cutoff, Nyquist, and nominal range resolution."""
    warnings: list[str] = []
    f_cutoff = geometry.first_mode_cutoff_hz
    safe_cutoff = geometry.plane_wave_limit_hz
    if config.f_end_hz > safe_cutoff:
        warnings.append(
            f"Sweep upper frequency ({config.f_end_hz:.0f} Hz) exceeds 80% of first higher-order "
            f"duct mode cutoff ({f_cutoff:.0f} Hz for D={geometry.inner_diameter_mm:.1f} mm); "
            "1D plane-wave assumptions may degrade."
        )
    nyquist = config.sample_rate_hz / 2.0
    if config.f_end_hz > 0.9 * nyquist:
        warnings.append(
            f"Sweep upper frequency ({config.f_end_hz:.0f} Hz) is close to Nyquist ({nyquist:.0f} Hz)."
        )
    c = geometry.sound_speed_m_s
    nom_res_cm = (c / (2.0 * config.effective_bandwidth_hz)) * 100.0
    if nom_res_cm > 0.35 * geometry.length_cm:
        warnings.append(
            f"Nominal bandwidth range resolution ({nom_res_cm:.1f} cm) is large relative to "
            f"pipe length ({geometry.length_cm:.1f} cm)."
        )
    return warnings


def build_playback_schedule(
    sweep: SweepSignal,
    repetitions: int | None = None,
    output_channels: int = 1,
    selected_output_channel: int = 0,
    expected_max_echo_s: float = 0.05,
    latency_margin_s: float = 0.08,
    min_quiet_gap_s: float = 0.15,
) -> PlaybackSchedule:
    """Build a multi-sweep continuous playback schedule with verified quiet gaps.

    Places the mono sweep only on ``selected_output_channel`` and zeros on unused channels.
    """
    reps = sweep.config.repetitions if repetitions is None else int(repetitions)
    if reps < 1:
        raise ValueError("repetitions must be >= 1")
    if output_channels < 1:
        raise ValueError("output_channels must be >= 1")
    if not (0 <= selected_output_channel < output_channels):
        raise ValueError(
            f"selected_output_channel={selected_output_channel} out of range for {output_channels} channels"
        )

    fs = sweep.sample_rate_hz
    min_required_gap_s = max(min_quiet_gap_s, expected_max_echo_s + latency_margin_s)
    actual_gap_s = max(sweep.config.gap_s, min_required_gap_s)

    pre_roll_samples = int(round(sweep.config.pre_roll_s * fs))
    post_roll_samples = int(round(max(sweep.config.post_roll_s, min_required_gap_s) * fs))
    gap_samples = int(round(actual_gap_s * fs))
    sweep_samples = len(sweep.waveform)

    stride = sweep_samples + gap_samples
    total_samples = pre_roll_samples + (reps - 1) * stride + sweep_samples + post_roll_samples
    mono = np.zeros(total_samples, dtype=np.float64)
    onsets: list[int] = []
    for idx in range(reps):
        onset = pre_roll_samples + idx * stride
        mono[onset : onset + sweep_samples] = sweep.waveform
        onsets.append(onset)

    playback_2d = np.zeros((total_samples, output_channels), dtype=np.float32)
    playback_2d[:, selected_output_channel] = mono.astype(np.float32)

    return PlaybackSchedule(
        playback_2d=playback_2d,
        mono_reference=mono,
        sample_rate_hz=fs,
        onset_indices=onsets,
        sweep_samples=sweep_samples,
        pre_roll_samples=pre_roll_samples,
        post_roll_samples=post_roll_samples,
        inter_sweep_gap_samples=gap_samples,
        output_channels=output_channels,
        selected_output_channel=selected_output_channel,
        repetitions=reps,
    )


def segment_continuous_recording(
    recording_1d: np.ndarray,
    schedule: PlaybackSchedule,
    pre_margin_s: float = 0.05,
    post_margin_s: float | None = None,
) -> list[SegmentSlice]:
    """Slice a continuous multi-sweep capture into isolated per-sweep segments.

    Preserves each segment's original onset and local pre-roll so deconvolution
    uses a consistent local lag origin per sweep. Rejects schedules where the
    requested post-margin overlaps the next sweep's pre-margin.
    """
    rec = np.asarray(recording_1d, dtype=np.float64)
    if rec.ndim != 1:
        raise ValueError("recording_1d must be a 1-D mono array.")

    fs = schedule.sample_rate_hz
    pre_samples = min(int(round(pre_margin_s * fs)), schedule.pre_roll_samples)
    if post_margin_s is None:
        # Leave safety guard before next sweep onset
        if schedule.repetitions > 1:
            post_samples = max(0, schedule.inter_sweep_gap_samples - pre_samples)
        else:
            post_samples = schedule.post_roll_samples
    else:
        post_samples = int(round(post_margin_s * fs))

    if schedule.repetitions > 1:
        available_between = schedule.inter_sweep_gap_samples
        if post_samples + pre_samples > available_between:
            raise ValueError(
                f"Sweep schedule overlap: post_margin ({post_samples}) + pre_margin ({pre_samples}) "
                f"> inter_sweep_gap ({available_between}). Lengthen gap_s before capturing."
            )

    segments: list[SegmentSlice] = []
    for idx, onset in enumerate(schedule.onset_indices):
        seg_start = max(0, onset - pre_samples)
        seg_end = onset + schedule.sweep_samples + post_samples
        if idx + 1 < schedule.repetitions:
            next_onset = schedule.onset_indices[idx + 1]
            if seg_end > next_onset:
                raise ValueError(
                    f"Segment {idx} end ({seg_end}) overlaps next sweep onset ({next_onset})."
                )
        if seg_end > len(rec):
            raise ValueError(
                f"Recording too short for sweep {idx}: need {seg_end} samples, got {len(rec)}."
            )
        segments.append(
            SegmentSlice(
                sweep_index=idx,
                samples=rec[seg_start:seg_end].copy(),
                segment_start_sample=seg_start,
                onset_sample=onset,
                local_pre_roll_samples=onset - seg_start,
            )
        )
    return segments
