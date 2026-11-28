"""Deterministic seeded synthetic acoustic pipe recordings for testing and labeled demos."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from antraphon.config import AudioDeviceConfig, ExcitationConfig, PipeGeometry
from antraphon.dsp import fractional_shift
from antraphon.excitation import PlaybackSchedule, SweepSignal, build_playback_schedule


@dataclass
class SyntheticEcho:
    """Single discrete acoustic reflection in test-pipe coordinates."""

    distance_cm: float  # Distance from test-pipe entrance (x = 0)
    amplitude: float  # Signed reflection amplitude relative to direct coupling
    label: str = "echo"


@dataclass
class SyntheticPipeScenario:
    """Parameterized acoustic propagation model feeding the real DSP pipeline."""

    geometry: PipeGeometry
    direct_amplitude: float = 0.65
    latency_ms: float = 12.4  # Arbitrary common playback/capture latency offset
    far_end_amplitude: float = -0.11  # Open end typically inverts pressure
    obstructions: list[SyntheticEcho] = field(default_factory=list)
    include_reverberations: bool = False
    reverberation_planes: tuple[str, ...] = ("entrance",)  # "entrance" (p=0), "standoff" (p=-S)
    reverberation_decay: float = 0.45
    noise_std: float = 0.0025
    per_sweep_jitter_samples: float = 0.35
    per_sweep_gain_jitter: float = 0.03
    per_sweep_attenuation_db: float = 0.0  # Simulate gradual drift / adaptive suppression
    harmonic_2_coeff: float = 0.0  # Weakly nonlinear a2 * y^2
    harmonic_3_coeff: float = 0.0  # Weakly nonlinear a3 * y^3
    soft_clip_limit: float | None = None
    hard_clip_limit: float | None = None
    seed: int = 42


def _apply_nonlinearities(
    sig: np.ndarray,
    a2: float,
    a3: float,
    soft_clip_limit: float | None,
    hard_clip_limit: float | None,
) -> np.ndarray:
    y = sig.copy()
    if a2 != 0.0 or a3 != 0.0:
        y = y + a2 * (sig**2) + a3 * (sig**3)
    if soft_clip_limit is not None and soft_clip_limit > 0.0:
        y = soft_clip_limit * np.tanh(y / soft_clip_limit)
    if hard_clip_limit is not None and hard_clip_limit > 0.0:
        y = np.clip(y, -hard_clip_limit, hard_clip_limit)
    return y


def synthesize_continuous_recording(
    sweep: SweepSignal,
    schedule: PlaybackSchedule,
    scenario: SyntheticPipeScenario,
) -> np.ndarray:
    """Synthesize a continuous multi-sweep mono recording through the pipe impulse model.

    Produces a raw PCM signal that enters the EXACT same segmentation, deconvolution,
    alignment, baseline subtraction, and detection code as live hardware captures.
    """
    rng = np.random.default_rng(scenario.seed)
    fs = sweep.sample_rate_hz
    c = scenario.geometry.sound_speed_m_s
    standoff_m = scenario.geometry.standoff_m
    length_m = scenario.geometry.length_m

    total_len = len(schedule.mono_reference)
    y_total = np.zeros(total_len, dtype=np.float64)

    # Pre-build list of echoes (distance in meters from fixture entrance = x + standoff_m)
    echoes: list[tuple[float, float]] = []
    # Direct path at delay 0 relative to latency
    echoes.append((0.0, scenario.direct_amplitude))
    # Far-end reflection at L + S
    if abs(scenario.far_end_amplitude) > 0.0:
        echoes.append((2.0 * (length_m + standoff_m) / c, scenario.far_end_amplitude))

    for obs in scenario.obstructions:
        x_m = obs.distance_cm / 100.0
        dt_s = 2.0 * (x_m + standoff_m) / c
        echoes.append((dt_s, obs.amplitude))
        if scenario.include_reverberations:
            for plane in scenario.reverberation_planes:
                p_m = 0.0 if plane == "entrance" else -standoff_m
                for k in (2, 3):
                    xk_m = p_m + k * (x_m - p_m)
                    if 0.0 < xk_m <= length_m + 0.15:
                        dt_k = 2.0 * (xk_m + standoff_m) / c
                        amp_k = obs.amplitude * (scenario.reverberation_decay ** (k - 1))
                        echoes.append((dt_k, amp_k))

    # Build per-sweep waveforms with optional jitter, drift, and distortion
    sweep_len = len(sweep.waveform)
    max_delay_samples = int(
        np.ceil((scenario.latency_ms / 1000.0 + max(d for d, _ in echoes)) * fs)
    ) + 64
    buf_len = sweep_len + max_delay_samples + 128

    for idx, onset in enumerate(schedule.onset_indices):
        jitter = (
            float(rng.uniform(-scenario.per_sweep_jitter_samples, scenario.per_sweep_jitter_samples))
            if scenario.per_sweep_jitter_samples > 0.0
            else 0.0
        )
        gain_jit = (
            1.0 + float(rng.uniform(-scenario.per_sweep_gain_jitter, scenario.per_sweep_gain_jitter))
            if scenario.per_sweep_gain_jitter > 0.0
            else 1.0
        )
        drift_gain = 10.0 ** ((idx * scenario.per_sweep_attenuation_db) / 20.0)
        base_delay_samples = (scenario.latency_ms / 1000.0) * fs + jitter

        # Pad sweep into local buffer before shifting to avoid wrap-around
        padded_tx = np.zeros(buf_len, dtype=np.float64)
        padded_tx[:sweep_len] = sweep.waveform

        sweep_rx = np.zeros(buf_len, dtype=np.float64)
        for dt_s, amp in echoes:
            shift = base_delay_samples + dt_s * fs
            sweep_rx += (amp * gain_jit * drift_gain) * fractional_shift(padded_tx, shift)

        sweep_rx = _apply_nonlinearities(
            sweep_rx,
            a2=scenario.harmonic_2_coeff,
            a3=scenario.harmonic_3_coeff,
            soft_clip_limit=scenario.soft_clip_limit,
            hard_clip_limit=scenario.hard_clip_limit,
        )

        end_idx = min(total_len, onset + buf_len)
        write_len = end_idx - onset
        if write_len > 0:
            y_total[onset:end_idx] += sweep_rx[:write_len]

    if scenario.noise_std > 0.0:
        y_total += rng.normal(0.0, scenario.noise_std, size=total_len)

    return y_total


def make_synthetic_audio_config(sample_rate_hz: int = 48000) -> AudioDeviceConfig:
    """Return a clearly labeled synthetic AudioDeviceConfig (never masquerades as live)."""
    return AudioDeviceConfig(
        input_id=None,
        output_id=None,
        input_name="SYNTHETIC_VIRTUAL_MIC",
        output_name="SYNTHETIC_VIRTUAL_SPEAKER",
        host_api_name="SYNTHETIC",
        sample_rate_hz=sample_rate_hz,
        input_channels=1,
        output_channels=1,
        selected_input_channel=0,
        selected_output_channel=0,
        audio_mode="synthetic",
        dtype="float32",
        gain_note="synthetic_fixed_gain",
    )


def synthesize_open_cap_scan_suite(
    geometry: PipeGeometry,
    excitation: ExcitationConfig,
    obstruction_cm: float | None = 45.0,
    obstruction_amplitude: float = 0.14,
    include_reverberations: bool = False,
    reverberation_planes: tuple[str, ...] = ("entrance",),
    latency_open_ms: float = 11.2,
    latency_cap_ms: float = 14.7,
    latency_scan_ms: float = 19.3,
    noise_std: float = 0.002,
    seed: int = 100,
) -> tuple[SweepSignal, PlaybackSchedule, np.ndarray, np.ndarray, np.ndarray]:
    """Generate matching synthetic open-pipe, rigid-cap, and test-scan continuous recordings."""
    from antraphon.excitation import generate_excitation

    sweep = generate_excitation(excitation)
    schedule = build_playback_schedule(sweep, repetitions=excitation.repetitions)

    open_scn = SyntheticPipeScenario(
        geometry=geometry,
        latency_ms=latency_open_ms,
        far_end_amplitude=-0.10,
        obstructions=[],
        noise_std=noise_std,
        seed=seed,
    )
    cap_scn = SyntheticPipeScenario(
        geometry=geometry,
        latency_ms=latency_cap_ms,
        far_end_amplitude=+0.22,  # Rigid cap reflects strongly without polarity inversion
        obstructions=[],
        noise_std=noise_std,
        seed=seed + 1,
    )
    obs_list = (
        [SyntheticEcho(distance_cm=obstruction_cm, amplitude=obstruction_amplitude, label="stopper")]
        if obstruction_cm is not None
        else []
    )
    # A solid obstruction attenuates the far-end open reflection
    scan_far_amp = -0.02 if obstruction_cm is not None else -0.10
    scan_scn = SyntheticPipeScenario(
        geometry=geometry,
        latency_ms=latency_scan_ms,
        far_end_amplitude=scan_far_amp,
        obstructions=obs_list,
        include_reverberations=include_reverberations,
        reverberation_planes=reverberation_planes,
        noise_std=noise_std,
        seed=seed + 2,
    )

    y_open = synthesize_continuous_recording(sweep, schedule, open_scn)
    y_cap = synthesize_continuous_recording(sweep, schedule, cap_scn)
    y_scan = synthesize_continuous_recording(sweep, schedule, scan_scn)
    return sweep, schedule, y_open, y_cap, y_scan
