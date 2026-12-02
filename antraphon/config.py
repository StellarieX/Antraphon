"""Shared configuration dataclasses and acoustic physics constants."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

SCHEMA_VERSION = "1.0.0"


@dataclass(frozen=True)
class InspectionPosition:
    """Operator-assigned identity for one pipe in one inspection."""

    inspection_id: str
    pipe_end: Literal["A", "B"]

    @classmethod
    def parse(cls, inspection_id: str = "", pipe_end: str = "") -> InspectionPosition | None:
        inspection_id = inspection_id.strip()
        pipe_end = pipe_end.strip().upper()
        if not inspection_id and not pipe_end:
            return None
        if not inspection_id or len(inspection_id) > 80 or pipe_end not in ("A", "B"):
            raise ValueError("Enter an inspection ID of 1–80 characters and select pipe end A or B.")
        return cls(inspection_id, pipe_end)


def speed_of_sound_m_s(temperature_c: float = 20.0) -> float:
    """Return dry-air speed of sound in m/s using the linear approximation."""
    return 331.3 + 0.606 * float(temperature_c)


def duct_cutoff_hz(inner_diameter_mm: float, temperature_c: float = 20.0) -> float:
    """First higher-order circular duct mode cutoff: f_c = 1.841 * c / (pi * D)."""
    if inner_diameter_mm <= 0.0:
        raise ValueError("inner_diameter_mm must be positive")
    diameter_m = float(inner_diameter_mm) / 1000.0
    return 1.841 * speed_of_sound_m_s(temperature_c) / (math.pi * diameter_m)


@dataclass
class PipeGeometry:
    """Physical test pipe and fixture geometry (measured by the operator)."""

    length_cm: float
    inner_diameter_mm: float
    standoff_cm: float = 0.0
    temperature_c: float = 20.0
    temperature_assumed: bool = True
    fixture_id: str = "default"

    def validate(self) -> None:
        if not all(
            math.isfinite(float(v))
            for v in (self.length_cm, self.inner_diameter_mm, self.standoff_cm, self.temperature_c)
        ):
            raise ValueError("PipeGeometry dimensions and temperature_c must be finite numbers.")
        if self.length_cm <= 0.0:
            raise ValueError("Pipe length_cm must be positive.")
        if self.inner_diameter_mm <= 0.0:
            raise ValueError("Pipe inner_diameter_mm must be positive.")
        if self.standoff_cm < 0.0:
            raise ValueError("Standoff length standoff_cm cannot be negative.")
        if not (-20.0 <= self.temperature_c <= 70.0):
            raise ValueError("temperature_c out of plausible indoor/field range [-20, 70].")

    @property
    def length_m(self) -> float:
        return self.length_cm / 100.0

    @property
    def standoff_m(self) -> float:
        return self.standoff_cm / 100.0

    @property
    def sound_speed_m_s(self) -> float:
        return speed_of_sound_m_s(self.temperature_c)

    @property
    def first_mode_cutoff_hz(self) -> float:
        return duct_cutoff_hz(self.inner_diameter_mm, self.temperature_c)

    @property
    def plane_wave_limit_hz(self) -> float:
        return 0.80 * self.first_mode_cutoff_hz

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PipeGeometry:
        return cls(
            length_cm=float(data["length_cm"]),
            inner_diameter_mm=float(data["inner_diameter_mm"]),
            standoff_cm=float(data.get("standoff_cm", 0.0)),
            temperature_c=float(data.get("temperature_c", 20.0)),
            temperature_assumed=bool(data.get("temperature_assumed", True)),
            fixture_id=str(data.get("fixture_id", "default")),
        )


@dataclass
class ExcitationConfig:
    """Acoustic sweep excitation parameters."""

    method: Literal["ess", "linear_chirp"] = "ess"
    sample_rate_hz: int = 48000
    f_start_hz: float = 1000.0
    f_end_hz: float = 6000.0
    duration_s: float = 0.8
    fade_ms: float = 15.0
    pre_roll_s: float = 0.22
    post_roll_s: float = 0.40
    gap_s: float = 0.40
    repetitions: int = 5
    amplitude_dbfs: float = -12.0
    continuous_stream: bool = True

    def validate(self) -> None:
        if self.method not in ("ess", "linear_chirp"):
            raise ValueError(f"Unsupported excitation method: {self.method}")
        if not all(
            math.isfinite(float(v))
            for v in (
                self.f_start_hz,
                self.f_end_hz,
                self.duration_s,
                self.fade_ms,
                self.pre_roll_s,
                self.post_roll_s,
                self.gap_s,
                self.amplitude_dbfs,
            )
        ):
            raise ValueError("Excitation parameters must be finite numbers.")
        if self.sample_rate_hz < 8000:
            raise ValueError("sample_rate_hz must be at least 8000 Hz.")
        nyquist = self.sample_rate_hz / 2.0
        if not (20.0 <= self.f_start_hz < self.f_end_hz < nyquist):
            raise ValueError(
                f"Invalid sweep band [{self.f_start_hz}, {self.f_end_hz}] Hz for fs={self.sample_rate_hz} Hz."
            )
        if self.duration_s <= 0.05:
            raise ValueError("duration_s must be > 0.05 s.")
        if self.fade_ms < 0.0 or (2.0 * self.fade_ms / 1000.0) >= self.duration_s:
            raise ValueError("fade_ms is too long for duration_s.")
        if self.pre_roll_s < 0.05:
            raise ValueError("pre_roll_s must be >= 0.05 s.")
        if self.post_roll_s < 0.15:
            raise ValueError("post_roll_s must be >= 0.15 s.")
        if self.gap_s < 0.15:
            raise ValueError("gap_s must be >= 0.15 s.")
        if self.repetitions < 1:
            raise ValueError("repetitions must be >= 1.")
        if self.amplitude_dbfs > -1.0 or self.amplitude_dbfs < -48.0:
            raise ValueError("amplitude_dbfs must be within [-48, -1] dBFS for safe playback.")

    @property
    def effective_bandwidth_hz(self) -> float:
        return max(1.0, self.f_end_hz - self.f_start_hz)

    def validate_for_geometry(self, geometry: PipeGeometry) -> None:
        geometry.validate()
        if self.f_end_hz > geometry.plane_wave_limit_hz:
            raise ValueError(f"Sweep end exceeds the {geometry.plane_wave_limit_hz:.0f} Hz limit for this pipe.")
        if self.f_start_hz >= self.f_end_hz:
            raise ValueError(f"Lower the sweep start below {self.f_end_hz:.0f} Hz for this pipe.")
        self.validate()

    @classmethod
    def for_geometry(
        cls,
        geometry: PipeGeometry,
        sample_rate_hz: int = 48000,
        method: Literal["ess", "linear_chirp"] = "ess",
        f_start_hz: float | None = None,
        f_end_hz: float | None = None,
        repetitions: int = 5,
        amplitude_dbfs: float = -12.0,
    ) -> ExcitationConfig:
        """Choose sweep duration, quiet gap, and upper band tailored to pipe geometry.

        For short pipes (L <= 75 cm, round-trip time < 4.5 ms), uses fast 0.30 s sweeps
        with 0.15 s quiet gaps (~2.2 s total capture for 5 reps) to minimize hand tremor
        and OS adaptive gain clamping while maintaining >30x echo tail clearance.
        """
        geometry.validate()
        for name, val in (("f_start_hz", f_start_hz), ("f_end_hz", f_end_hz), ("amplitude_dbfs", amplitude_dbfs)):
            if val is not None and not math.isfinite(float(val)):
                raise ValueError(f"{name} must be a finite number.")
        limit_f_end = math.floor(min(geometry.plane_wave_limit_hz, 0.42 * sample_rate_hz))
        headroom_f_end = math.floor(min(0.99 * geometry.plane_wave_limit_hz, 0.42 * sample_rate_hz))
        if f_end_hz is None:
            chosen_end = min(8000.0, headroom_f_end)
        elif float(f_end_hz) > limit_f_end:
            chosen_end = headroom_f_end
        else:
            chosen_end = float(f_end_hz)
        chosen_start = float(f_start_hz) if f_start_hz is not None else min(1000.0, chosen_end / 2.0)
        if chosen_start >= chosen_end:
            chosen_start = max(20.0, min(chosen_end * 0.45, chosen_end - 100.0))

        if geometry.length_cm <= 75.0:
            return cls(
                method=method,
                sample_rate_hz=sample_rate_hz,
                f_start_hz=chosen_start,
                f_end_hz=chosen_end,
                duration_s=0.30,
                fade_ms=10.0,
                pre_roll_s=0.12,
                post_roll_s=0.20,
                gap_s=0.15,
                repetitions=repetitions,
                amplitude_dbfs=amplitude_dbfs,
            )
        return cls(
            method=method,
            sample_rate_hz=sample_rate_hz,
            f_start_hz=chosen_start,
            f_end_hz=chosen_end,
            duration_s=0.80,
            fade_ms=15.0,
            pre_roll_s=0.22,
            post_roll_s=0.40,
            gap_s=0.40,
            repetitions=repetitions,
            amplitude_dbfs=amplitude_dbfs,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExcitationConfig:
        return cls(
            method=data.get("method", "ess"),
            sample_rate_hz=int(data["sample_rate_hz"]),
            f_start_hz=float(data["f_start_hz"]),
            f_end_hz=float(data["f_end_hz"]),
            duration_s=float(data.get("duration_s", 0.8)),
            fade_ms=float(data.get("fade_ms", 15.0)),
            pre_roll_s=float(data.get("pre_roll_s", 0.22)),
            post_roll_s=float(data.get("post_roll_s", 0.40)),
            gap_s=float(data.get("gap_s", 0.40)),
            repetitions=int(data.get("repetitions", 5)),
            amplitude_dbfs=float(data.get("amplitude_dbfs", -12.0)),
            continuous_stream=bool(data.get("continuous_stream", True)),
        )


@dataclass
class AudioDeviceConfig:
    """Negotiated native audio I/O configuration persisted across runs."""

    input_id: int | None
    output_id: int | None
    input_name: str
    output_name: str
    host_api_name: str
    sample_rate_hz: int
    input_channels: int = 1
    output_channels: int = 1
    selected_input_channel: int = 0
    selected_output_channel: int = 0
    audio_mode: str = "shared"
    dtype: str = "float32"
    gain_note: str = "manual_system_gain"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AudioDeviceConfig:
        return cls(
            input_id=data.get("input_id"),
            output_id=data.get("output_id"),
            input_name=str(data.get("input_name", "unknown")),
            output_name=str(data.get("output_name", "unknown")),
            host_api_name=str(data.get("host_api_name", "unknown")),
            sample_rate_hz=int(data["sample_rate_hz"]),
            input_channels=int(data.get("input_channels", 1)),
            output_channels=int(data.get("output_channels", 1)),
            selected_input_channel=int(data.get("selected_input_channel", 0)),
            selected_output_channel=int(data.get("selected_output_channel", 0)),
            audio_mode=str(data.get("audio_mode", "shared")),
            dtype=str(data.get("dtype", "float32")),
            gain_note=str(data.get("gain_note", "manual_system_gain")),
        )


@dataclass
class DetectionConfig:
    """Conservative, configurable thresholds for candidate detection and quality gates."""

    use_hilbert_envelope: bool = True
    apply_bandpass: bool = True
    near_end_exclusion_cm: float = 12.0
    far_end_margin_cm: float = 8.0
    threshold_noise_sigma: float = 6.0
    min_peak_relative_to_direct: float = 0.008
    min_prominence_sigma: float = 4.0
    min_sweep_agreement_fraction: float = 0.6
    max_repeatability_spread_cm: float = 8.0
    min_direct_peak_amplitude: float = 1e-4
    max_clipping_fraction: float = 0.001
    clip_threshold: float = 0.99
    min_direct_snr_db: float = 12.0
    min_cancellation_db: float = 12.0
    target_cancellation_db: float = 18.0
    gain_bounds: tuple[float, float] = (0.5, 2.0)
    max_alignment_shift_ms: float = 40.0
    direct_window_pre_ms: float = 0.8
    direct_window_post_ms: float = 2.0
    min_valid_sweeps: int = 3
    reverberation_tolerance_factor: float = 1.25
    stft_nperseg_48k: int = 64
    stft_hop: int = 3
    stft_nfft: int = 256
    validated_fault_classes: list[str] = field(default_factory=list)

    @classmethod
    def for_geometry(cls, geometry: PipeGeometry, webaudio: bool = False) -> DetectionConfig:
        """Return detection parameters adapted to pipe length and capture backend.

        When ``webaudio=True`` (mobile Safari Web Audio), widens scalar direct-window
        ``gain_bounds`` to tolerate OS-enforced automatic gain control (AGC) shifts
        between calibration and scan while keeping strict waveform correlation,
        polarity, and direct-window cancellation gates intact.
        """
        gain_bounds = (0.08, 12.0) if webaudio else (0.5, 2.0)
        # Mobile browser sweeps can see a sweep-0 hand-tap or AEC transient; require full
        # per-sweep agreement (5/5 on 5-rep scans) to eliminate transient false positives.
        sweep_agree = 0.85 if webaudio else 0.60
        if geometry.length_cm <= 75.0:
            # On a 50 cm pipe, a 25 cm reflection arrives at ~1.45 ms; keep the direct
            # alignment window tightly around t=0 so internal echoes never skew gain/alignment.
            return cls(
                near_end_exclusion_cm=9.0,
                far_end_margin_cm=6.0,
                min_sweep_agreement_fraction=sweep_agree,
                direct_window_pre_ms=0.45,
                direct_window_post_ms=0.45,
                gain_bounds=gain_bounds,
                stft_nperseg_48k=32,
                stft_hop=2,
                stft_nfft=256,
            )
        return cls(gain_bounds=gain_bounds, min_sweep_agreement_fraction=sweep_agree)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
