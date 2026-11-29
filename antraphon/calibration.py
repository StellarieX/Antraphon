"""Calibration lifecycle, atomic manifest persistence, and compatibility validation."""

from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from antraphon.audio import AudioDeviceInfo, list_audio_devices, save_wav
from antraphon.config import (
    SCHEMA_VERSION,
    AudioDeviceConfig,
    DetectionConfig,
    ExcitationConfig,
    PipeGeometry,
)
from antraphon.detection import resample_baseline_for_temperature, time_to_range_m
from antraphon.dsp import (
    AggregatedResponse,
    align_and_scale_sweep,
    compute_differential,
    compute_direct_window_slice,
    compute_envelope,
    process_sweep_segments,
)
from antraphon.excitation import PlaybackSchedule, SweepSignal, segment_continuous_recording


@dataclass
class CapCalibrationData:
    """Validated far-end rigid-cap timing and empirical boundary-change reference."""

    cap_id: str
    parent_calibration_id: str
    created_utc: str
    t_cap_s: float
    cap_peak_amplitude: float
    cap_signed_peak: float
    cap_snr_sigma: float
    cap_valid: bool
    cap_npz_relpath: str
    cap_wav_relpath: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cap_id": self.cap_id,
            "parent_calibration_id": self.parent_calibration_id,
            "created_utc": self.created_utc,
            "t_cap_s": self.t_cap_s,
            "cap_peak_amplitude": self.cap_peak_amplitude,
            "cap_signed_peak": self.cap_signed_peak,
            "cap_snr_sigma": self.cap_snr_sigma,
            "cap_valid": self.cap_valid,
            "cap_npz_relpath": self.cap_npz_relpath,
            "cap_wav_relpath": self.cap_wav_relpath,
            "warnings": self.warnings,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CapCalibrationData:
        return cls(
            cap_id=str(data["cap_id"]),
            parent_calibration_id=str(data["parent_calibration_id"]),
            created_utc=str(data["created_utc"]),
            t_cap_s=float(data["t_cap_s"]),
            cap_peak_amplitude=float(data["cap_peak_amplitude"]),
            cap_signed_peak=float(data["cap_signed_peak"]),
            cap_snr_sigma=float(data["cap_snr_sigma"]),
            cap_valid=bool(data["cap_valid"]),
            cap_npz_relpath=str(data["cap_npz_relpath"]),
            cap_wav_relpath=str(data["cap_wav_relpath"]),
            warnings=list(data.get("warnings", [])),
        )


@dataclass
class CalibrationSession:
    """Immutable open-pipe calibration session (with optional attached far-end cap)."""

    schema_version: str
    calibration_id: str
    created_utc: str
    mode: str  # "live" | "synthetic"
    audio: AudioDeviceConfig
    excitation: ExcitationConfig
    geometry: PipeGeometry
    waveform_sha256: str
    window_pre_s: float
    window_post_s: float
    valid: bool
    open_npz_relpath: str
    open_wav_relpath: str
    quality_metrics: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    cap: CapCalibrationData | None = None

    # Runtime-loaded arrays (populated by load_calibration_arrays)
    h_base: np.ndarray | None = field(default=None, repr=False)
    baseline_mad: np.ndarray | None = field(default=None, repr=False)
    time_s: np.ndarray | None = field(default=None, repr=False)
    cap_delta_template: np.ndarray | None = field(default=None, repr=False)
    empty_pipe_drift_floor: float | None = None

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "calibration_id": self.calibration_id,
            "created_utc": self.created_utc,
            "mode": self.mode,
            "audio": self.audio.to_dict(),
            "excitation": self.excitation.to_dict(),
            "geometry": self.geometry.to_dict(),
            "waveform_sha256": self.waveform_sha256,
            "window_pre_s": self.window_pre_s,
            "window_post_s": self.window_post_s,
            "valid": self.valid,
            "open_npz_relpath": self.open_npz_relpath,
            "open_wav_relpath": self.open_wav_relpath,
            "quality_metrics": self.quality_metrics,
            "warnings": self.warnings,
            "cap": self.cap.to_dict() if self.cap is not None else None,
            "empty_pipe_drift_floor": self.empty_pipe_drift_floor,
        }

    @classmethod
    def from_manifest_dict(cls, data: dict[str, Any]) -> CalibrationSession:
        if data.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported calibration schema_version: {data.get('schema_version')} "
                f"(expected {SCHEMA_VERSION})."
            )
        cap_raw = data.get("cap")
        return cls(
            schema_version=str(data["schema_version"]),
            calibration_id=str(data["calibration_id"]),
            created_utc=str(data["created_utc"]),
            mode=str(data.get("mode", "live")),
            audio=AudioDeviceConfig.from_dict(data["audio"]),
            excitation=ExcitationConfig.from_dict(data["excitation"]),
            geometry=PipeGeometry.from_dict(data["geometry"]),
            waveform_sha256=str(data["waveform_sha256"]),
            window_pre_s=float(data.get("window_pre_s", 0.005)),
            window_post_s=float(data.get("window_post_s", 0.060)),
            valid=bool(data.get("valid", False)),
            open_npz_relpath=str(data["open_npz_relpath"]),
            open_wav_relpath=str(data["open_wav_relpath"]),
            quality_metrics=dict(data.get("quality_metrics", {})),
            warnings=list(data.get("warnings", [])),
            cap=CapCalibrationData.from_dict(cap_raw) if cap_raw else None,
            empty_pipe_drift_floor=data.get("empty_pipe_drift_floor"),
        )


def compute_window_post_s(geometry: PipeGeometry) -> float:
    """Choose impulse-response capture window covering 2*(L+S)/c plus generous echo margin."""
    c = geometry.sound_speed_m_s
    two_way_s = 2.0 * (geometry.length_m + geometry.standoff_m) / c
    return max(0.045, two_way_s * 1.8 + 0.020)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON via a sibling temp file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def build_open_calibration(
    raw_audio: np.ndarray,
    selected_mono: np.ndarray,
    schedule: PlaybackSchedule,
    sweep: SweepSignal,
    audio_cfg: AudioDeviceConfig,
    geometry: PipeGeometry,
    det_cfg: DetectionConfig,
    runs_dir: Path,
    mode: str = "live",
    clip_fraction: float = 0.0,
    is_silent: bool = False,
    stream_flags: list[str] | None = None,
    activate: bool = True,
) -> tuple[CalibrationSession, AggregatedResponse]:
    """Process open-pipe baseline sweeps, persist immutable data, and atomically update manifest.

    If calibration fails quality checks, the session is returned with ``valid=False`` and
    any pre-existing valid ``active_calibration.json`` is NEVER overwritten.
    """
    geometry.validate()
    if mode == "live":
        sweep.config.validate_for_geometry(geometry)
    quiet_cutoff_s = max(0.0015, 3.0 / max(sweep.config.effective_bandwidth_hz, 1.0))
    window_pre_s = max(0.005, min(0.025, quiet_cutoff_s + 0.0035))
    window_post_s = compute_window_post_s(geometry)
    segments = segment_continuous_recording(selected_mono, schedule)

    clip_flags = [
        bool(np.mean(np.abs(seg.samples) >= det_cfg.clip_threshold) > det_cfg.max_clipping_fraction)
        for seg in segments
    ]
    agg, _ = process_sweep_segments(
        segments=segments,
        sweep=sweep,
        det_cfg=det_cfg,
        ref_ir=None,
        window_post_s=window_post_s,
        window_pre_s=window_pre_s,
        clip_flags=clip_flags,
    )

    warnings: list[str] = []
    if agg.drift.warning:
        warnings.append(agg.drift.warning)
    if stream_flags:
        warnings.append(f"Audio stream flags during calibration: {', '.join(stream_flags)}.")

    direct_mask = np.abs(agg.time_s) <= 0.0025
    direct_peak = float(np.max(np.abs(agg.h_median[direct_mask]))) if np.any(direct_mask) else 0.0
    quiet_mask = agg.time_s < -quiet_cutoff_s
    if not np.any(quiet_mask):
        two_way_s = 2.0 * (geometry.length_m + geometry.standoff_m) / max(geometry.sound_speed_m_s, 1.0)
        quiet_mask = agg.time_s > (two_way_s + 0.005)
    quiet_noise = (
        1.4826 * float(np.median(np.abs(agg.h_median[quiet_mask] - np.median(agg.h_median[quiet_mask]))))
        if np.any(quiet_mask)
        else 1e-6
    )
    direct_snr_db = 20.0 * float(np.log10(max(direct_peak, 1e-12) / max(quiet_noise, 1e-12)))

    reasons: list[str] = []
    if is_silent or direct_peak < det_cfg.min_direct_peak_amplitude:
        reasons.append("Open-pipe capture is silent or direct path too weak.")
    if clip_fraction > det_cfg.max_clipping_fraction:
        reasons.append(f"Clipping detected ({clip_fraction * 100:.2f}%).")
    if len(agg.kept_indices) < min(det_cfg.min_valid_sweeps, max(1, len(segments))):
        reasons.append(
            f"Too few valid aligned sweeps ({len(agg.kept_indices)}/{len(segments)})."
        )
    if direct_snr_db < det_cfg.min_direct_snr_db:
        reasons.append(f"Direct SNR too low ({direct_snr_db:.1f} dB).")
    if agg.kept_indices and agg.median_cancellation_db < det_cfg.min_cancellation_db:
        reasons.append(
            f"Poor inter-sweep stability ({agg.median_cancellation_db:.1f} dB cancellation)."
        )

    valid = len(reasons) == 0
    warnings.extend(reasons)

    cal_id = f"cal_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    cal_dir = runs_dir / "calibrations" / cal_id
    cal_dir.mkdir(parents=True, exist_ok=True)

    wav_path = cal_dir / "open_raw.wav"
    npz_path = cal_dir / "open_calibration.npz"
    save_wav(wav_path, raw_audio, audio_cfg.sample_rate_hz)
    np.savez_compressed(
        npz_path,
        h_base=agg.h_median,
        baseline_mad=agg.mad,
        time_s=agg.time_s,
        reference_waveform=sweep.waveform,
        sweep_irs=np.vstack([a.ir_scaled for a in agg.aligned_sweeps]),
    )

    session = CalibrationSession(
        schema_version=SCHEMA_VERSION,
        calibration_id=cal_id,
        created_utc=datetime.now(timezone.utc).isoformat(),
        mode=mode,
        audio=audio_cfg,
        excitation=sweep.config,
        geometry=geometry,
        waveform_sha256=sweep.waveform_sha256,
        window_pre_s=window_pre_s,
        window_post_s=window_post_s,
        valid=valid,
        open_npz_relpath=str(npz_path.relative_to(runs_dir)),
        open_wav_relpath=str(wav_path.relative_to(runs_dir)),
        quality_metrics={
            "kept_sweeps": len(agg.kept_indices),
            "total_sweeps": len(agg.aligned_sweeps),
            "direct_peak": round(direct_peak, 6),
            "direct_snr_db": round(direct_snr_db, 2),
            "median_cancellation_db": round(agg.median_cancellation_db, 2),
            "sweep_drift_db": (
                round(agg.drift.drift_db, 2) if agg.drift.drift_db is not None else None
            ),
        },
        warnings=warnings,
        h_base=agg.h_median,
        baseline_mad=agg.mad,
        time_s=agg.time_s,
    )

    atomic_write_json(cal_dir / "metadata.json", session.to_manifest_dict())
    if activate and valid:
        atomic_write_json(runs_dir / "active_calibration.json", session.to_manifest_dict())

    return session, agg


def attach_cap_calibration(
    open_session: CalibrationSession,
    raw_audio: np.ndarray,
    selected_mono: np.ndarray,
    schedule: PlaybackSchedule,
    sweep: SweepSignal,
    audio_cfg: AudioDeviceConfig,
    det_cfg: DetectionConfig,
    runs_dir: Path,
    activate: bool = True,
) -> tuple[CalibrationSession, CapCalibrationData]:
    """Attach a far-end rigid-cap calibration to a validated matching open-pipe calibration.

    Refuses to attach to an invalid or incompatible open calibration and never overwrites
    a valid active manifest on failure.
    """
    if not open_session.valid:
        raise ValueError("Cannot attach cap calibration to an invalid open-pipe calibration.")
    if open_session.waveform_sha256 != sweep.waveform_sha256:
        raise ValueError("Cap calibration excitation waveform does not match open-pipe baseline.")
    if open_session.audio.sample_rate_hz != audio_cfg.sample_rate_hz:
        raise ValueError("Cap calibration sample rate does not match open-pipe baseline.")
    if open_session.audio.selected_input_channel != audio_cfg.selected_input_channel:
        raise ValueError("Cap calibration input channel does not match open-pipe baseline.")

    loaded = load_calibration_arrays(open_session, runs_dir)
    assert loaded.h_base is not None and loaded.baseline_mad is not None and loaded.time_s is not None

    segments = segment_continuous_recording(selected_mono, schedule)
    agg, _ = process_sweep_segments(
        segments=segments,
        sweep=sweep,
        det_cfg=det_cfg,
        ref_ir=loaded.h_base,
        window_post_s=loaded.window_post_s,
        window_pre_s=loaded.window_pre_s,
    )

    h_cap_delta = compute_differential(agg.h_median, loaded.h_base)
    env = compute_envelope(h_cap_delta, use_hilbert=det_cfg.use_hilbert_envelope)
    c = loaded.geometry.sound_speed_m_s
    expected_t_cap = 2.0 * (loaded.geometry.length_m + loaded.geometry.standoff_m) / c
    # Search window around expected two-way far-end arrival allowing fixture offset / end correction
    search_margin_s = max(0.0025, 0.35 * expected_t_cap)
    lo_t = max(0.0005, 0.55 * expected_t_cap)
    hi_t = max(lo_t + 0.0005, expected_t_cap + search_margin_s)
    mask = (loaded.time_s >= lo_t) & (loaded.time_s <= hi_t)

    warnings: list[str] = []
    if agg.drift.warning:
        warnings.append(agg.drift.warning)

    if not np.any(mask) or len(agg.kept_indices) < min(det_cfg.min_valid_sweeps, len(segments)):
        raise ValueError("Cap capture failed alignment or expected far-end window fell out of bounds.")

    idx_in_win = np.flatnonzero(mask)
    best_idx = int(idx_in_win[np.argmax(env[idx_in_win])])
    t_cap_s = float(loaded.time_s[best_idx])
    cap_env_peak = float(env[best_idx])
    cap_signed_peak = float(h_cap_delta[best_idx])

    # Estimate robust noise outside cap window
    noise_mask = (loaded.time_s > 0.002) & (np.abs(loaded.time_s - t_cap_s) > 0.003)
    if np.any(noise_mask):
        nvals = h_cap_delta[noise_mask]
        noise_sig = max(
            1.4826 * float(np.median(np.abs(nvals - np.median(nvals)))),
            float(np.median(loaded.baseline_mad[noise_mask])),
            1e-6,
        )
    else:
        noise_sig = 1e-6

    cap_snr_sigma = cap_env_peak / noise_sig
    cap_valid = (
        cap_snr_sigma >= det_cfg.threshold_noise_sigma
        and agg.median_cancellation_db >= det_cfg.min_cancellation_db
    )
    if not cap_valid:
        warnings.append(
            f"Far-end cap response too weak or unstable (SNR={cap_snr_sigma:.1f} sigma, "
            f"cancel={agg.median_cancellation_db:.1f} dB); cap anchor NOT activated."
        )

    cap_id = f"cap_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    cap_dir = runs_dir / "calibrations" / loaded.calibration_id / "cap"
    cap_dir.mkdir(parents=True, exist_ok=True)
    cap_wav = cap_dir / f"{cap_id}.wav"
    cap_npz = cap_dir / f"{cap_id}.npz"
    save_wav(cap_wav, raw_audio, audio_cfg.sample_rate_hz)

    # Window empirical boundary-change template around t_cap_s
    tpl_mask = np.abs(loaded.time_s - t_cap_s) <= 0.004
    cap_template = h_cap_delta[tpl_mask].copy()
    np.savez_compressed(
        cap_npz,
        h_cap=agg.h_median,
        h_cap_delta=h_cap_delta,
        cap_delta_template=cap_template,
        time_s=loaded.time_s,
        t_cap_s=np.array([t_cap_s], dtype=np.float64),
    )

    cap_data = CapCalibrationData(
        cap_id=cap_id,
        parent_calibration_id=loaded.calibration_id,
        created_utc=datetime.now(timezone.utc).isoformat(),
        t_cap_s=t_cap_s,
        cap_peak_amplitude=cap_env_peak,
        cap_signed_peak=cap_signed_peak,
        cap_snr_sigma=float(cap_snr_sigma),
        cap_valid=cap_valid,
        cap_npz_relpath=str(cap_npz.relative_to(runs_dir)),
        cap_wav_relpath=str(cap_wav.relative_to(runs_dir)),
        warnings=warnings,
    )

    if cap_valid:
        loaded.cap = cap_data
        loaded.cap_delta_template = cap_template
        cal_dir = runs_dir / "calibrations" / loaded.calibration_id
        atomic_write_json(cal_dir / "metadata.json", loaded.to_manifest_dict())
        if activate:
            atomic_write_json(runs_dir / "active_calibration.json", loaded.to_manifest_dict())

    return loaded, cap_data


def load_calibration_arrays(session: CalibrationSession, runs_dir: Path) -> CalibrationSession:
    """Load immutable baseline arrays (and optional cap template) referenced by a manifest."""
    npz_path = runs_dir / session.open_npz_relpath
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing calibration data file: {npz_path}")
    with np.load(npz_path) as data:
        session.h_base = np.asarray(data["h_base"], dtype=np.float64)
        session.baseline_mad = np.asarray(data["baseline_mad"], dtype=np.float64)
        session.time_s = np.asarray(data["time_s"], dtype=np.float64)

    if session.cap is not None and session.cap.cap_valid:
        cap_npz = runs_dir / session.cap.cap_npz_relpath
        if cap_npz.is_file():
            with np.load(cap_npz) as cdata:
                session.cap_delta_template = np.asarray(cdata["cap_delta_template"], dtype=np.float64)
        else:
            session.cap.cap_valid = False
            session.warnings.append("Referenced cap calibration file missing; cap anchor disabled.")

    return session


def load_active_calibration(runs_dir: Path) -> CalibrationSession:
    """Load and structurally validate ``runs/active_calibration.json`` and its data files."""
    manifest_path = runs_dir / "active_calibration.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"No active calibration manifest found at {manifest_path}. Run 'probe.py calibrate' first."
        )
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Corrupted calibration manifest {manifest_path}: {exc}") from exc

    session = CalibrationSession.from_manifest_dict(raw)
    if not session.valid:
        raise ValueError(
            f"Active calibration {session.calibration_id} is marked invalid: {session.warnings}"
        )
    drift_path = runs_dir / Path(session.open_npz_relpath).parent / "empty-pipe-drift.json"
    try:
        drift = json.loads(drift_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        pass
    else:
        session.empty_pipe_drift_floor = float(drift["empty_pipe_drift_floor"])
    return load_calibration_arrays(session, runs_dir)


def validate_calibration_compatibility(
    session: CalibrationSession,
    audio_cfg: AudioDeviceConfig | None = None,
    geometry: PipeGeometry | None = None,
    excitation: ExcitationConfig | None = None,
    waveform_sha256: str | None = None,
    live_devices: list[AudioDeviceInfo] | None = None,
) -> tuple[bool, list[str]]:
    """Verify whether an active calibration remains compatible with current settings/hardware."""
    reasons: list[str] = []
    if not session.valid:
        reasons.append("Calibration session is marked invalid.")

    if session.mode == "live":
        try:
            created = datetime.fromisoformat(session.created_utc)
            if created.tzinfo is None:
                raise ValueError("Missing time zone")
            if datetime.now(timezone.utc) - created > timedelta(hours=24):
                reasons.append("Calibration is older than 24 hours. Re-check the empty pipe.")
        except ValueError:
            reasons.append("Calibration creation time is invalid. Re-check the empty pipe.")
        try:
            session.excitation.validate_for_geometry(geometry or session.geometry)
        except ValueError as error:
            reasons.append(str(error))

    if live_devices is not None and session.mode == "live":
        in_matches = [
            d
            for d in live_devices
            if d.name == session.audio.input_name and d.host_api_name == session.audio.host_api_name
        ]
        out_matches = [
            d
            for d in live_devices
            if d.name == session.audio.output_name and d.host_api_name == session.audio.host_api_name
        ]
        if not in_matches:
            reasons.append(
                f"Calibrated input device '{session.audio.input_name}' ({session.audio.host_api_name}) "
                "not currently present."
            )
        elif session.audio.input_id not in [d.device_id for d in in_matches]:
            reasons.append(
                f"Input device index changed for '{session.audio.input_name}' "
                f"(calibrated id={session.audio.input_id}, current={[d.device_id for d in in_matches]}); "
                "recalibrate or re-confirm device."
            )
        if not out_matches:
            reasons.append(
                f"Calibrated output device '{session.audio.output_name}' ({session.audio.host_api_name}) "
                "not currently present."
            )
        elif session.audio.output_id not in [d.device_id for d in out_matches]:
            reasons.append(
                f"Output device index changed for '{session.audio.output_name}' "
                f"(calibrated id={session.audio.output_id}, current={[d.device_id for d in out_matches]}); "
                "recalibrate or re-confirm device."
            )

    if audio_cfg is not None:
        if audio_cfg.input_name != session.audio.input_name or audio_cfg.output_name != session.audio.output_name:
            reasons.append("Audio input/output device changed since calibration.")
        if audio_cfg.sample_rate_hz != session.audio.sample_rate_hz:
            reasons.append(
                f"Sample rate changed ({audio_cfg.sample_rate_hz} Hz != calibrated {session.audio.sample_rate_hz} Hz)."
            )
        if (
            audio_cfg.input_channels != session.audio.input_channels
            or audio_cfg.selected_input_channel != session.audio.selected_input_channel
            or audio_cfg.output_channels != session.audio.output_channels
            or audio_cfg.selected_output_channel != session.audio.selected_output_channel
        ):
            reasons.append("Audio channel layout or selected channel changed since calibration.")
        if audio_cfg.audio_mode != session.audio.audio_mode:
            reasons.append(
                f"Audio mode changed ({audio_cfg.audio_mode} != calibrated {session.audio.audio_mode})."
            )

    if geometry is not None:
        if abs(geometry.length_cm - session.geometry.length_cm) > 1e-3:
            reasons.append("Pipe length changed since calibration.")
        if abs(geometry.inner_diameter_mm - session.geometry.inner_diameter_mm) > 1e-3:
            reasons.append("Pipe inner diameter changed since calibration.")
        if abs(geometry.standoff_cm - session.geometry.standoff_cm) > 1e-3:
            reasons.append("Standoff length changed since calibration.")
        if geometry.fixture_id != session.geometry.fixture_id:
            reasons.append("Fixture identifier changed since calibration.")
        if abs(geometry.temperature_c - session.geometry.temperature_c) >= 2.0:
            reasons.append("Pipe temperature changed by at least 2 °C. Re-check the empty pipe.")

    if excitation is not None:
        if excitation.method != session.excitation.method:
            reasons.append("Excitation method changed since calibration.")
        if excitation.sample_rate_hz != session.excitation.sample_rate_hz:
            reasons.append("Excitation sample rate changed since calibration.")
        if (
            abs(excitation.f_start_hz - session.excitation.f_start_hz) > 1e-3
            or abs(excitation.f_end_hz - session.excitation.f_end_hz) > 1e-3
            or abs(excitation.duration_s - session.excitation.duration_s) > 1e-6
        ):
            reasons.append("Excitation band or duration changed since calibration.")

    if waveform_sha256 is not None and waveform_sha256 != session.waveform_sha256:
        reasons.append("Reference excitation waveform SHA-256 mismatch.")

    if session.cap is not None and session.cap.parent_calibration_id != session.calibration_id:
        reasons.append("Attached cap calibration references a different open-pipe calibration ID.")

    return len(reasons) == 0, reasons


def recheck_empty_pipe(runs_dir: Path, reference_id: str) -> dict[str, Any]:
    """Measure fixture drift between the active calibration and an earlier empty capture."""
    if not re.fullmatch(r"cal_[0-9]{8}T[0-9]{6}Z_[0-9a-f]{8}", reference_id):
        raise ValueError("Enter the calibration ID from the first empty-pipe capture.")
    current = load_active_calibration(runs_dir)
    if current.calibration_id == reference_id:
        raise ValueError("Use two separate empty-pipe captures.")
    archive = runs_dir / "calibrations" / reference_id / "metadata.json"
    reference = CalibrationSession.from_manifest_dict(json.loads(archive.read_text(encoding="utf-8")))
    if current.mode != "live" or reference.mode != "live" or not reference.valid:
        raise ValueError("Both empty-pipe captures must be valid live calibrations.")
    ok, reasons = validate_calibration_compatibility(
        current, audio_cfg=reference.audio, geometry=reference.geometry,
        excitation=reference.excitation, waveform_sha256=reference.waveform_sha256,
    )
    if not ok:
        raise ValueError("The two empty-pipe calibrations are incompatible. " + "; ".join(reasons))

    load_calibration_arrays(reference, runs_dir)
    assert current.time_s is not None and current.h_base is not None
    assert reference.time_s is not None and reference.h_base is not None and reference.baseline_mad is not None
    time_s = current.time_s
    cfg = DetectionConfig.for_geometry(current.geometry, webaudio=current.audio.host_api_name == "WebAudio-Safari")
    rate = current.excitation.sample_rate_hz
    aligned = align_and_scale_sweep(
        ir=np.interp(time_s, reference.time_s, reference.h_base, left=0.0, right=0.0),
        time_s=time_s,
        ref_ir=current.h_base,
        direct_slice=compute_direct_window_slice(time_s, cfg.direct_window_pre_ms, cfg.direct_window_post_ms),
        max_shift_samples=round(cfg.max_alignment_shift_ms * rate / 1000.0),
        gain_bounds=cfg.gain_bounds,
        fs=rate,
    )
    if not aligned.valid or aligned.cancellation_db < cfg.min_cancellation_db:
        raise ValueError("The empty captures have poor direct-path agreement. Check coupling and recapture.")

    reference_on_current_grid, _ = resample_baseline_for_temperature(
        aligned.ir_scaled, np.interp(time_s, reference.time_s, reference.baseline_mad), time_s,
        reference.geometry.temperature_c, current.geometry.temperature_c,
    )
    residual_envelope = compute_envelope(current.h_base - reference_on_current_grid, cfg.use_hilbert_envelope)
    if not np.all(np.isfinite(residual_envelope)):
        raise ValueError("The calibration pair produced a non-finite empty-pipe difference.")

    c = current.geometry.sound_speed_m_s
    resolution_cm = 100.0 * c / (2.0 * current.excitation.effective_bandwidth_hz)
    cap_time = current.cap.t_cap_s if current.cap is not None and current.cap.cap_valid else None
    distance_cm = 100.0 * time_to_range_m(time_s, current.geometry, t_cap_s=cap_time)
    interior = (distance_cm >= max(cfg.near_end_exclusion_cm, 1.5 * resolution_cm)) & (
        distance_cm <= current.geometry.length_cm - max(cfg.far_end_margin_cm, 1.5 * resolution_cm)
    )
    if not np.any(interior):
        raise ValueError("The two calibrations have no resolvable internal range for drift measurement.")

    drift = {
        "calibration_id": current.calibration_id,
        "reference_calibration_id": reference_id,
        "empty_pipe_drift_floor": float(np.max(residual_envelope[interior])),
    }
    # Write beside the calibration data so a newer active calibration cannot be overwritten.
    drift_path = runs_dir / Path(current.open_npz_relpath).parent / "empty-pipe-drift.json"
    atomic_write_json(drift_path, drift)
    return drift


def resolve_live_devices_for_session(
    session: CalibrationSession, sd_module: Any = None
) -> tuple[bool, list[str]]:
    """Re-enumerate live PortAudio devices and verify calibration device consistency."""
    devices = list_audio_devices(sd_module=sd_module)
    return validate_calibration_compatibility(session, live_devices=devices)
