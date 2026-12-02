"""Local scan persistence, replay metadata loading, and ZIP bundle export."""

from __future__ import annotations

import json
import re
import threading
import uuid
import zipfile
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from antraphon.audio import load_wav, save_wav
from antraphon.calibration import (
    CalibrationSession,
    atomic_write_json,
    load_calibration_arrays,
    validate_saved_cap_timing,
)
from antraphon.config import SCHEMA_VERSION, DetectionConfig, ExcitationConfig, InspectionPosition
from antraphon.detection import ScanAnalysisResult, ScanCapture, analyze_scan
from antraphon.diagnostics import generate_offline_fallback_report
from antraphon.dsp import process_sweep_segments
from antraphon.excitation import (
    build_playback_schedule,
    generate_excitation,
    segment_continuous_recording,
)
from antraphon.report import generate_inspection_report_html


def create_scan_id(mode: str = "live") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"scan_{mode}_{stamp}_{uuid.uuid4().hex[:6]}"


def save_scan_artifacts(
    runs_dir: Path,
    result: ScanAnalysisResult,
    session: CalibrationSession,
    raw_audio: np.ndarray,
    ai_report: dict[str, Any] | None = None,
    plot_paths: dict[str, Path] | None = None,
    update_latest: bool = True,
    baseline_temperature_c: float | None = None,
) -> Path:
    """Persist a completed scan with raw WAV, measurement packet, metadata, and optional report."""
    scan_dir = runs_dir / "scans" / result.scan_id
    scan_dir.mkdir(parents=True, exist_ok=True)

    raw_wav_path = scan_dir / "raw.wav"
    save_wav(raw_wav_path, raw_audio, session.audio.sample_rate_hz)

    capture = result.capture or ScanCapture(result.scan_id, result.mode, session.excitation)
    capture = replace(
        capture,
        baseline_temperature_c=(
            baseline_temperature_c if baseline_temperature_c is not None
            else capture.baseline_temperature_c if capture.baseline_temperature_c is not None
            else session.geometry.temperature_c
        ),
    )
    packet = replace(result, capture=capture).to_summary_dict(session.geometry, capture.excitation)
    atomic_write_json(scan_dir / "ai_packet.json", packet)

    # Save complete self-contained replay metadata (calibration snapshot + arrays reference)
    replay_meta = {
        "schema_version": SCHEMA_VERSION,
        "scan_id": result.scan_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "original_mode": capture.source_mode,
        "capture": {
            **capture.identity_dict(),
            "excitation": capture.excitation.to_dict(),
            "detection": capture.detection.to_dict() if capture.detection else None,
            "stream_flags": list(capture.stream_flags),
        },
        "baseline_temperature_c": capture.baseline_temperature_c,
        "calibration_manifest": session.to_manifest_dict(),
        "raw_wav": raw_wav_path.name,
        "summary": packet,
    }
    # Also copy baseline arrays snapshot inside scan_dir so replay never depends on active session
    if session.h_base is not None and session.baseline_mad is not None and session.time_s is not None:
        np.savez_compressed(
            scan_dir / "baseline_snapshot.npz",
            h_base=session.h_base,
            baseline_mad=session.baseline_mad,
            time_s=session.time_s,
        )

    # Save compact curves for instant interactive plotting & multi-scan comparisons
    if len(result.distance_cm) > 0 and len(result.h_delta_envelope) == len(result.distance_cm):
        np.savez_compressed(
            scan_dir / "curves.npz",
            distance_cm=result.distance_cm,
            h_base=result.h_base,
            h_scan=result.h_scan,
            h_delta=result.h_delta,
            h_delta_envelope=result.h_delta_envelope,
            detection_threshold=np.array([result.detection_threshold], dtype=np.float64),
            near_end_exclusion_cm=np.array([result.near_end_exclusion_cm], dtype=np.float64),
            far_end_start_cm=np.array([result.far_end_start_cm], dtype=np.float64),
            length_cm=np.array([session.geometry.length_cm], dtype=np.float64),
        )

    if ai_report is None:
        ai_report = generate_offline_fallback_report(packet).to_dict()
    atomic_write_json(scan_dir / "ai_report.json", ai_report)

    if plot_paths:
        manifest_plots = {k: str(v.name) for k, v in plot_paths.items() if v.is_file()}
        atomic_write_json(scan_dir / "plots_manifest.json", manifest_plots)

    # Always write a self-contained printable Field Inspection Report HTML
    audio_label = f"{session.audio.input_name} -> {session.audio.output_name} ({session.audio.sample_rate_hz} Hz)"
    generate_inspection_report_html(
        packet=packet,
        diagnostics=ai_report,
        plot_paths=plot_paths,
        out_path=scan_dir / "inspection_report.html",
        calibration_id=session.calibration_id,
        audio_summary=audio_label,
    )
    atomic_write_json(scan_dir / "scan_metadata.json", replay_meta)

    if update_latest:
        atomic_write_json(
            runs_dir / "latest_scan.json",
            {
                "scan_id": result.scan_id,
                "mode": result.mode,
                "created_utc": replay_meta["created_utc"],
                "scan_dir": str(scan_dir.relative_to(runs_dir)),
            },
        )

    return scan_dir


def load_scan_curves(scan_dir: Path) -> dict[str, Any] | None:
    """Load saved differential reflectogram curves for interactive rendering and comparisons."""
    curves_path = scan_dir / "curves.npz"
    if not curves_path.is_file():
        return None
    with np.load(curves_path) as data:
        return {
            "distance_cm": np.asarray(data["distance_cm"], dtype=np.float64),
            "h_base": np.asarray(data["h_base"], dtype=np.float64),
            "h_scan": np.asarray(data["h_scan"], dtype=np.float64),
            "h_delta": np.asarray(data["h_delta"], dtype=np.float64),
            "h_delta_envelope": np.asarray(data["h_delta_envelope"], dtype=np.float64),
            "detection_threshold": float(data["detection_threshold"][0]),
            "near_end_exclusion_cm": float(data["near_end_exclusion_cm"][0]),
            "far_end_start_cm": float(data["far_end_start_cm"][0]) if "far_end_start_cm" in data else None,
            "length_cm": float(data["length_cm"][0]),
        }


_VERIFICATION_LOG_LOCK = threading.Lock()


def _read_verification_log_safe(log_path: Path, backup_on_corrupt: bool = False) -> list[dict[str, Any]]:
    if not log_path.is_file():
        return []
    try:
        raw = json.loads(log_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("trials", []), list):
            raise ValueError("Invalid verification_log.json schema.")
        return list(raw.get("trials", []))
    except Exception:
        if backup_on_corrupt and log_path.is_file():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            backup = log_path.with_name(f"verification_log.corrupt.{stamp}.json")
            try:
                log_path.replace(backup)
            except OSError:
                pass
        return []


def load_verification_log(runs_dir: Path) -> list[dict[str, Any]]:
    """Load persisted blind-verification trial entries."""
    with _VERIFICATION_LOG_LOCK:
        return _read_verification_log_safe(runs_dir / "verification_log.json", backup_on_corrupt=False)


def append_verification_trial(
    runs_dir: Path,
    scan_id: str,
    dsp_status: str,
    predicted_cm: float | None,
    actual_cm: float | None,
    occlusion_severity: str | None = None,
    note: str = "",
    capture: ScanCapture | None = None,
) -> dict[str, Any]:
    """Record ruler ground truth, replacing previous entries for the same physical capture."""
    if capture is not None and capture.source_mode != "live":
        raise ValueError("Field verification requires a physical capture.")
    with _VERIFICATION_LOG_LOCK:
        log_path = runs_dir / "verification_log.json"
        trials = _read_verification_log_safe(log_path, backup_on_corrupt=True)
        error_cm = (
            round(abs(predicted_cm - actual_cm), 2)
            if (predicted_cm is not None and actual_cm is not None)
            else None
        )
        entry = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "scan_id": scan_id,
            "dsp_status": dsp_status,
            "predicted_cm": round(predicted_cm, 2) if predicted_cm is not None else None,
            "actual_cm": round(actual_cm, 2) if actual_cm is not None else None,
            "abs_error_cm": error_cm,
            "occlusion_severity": occlusion_severity or "",
            "note": note.strip(),
        }
        if capture is not None:
            entry.update(capture.identity_dict())
            trials = [trial for trial in trials if trial.get("capture_id") != capture.capture_id]
        trials.append(entry)
        atomic_write_json(log_path, {"trials": trials})
        return entry


def load_scan_capture(metadata: dict[str, Any], session: CalibrationSession, fallback_id: str) -> ScanCapture:
    """Restore capture metadata, including archives written before capture metadata existed."""
    capture = metadata.get("capture") or {}
    original_id = str(metadata.get("scan_id", fallback_id))
    original_id = re.sub(r"^(?:replay_)+", "", original_id) or fallback_id
    original_mode = metadata.get("original_mode")
    if original_mode not in ("live", "synthetic"):
        original_mode = session.mode
    excitation = session.excitation
    if capture.get("excitation"):
        excitation = ExcitationConfig.from_dict(capture["excitation"])
    elif session.audio.host_api_name == "WebAudio-Safari":
        total = metadata.get("summary", {}).get("quality_metrics", {}).get("total_sweeps")
        if isinstance(total, int) and 1 <= total <= 9:
            excitation = replace(excitation, repetitions=total)
    detection = capture.get("detection")
    baseline_temperature = metadata.get("baseline_temperature_c")
    return ScanCapture(
        capture_id=str(capture.get("capture_id") or original_id),
        source_mode=str(capture.get("source_mode") or original_mode),
        excitation=excitation,
        baseline_temperature_c=float(baseline_temperature) if baseline_temperature is not None else None,
        detection=DetectionConfig(**detection) if detection is not None else None,
        stream_flags=tuple(capture.get("stream_flags", ())),
        inspection=InspectionPosition.parse(capture.get("inspection_id") or "", capture.get("pipe_end") or ""),
    )


def replay_saved_scan(
    wav_or_scan_path: Path,
    runs_dir: Path,
    det_cfg: DetectionConfig | None = None,
) -> tuple[ScanAnalysisResult, CalibrationSession, np.ndarray]:
    """Replay a recorded WAV strictly using its own saved metadata (never active live calibration)."""
    target = Path(wav_or_scan_path)
    scan_dir = target.parent if target.is_file() else target
    meta_path = scan_dir / "scan_metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Replay requires saved scan metadata at {meta_path}. "
            "ANTRAPHON refuses to silently apply the current live calibration to an arbitrary WAV."
        )

    raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    session = CalibrationSession.from_manifest_dict(raw_meta["calibration_manifest"])
    capture = load_scan_capture(raw_meta, session, scan_dir.name)
    validate_saved_cap_timing(session, capture.baseline_temperature_c)
    det_cfg = det_cfg or capture.detection or DetectionConfig.for_geometry(
        session.geometry,
        webaudio=(session.audio.host_api_name == "WebAudio-Safari"),
    )

    # Prefer self-contained baseline snapshot; fall back to referenced immutable calibration file
    snap_path = scan_dir / "baseline_snapshot.npz"
    if snap_path.is_file():
        with np.load(snap_path) as data:
            session.h_base = np.asarray(data["h_base"], dtype=np.float64)
            session.baseline_mad = np.asarray(data["baseline_mad"], dtype=np.float64)
            session.time_s = np.asarray(data["time_s"], dtype=np.float64)
    else:
        load_calibration_arrays(session, runs_dir)

    wav_path = target if target.is_file() else (scan_dir / raw_meta.get("raw_wav", "raw.wav"))
    if not wav_path.is_file():
        raise FileNotFoundError(f"Missing recorded WAV for replay: {wav_path}")

    raw_audio, wav_fs = load_wav(wav_path)
    if wav_fs != session.audio.sample_rate_hz:
        raise ValueError(
            f"Replay WAV sample rate ({wav_fs} Hz) does not match saved metadata "
            f"({session.audio.sample_rate_hz} Hz)."
        )

    selected_channel = session.audio.selected_input_channel
    channel_count = raw_audio.shape[1] if raw_audio.ndim == 2 else 1
    if not 0 <= selected_channel < channel_count:
        raise ValueError(f"Replay WAV is missing its calibrated input channel ({selected_channel}).")
    mono = raw_audio[:, selected_channel] if raw_audio.ndim == 2 else raw_audio

    sweep = generate_excitation(capture.excitation)
    schedule = build_playback_schedule(
        sweep,
        repetitions=capture.excitation.repetitions,
        output_channels=session.audio.output_channels,
        selected_output_channel=session.audio.selected_output_channel,
    )
    segments = segment_continuous_recording(mono, schedule)
    clip_flags = [
        bool(np.mean(np.abs(seg.samples) >= det_cfg.clip_threshold) > det_cfg.max_clipping_fraction)
        for seg in segments
    ]
    assert session.h_base is not None and session.baseline_mad is not None
    scan_agg, _ = process_sweep_segments(
        segments=segments,
        sweep=sweep,
        det_cfg=det_cfg,
        ref_ir=session.h_base,
        window_post_s=session.window_post_s,
        window_pre_s=session.window_pre_s,
        clip_flags=clip_flags,
    )

    peak_abs = float(np.max(np.abs(mono))) if len(mono) else 0.0
    rms = float(np.sqrt(np.mean(mono**2))) if len(mono) else 0.0
    clip_frac = float(np.mean(np.abs(mono) >= det_cfg.clip_threshold)) if len(mono) else 0.0
    is_silent = peak_abs < 1e-4 or rms < 1e-5

    result = analyze_scan(
        scan_id=f"replay_{capture.capture_id}",
        mode="replay",
        scan_agg=scan_agg,
        h_base=session.h_base,
        baseline_mad=session.baseline_mad,
        geometry=session.geometry,
        excitation=capture.excitation,
        det_cfg=det_cfg,
        calibration_valid=session.valid,
        t_cap_s=session.cap.t_cap_s if (session.cap and session.cap.cap_valid) else None,
        cap_reference_valid=bool(session.cap and session.cap.cap_valid),
        cap_peak_amplitude=(
            session.cap.cap_peak_amplitude if (session.cap and session.cap.cap_valid) else None
        ),
        raw_clipping_fraction=clip_frac,
        raw_is_silent=is_silent,
        extra_warnings=[f"Replayed from recorded WAV ({wav_path.name}) using its own saved metadata."],
        stream_flags=list(capture.stream_flags),
        baseline_temperature_c=capture.baseline_temperature_c,
    )
    if capture.source_mode == "synthetic":
        result.warnings.insert(0, "SYNTHETIC SOURCE: replayed simulated audio.")
    result.capture = replace(capture, detection=det_cfg)
    return result, session, raw_audio


FRONTIER_AI_PROMPT = """You are a senior Acoustic Non-Destructive Testing (NDT) & Signal Processing specialist analyzing an exported ANTRAPHON pipe-reflectometry inspection bundle (ZIP).

Inspect ALL files inside the ZIP together:
- ai_packet.json & scan_metadata.json (authoritative DSP metrics, quality gates, geometry, calibration)
- diagnostic_sheet.png & pipe_schematic.png (signed reflectogram, differential envelope vs threshold, distance-frequency STFT)

Strict Physics & Honesty Rules:
1. Treat `dsp_status`, `estimated_location_cm`, `repeatability_spread_cm`, `occlusion_severity`, and `far_end_shadowing_ratio` in `ai_packet.json` as authoritative. Report a location only when `anomaly_detected` includes a DSP estimate. Explain `anomaly_suspected` as a boundary advisory requiring verification.
2. Never claim a confirmed leak, crack, corrosion, or material type unless listed in `validated_fault_classes`.
3. Account for the near-end dead zone (`near_end_exclusion_cm`), far-end open-pipe reflection, possible reverberation multiples (`possible_reverberation_multiple`), and STFT spatial footprint (`~11.5 cm`, magnitude only).
4. Do not invent confidence percentages or exact blockage dimensions beyond the measured data.

Provide a concise, high-signal report with:
1. Executive Verdict (`dsp_status`, location and sweep spread if detected, occlusion indicator, sweeps accepted)
2. Plot & Metric Cross-Check (Signed Reflectogram, Differential Envelope vs Threshold, STFT passband)
3. Signal Quality & Confounders (direct cancellation dB, SNR, gain alpha/drift, dead zone, cap anchor status)
4. Ranked Physical Hypotheses (clearly labeled as unconfirmed hypotheses)
5. Practical Next Verification Step
"""


def export_scan_bundle_zip(scan_dir: Path, output_zip: Path | None = None) -> Path:
    """Package scan JSONs, PNG plots, raw WAVs, metadata, and Frontier AI prompt into a ZIP."""
    if not scan_dir.is_dir():
        raise FileNotFoundError(f"Scan directory does not exist: {scan_dir}")
    prompt_path = scan_dir / "FRONTIER_AI_PROMPT.txt"
    prompt_path.write_text(FRONTIER_AI_PROMPT, encoding="utf-8", newline="\n")
    zip_path = output_zip or (scan_dir / f"{scan_dir.name}_bundle.zip")
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(scan_dir.rglob("*")):
            if file_path.is_file() and file_path.resolve() != zip_path.resolve():
                zf.write(file_path, arcname=file_path.relative_to(scan_dir))
    return zip_path
