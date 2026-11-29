"""Local scan persistence, replay metadata loading, and ZIP bundle export."""

from __future__ import annotations

import json
import math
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
from antraphon.calibration import CalibrationSession, atomic_write_json, load_calibration_arrays
from antraphon.config import SCHEMA_VERSION, DetectionConfig
from antraphon.detection import ScanAnalysisResult, analyze_scan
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
) -> Path:
    """Persist a completed scan with raw WAV, measurement packet, metadata, and optional report."""
    scan_dir = runs_dir / "scans" / result.scan_id
    scan_dir.mkdir(parents=True, exist_ok=True)

    raw_wav_path = scan_dir / "raw.wav"
    save_wav(raw_wav_path, raw_audio, session.audio.sample_rate_hz)

    packet = result.to_summary_dict(session.geometry, session.excitation)
    atomic_write_json(scan_dir / "ai_packet.json", packet)

    # Save complete self-contained replay metadata (calibration snapshot + arrays reference)
    replay_meta = {
        "schema_version": SCHEMA_VERSION,
        "scan_id": result.scan_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "original_mode": result.mode,
        "calibration_manifest": session.to_manifest_dict(),
        "raw_wav": raw_wav_path.name,
        "summary": packet,
    }
    atomic_write_json(scan_dir / "scan_metadata.json", replay_meta)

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

    if ai_report is not None:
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
    try:
        contents = log_path.read_bytes()
    except FileNotFoundError:
        return []
    try:
        raw = json.loads(contents)
    except ValueError:
        raw = None
    trials = raw.get("trials") if isinstance(raw, dict) else None
    if isinstance(trials, list) and all(isinstance(trial, dict) for trial in trials):
        return trials
    if backup_on_corrupt:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup = log_path.with_name(f"verification_log.corrupt.{stamp}.{uuid.uuid4().hex}.json")
        with backup.open("xb") as backup_file:
            backup_file.write(contents)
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
    *,
    mode: str | None = None,
    experiment_session: str | None = None,
    calibration_id: str | None = None,
    fixture_remounted: bool = False,
) -> dict[str, Any]:
    """Append a blind verification trial with computed absolute error."""
    if mode is not None and mode != "live":
        raise ValueError("Physical verification requires an original live scan.")
    if mode == "live" and (not experiment_session or not experiment_session.strip()):
        raise ValueError("Enter an experiment session name before recording a trial.")
    if any(value is not None and (not math.isfinite(value) or value < 0) for value in (predicted_cm, actual_cm)):
        raise ValueError("Verification distances must be finite and non-negative.")
    error_cm = (
        round(abs(predicted_cm - actual_cm), 2)
        if dsp_status == "anomaly_detected" and predicted_cm is not None and actual_cm is not None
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
        "mode": mode,
        "experiment_session": experiment_session.strip() if experiment_session else None,
        "calibration_id": calibration_id,
        "fixture_remounted": fixture_remounted,
    }
    with _VERIFICATION_LOG_LOCK:
        log_path = runs_dir / "verification_log.json"
        trials = _read_verification_log_safe(log_path, backup_on_corrupt=True)
        if any(trial.get("scan_id") == scan_id for trial in trials):
            raise ValueError("This scan already has a verification entry.")
        trials.append(entry)
        atomic_write_json(log_path, {"trials": trials})
    return entry


def summarize_verification_trials(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Count each known live trial once and keep ambiguous outcomes visible."""
    live = {trial["scan_id"]: trial for trial in trials if trial.get("mode") == "live" and trial.get("scan_id")}
    empty = [trial for trial in live.values() if trial.get("actual_cm") is None]
    blocked = [trial for trial in live.values() if trial.get("actual_cm") is not None]
    errors = [
        abs(trial["predicted_cm"] - trial["actual_cm"])
        for trial in blocked
        if trial.get("dsp_status") == "anomaly_detected" and trial.get("predicted_cm") is not None
    ]
    return {
        "live_trials": len(live),
        "sessions": len({trial["experiment_session"] for trial in live.values() if trial.get("experiment_session")}),
        "empty_trials": len(empty),
        "blocked_trials": len(blocked),
        "false_positives": sum(trial.get("dsp_status") == "anomaly_detected" for trial in empty),
        "missed_blockages": sum(trial.get("dsp_status") == "no_detectable_anomaly" for trial in blocked),
        "inconclusive": sum(trial.get("dsp_status") == "inconclusive" for trial in live.values()),
        "suspected": sum(trial.get("dsp_status") == "anomaly_suspected" for trial in live.values()),
        "localized_trials": len(errors),
        "mean_absolute_error_cm": float(np.mean(errors)) if errors else None,
        "max_absolute_error_cm": float(np.max(errors)) if errors else None,
    }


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
    temperatures = raw_meta.get("summary", {}).get("quality_metrics", {})
    baseline_temperature_c = temperatures.get("baseline_temperature_c")
    if "baseline_temperature_c" not in temperatures and temperatures.get("scan_temperature_c") is not None:
        # The fork's older metadata stored the reference geometry and a separate scan temperature.
        baseline_temperature_c = session.geometry.temperature_c
        session.geometry = replace(
            session.geometry, temperature_c=temperatures["scan_temperature_c"], temperature_assumed=False
        )
    det_cfg = det_cfg or DetectionConfig.for_geometry(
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

    if raw_audio.ndim == 2:
        sel = min(max(0, session.audio.selected_input_channel), raw_audio.shape[1] - 1)
        mono = raw_audio[:, sel]
    else:
        mono = raw_audio

    sweep = generate_excitation(session.excitation)
    schedule = build_playback_schedule(
        sweep,
        repetitions=session.excitation.repetitions,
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

    orig_scan_id = str(raw_meta.get("scan_id", scan_dir.name))
    base_scan_id = re.sub(r"^(?:replay_)+", "", orig_scan_id) or scan_dir.name
    result = analyze_scan(
        scan_id=f"replay_{base_scan_id}",
        mode="replay",
        scan_agg=scan_agg,
        h_base=session.h_base,
        baseline_mad=session.baseline_mad,
        geometry=session.geometry,
        excitation=session.excitation,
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
        baseline_temperature_c=baseline_temperature_c,
    )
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
1. Executive Verdict (`dsp_status`, location if detected, within-capture sweep range, occlusion indicator, sweeps accepted)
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
