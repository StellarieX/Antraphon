"""Local scan persistence, replay metadata loading, and ZIP bundle export."""

from __future__ import annotations

import json
import uuid
import zipfile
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

    if ai_report is not None:
        atomic_write_json(scan_dir / "ai_report.json", ai_report)

    if plot_paths:
        manifest_plots = {k: str(v.name) for k, v in plot_paths.items() if v.is_file()}
        atomic_write_json(scan_dir / "plots_manifest.json", manifest_plots)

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
    det_cfg = det_cfg or DetectionConfig.for_geometry(session.geometry)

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

    result = analyze_scan(
        scan_id=f"replay_{raw_meta.get('scan_id', scan_dir.name)}",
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
    )
    return result, session, raw_audio


def export_scan_bundle_zip(scan_dir: Path, output_zip: Path | None = None) -> Path:
    """Package scan JSONs, PNG plots, raw WAVs, and metadata into a portable ZIP archive."""
    if not scan_dir.is_dir():
        raise FileNotFoundError(f"Scan directory does not exist: {scan_dir}")
    zip_path = output_zip or (scan_dir / f"{scan_dir.name}_bundle.zip")
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(scan_dir.rglob("*")):
            if file_path.is_file() and file_path.resolve() != zip_path.resolve():
                zf.write(file_path, arcname=file_path.relative_to(scan_dir))
    return zip_path
