"""ANTRAPHON CLI probe for hardware validation, calibration, live scanning, replay, and synthetic tests."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from antraphon.audio import (
    list_audio_devices,
    negotiate_audio_config,
    play_and_record,
    recommend_default_devices,
    run_two_level_selftest,
    save_wav,
    select_stable_input_channel,
)
from antraphon.calibration import (
    attach_cap_calibration,
    build_open_calibration,
    compute_window_post_s,
    load_active_calibration,
    resolve_live_devices_for_session,
    validate_calibration_compatibility,
)
from antraphon.config import DetectionConfig, ExcitationConfig, PipeGeometry
from antraphon.detection import analyze_scan
from antraphon.diagnostics import build_ai_measurement_packet, run_multimodal_diagnostics
from antraphon.dsp import process_sweep_segments
from antraphon.excitation import (
    band_advisory,
    build_playback_schedule,
    generate_excitation,
    segment_continuous_recording,
)
from antraphon.installed import screen_straight_pipe
from antraphon.plots import generate_all_scan_plots
from antraphon.simulation import (
    make_synthetic_audio_config,
    synthesize_open_cap_scan_suite,
)
from antraphon.storage import (
    create_scan_id,
    export_scan_bundle_zip,
    replay_saved_scan,
    save_scan_artifacts,
)

DEFAULT_RUNS_DIR = Path(__file__).resolve().parent / "runs"


def cmd_devices(args: argparse.Namespace) -> int:
    devices = list_audio_devices()
    rec_in, rec_out = recommend_default_devices(devices)
    if args.json:
        print(
            json.dumps(
                {
                    "devices": [d.to_dict() for d in devices],
                    "recommended_input_id": rec_in.device_id if rec_in else None,
                    "recommended_output_id": rec_out.device_id if rec_out else None,
                },
                indent=2,
            )
        )
        return 0

    print("ANTRAPHON Audio Devices (prefer matching WASAPI non-Bluetooth devices on Windows):")
    print(f"{'ID':>3}  {'In':>2} {'Out':>3}  {'Rate':>7}  {'Host API':<20}  {'Flags':<12}  Name")
    print("-" * 88)
    for d in devices:
        flags: list[str] = []
        if d.is_wasapi:
            flags.append("WASAPI")
        if d.is_bluetooth_likely:
            flags.append("BT-AVOID")
        flag_str = ",".join(flags) if flags else "-"
        print(
            f"{d.device_id:>3}  {d.max_input_channels:>2} {d.max_output_channels:>3}  "
            f"{d.default_samplerate:>7.0f}  {d.host_api_name:<20.20}  {flag_str:<12}  {d.name}"
        )
    if rec_in and rec_out:
        print(
            f"\nRecommended pair: --input-id {rec_in.device_id} ({rec_in.name}) "
            f"--output-id {rec_out.device_id} ({rec_out.name})"
        )
    else:
        print("\nWARNING: No full-duplex input/output pair found. Check microphone permissions.")
    return 0


def cmd_selftest(args: argparse.Namespace) -> int:
    audio_cfg, warnings = negotiate_audio_config(
        input_id=args.input_id,
        output_id=args.output_id,
        prefer_exclusive=args.exclusive,
    )
    exc = ExcitationConfig(
        method="ess",
        sample_rate_hz=audio_cfg.sample_rate_hz,
        f_start_hz=args.f_start,
        f_end_hz=args.f_end,
        duration_s=args.duration,
        repetitions=1,
    )
    report = run_two_level_selftest(
        audio_cfg=audio_cfg,
        base_excitation=exc,
        low_dbfs=args.low_dbfs,
        high_dbfs=args.high_dbfs,
    )
    payload = {"audio_config": audio_cfg.to_dict(), "negotiation_warnings": warnings, "selftest": report.to_dict()}
    print(json.dumps(payload, indent=2))
    return 0 if report.passed else 2


def cmd_record(args: argparse.Namespace) -> int:
    audio_cfg, warnings = negotiate_audio_config(
        input_id=args.input_id,
        output_id=args.output_id,
        prefer_exclusive=args.exclusive,
    )
    exc = ExcitationConfig(
        method=args.method,
        sample_rate_hz=audio_cfg.sample_rate_hz,
        f_start_hz=args.f_start,
        f_end_hz=args.f_end,
        duration_s=args.duration,
        repetitions=args.repetitions,
        amplitude_dbfs=args.amplitude_dbfs,
    )
    exc.validate()
    sweep = generate_excitation(exc)
    schedule = build_playback_schedule(
        sweep,
        repetitions=exc.repetitions,
        output_channels=audio_cfg.output_channels,
        selected_output_channel=audio_cfg.selected_output_channel,
    )
    capture = play_and_record(schedule.playback_2d, audio_cfg)
    out_wav = save_wav(Path(args.output), capture.raw_audio, audio_cfg.sample_rate_hz)
    print(
        json.dumps(
            {
                "output_wav": str(out_wav),
                "sample_rate_hz": capture.sample_rate_hz,
                "channels": int(capture.raw_audio.shape[1]),
                "peak_abs": round(capture.peak_abs, 5),
                "rms": round(capture.rms, 5),
                "is_clipped": capture.is_clipped,
                "is_silent": capture.is_silent,
                "status_flags": capture.status_flags,
                "warnings": warnings,
            },
            indent=2,
        )
    )
    return 0 if (not capture.is_silent and not capture.is_clipped) else 2


def cmd_calibrate(args: argparse.Namespace) -> int:
    runs_dir = Path(args.runs_dir)
    geometry = PipeGeometry(
        length_cm=args.length_cm,
        inner_diameter_mm=args.diameter_mm,
        standoff_cm=args.standoff_cm,
        temperature_c=args.temp_c if args.temp_c is not None else 20.0,
        temperature_assumed=(args.temp_c is None),
        fixture_id=args.fixture_id,
    )
    geometry.validate()
    audio_cfg, neg_warnings = negotiate_audio_config(
        input_id=args.input_id,
        output_id=args.output_id,
        prefer_exclusive=args.exclusive,
        selected_output_channel=args.output_channel,
    )
    exc = replace(
        ExcitationConfig.for_geometry(
            geometry=geometry,
            method=args.method,
            sample_rate_hz=audio_cfg.sample_rate_hz,
            f_start_hz=args.f_start,
            f_end_hz=args.f_end,
            repetitions=args.repetitions,
            amplitude_dbfs=args.amplitude_dbfs,
        ),
        duration_s=args.duration,
    )
    exc.validate_for_geometry(geometry)
    advisories = band_advisory(exc, geometry)
    sweep = generate_excitation(exc)
    schedule = build_playback_schedule(
        sweep,
        repetitions=exc.repetitions,
        output_channels=audio_cfg.output_channels,
        selected_output_channel=audio_cfg.selected_output_channel,
    )
    capture = play_and_record(schedule.playback_2d, audio_cfg)

    # Select one stable channel during calibration if mic array captured multiple channels
    if capture.raw_audio.shape[1] > 1:
        best_ch = select_stable_input_channel(capture.raw_audio)
        audio_cfg.selected_input_channel = best_ch
        selected_mono = capture.raw_audio[:, best_ch].astype(np.float64)
    else:
        selected_mono = capture.selected_mono

    session, _ = build_open_calibration(
        raw_audio=capture.raw_audio,
        selected_mono=selected_mono,
        schedule=schedule,
        sweep=sweep,
        audio_cfg=audio_cfg,
        geometry=geometry,
        det_cfg=DetectionConfig.for_geometry(geometry),
        runs_dir=runs_dir,
        mode="live",
        clip_fraction=capture.clipping_fraction,
        is_silent=capture.is_silent,
        stream_flags=capture.status_flags,
        activate=True,
    )
    session.warnings.extend(neg_warnings + advisories)
    print(json.dumps(session.to_manifest_dict(), indent=2))
    return 0 if session.valid else 2


def cmd_calibrate_cap(args: argparse.Namespace) -> int:
    runs_dir = Path(args.runs_dir)
    session = load_active_calibration(runs_dir)
    ok, reasons = resolve_live_devices_for_session(session)
    if not ok:
        print(json.dumps({"error": "Active calibration incompatible with current devices", "reasons": reasons}, indent=2))
        return 2

    sweep = generate_excitation(session.excitation)
    schedule = build_playback_schedule(
        sweep,
        repetitions=session.excitation.repetitions,
        output_channels=session.audio.output_channels,
        selected_output_channel=session.audio.selected_output_channel,
    )
    capture = play_and_record(schedule.playback_2d, session.audio)
    _, cap_data = attach_cap_calibration(
        open_session=session,
        raw_audio=capture.raw_audio,
        selected_mono=capture.selected_mono,
        schedule=schedule,
        sweep=sweep,
        audio_cfg=session.audio,
        det_cfg=DetectionConfig.for_geometry(session.geometry),
        runs_dir=runs_dir,
        activate=True,
    )
    print(json.dumps(cap_data.to_dict(), indent=2))
    return 0 if cap_data.cap_valid else 2


def cmd_scan_straight(args: argparse.Namespace) -> int:
    geometry = PipeGeometry(
        length_cm=args.length_cm, inner_diameter_mm=args.diameter_mm,
        standoff_cm=args.standoff_cm, temperature_c=args.temp_c, temperature_assumed=False,
    )
    geometry.validate()
    audio, _ = negotiate_audio_config(input_id=args.input_id, output_id=args.output_id)
    excitation = ExcitationConfig.for_geometry(geometry, sample_rate_hz=audio.sample_rate_hz)
    excitation.validate_for_geometry(geometry)
    detection = DetectionConfig.for_geometry(geometry)
    sweep = generate_excitation(excitation)
    schedule = build_playback_schedule(
        sweep, output_channels=audio.output_channels, selected_output_channel=audio.selected_output_channel,
        expected_max_echo_s=2.0 * (geometry.length_m + geometry.standoff_m) / geometry.sound_speed_m_s,
    )
    captured = play_and_record(schedule.playback_2d, audio)
    response, _ = process_sweep_segments(
        segment_continuous_recording(captured.selected_mono, schedule), sweep, detection,
        window_post_s=compute_window_post_s(geometry),
    )
    result = screen_straight_pipe(
        response, geometry, excitation, detection, capture_clipped=captured.is_clipped,
        capture_silent=captured.is_silent, stream_flags=captured.status_flags,
    )
    print(json.dumps(result, indent=2))
    return 2 if result["status"] == "inconclusive" else 0


def cmd_scan(args: argparse.Namespace) -> int:
    runs_dir = Path(args.runs_dir)
    session = load_active_calibration(runs_dir)
    ok, reasons = resolve_live_devices_for_session(session)
    current_geometry = session.geometry
    if ok and getattr(args, "temp_c", None) is not None:
        current_geometry = replace(session.geometry, temperature_c=args.temp_c, temperature_assumed=False)
        ok, reasons = validate_calibration_compatibility(session, geometry=current_geometry)
    if not ok:
        print(
            json.dumps(
                {
                    "dsp_status": "inconclusive",
                    "error": "Active calibration is incompatible. Recalibrate the empty pipe.",
                    "reasons": reasons,
                },
                indent=2,
            )
        )
        return 2

    det_cfg = DetectionConfig.for_geometry(session.geometry)
    sweep = generate_excitation(session.excitation)
    schedule = build_playback_schedule(
        sweep,
        repetitions=session.excitation.repetitions,
        output_channels=session.audio.output_channels,
        selected_output_channel=session.audio.selected_output_channel,
    )
    capture = play_and_record(schedule.playback_2d, session.audio)
    segments = segment_continuous_recording(capture.selected_mono, schedule)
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
    scan_id = create_scan_id("live")
    result = analyze_scan(
        scan_id=scan_id,
        mode="live",
        scan_agg=scan_agg,
        h_base=session.h_base,
        baseline_mad=session.baseline_mad,
        geometry=current_geometry,
        excitation=session.excitation,
        det_cfg=det_cfg,
        calibration_valid=session.valid,
        t_cap_s=session.cap.t_cap_s if (session.cap and session.cap.cap_valid) else None,
        cap_reference_valid=bool(session.cap and session.cap.cap_valid),
        cap_peak_amplitude=(
            session.cap.cap_peak_amplitude if (session.cap and session.cap.cap_valid) else None
        ),
        raw_clipping_fraction=capture.clipping_fraction,
        raw_is_silent=capture.is_silent,
        stream_flags=capture.status_flags,
        baseline_temperature_c=session.geometry.temperature_c,
    )
    scan_dir = runs_dir / "scans" / scan_id
    plots = generate_all_scan_plots(result, current_geometry, session.excitation, scan_dir)
    packet = build_ai_measurement_packet(result, current_geometry, session.excitation)
    report = run_multimodal_diagnostics(
        packet=packet,
        image_paths=[plots["diagnostic_sheet"]],
        opt_in_external_upload=args.enable_ai,
    )
    scan_session = replace(session, geometry=current_geometry)
    save_scan_artifacts(runs_dir, result, scan_session, capture.raw_audio, report.to_dict(), plots)
    if args.export_zip:
        export_scan_bundle_zip(scan_dir)

    print(json.dumps({"scan_dir": str(scan_dir), "measurement": packet, "diagnostics": report.to_dict()}, indent=2))
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    runs_dir = Path(args.runs_dir)
    result, session, raw_audio = replay_saved_scan(Path(args.wav), runs_dir=runs_dir)
    out_dir = runs_dir / "scans" / result.scan_id
    plots = generate_all_scan_plots(result, session.geometry, session.excitation, out_dir)
    packet = build_ai_measurement_packet(result, session.geometry, session.excitation)
    report = run_multimodal_diagnostics(
        packet=packet,
        image_paths=[plots["diagnostic_sheet"]],
        opt_in_external_upload=args.enable_ai,
    )
    save_scan_artifacts(runs_dir, result, session, raw_audio, report.to_dict(), plots, update_latest=False)
    print(json.dumps({"scan_dir": str(out_dir), "measurement": packet, "diagnostics": report.to_dict()}, indent=2))
    return 0


def cmd_synthetic_demo(args: argparse.Namespace) -> int:
    """Run an end-to-end clearly labeled SYNTHETIC pipeline demonstration."""
    runs_dir = Path(args.runs_dir)
    geometry = PipeGeometry(
        length_cm=args.length_cm,
        inner_diameter_mm=args.diameter_mm,
        standoff_cm=args.standoff_cm,
        temperature_c=20.0,
        temperature_assumed=True,
        fixture_id="synthetic-fixture",
    )
    exc = ExcitationConfig.for_geometry(
        geometry=geometry,
        method="ess",
        sample_rate_hz=48000,
        f_start_hz=1000.0,
        f_end_hz=6000.0,
        repetitions=5,
    )
    exc.validate_for_geometry(geometry)
    det_cfg = DetectionConfig.for_geometry(geometry)
    audio_cfg = make_synthetic_audio_config(exc.sample_rate_hz)

    sweep, schedule, y_open, y_cap, y_scan = synthesize_open_cap_scan_suite(
        geometry=geometry,
        excitation=exc,
        obstruction_cm=args.obstruction_cm,
        include_reverberations=args.reverberations,
        seed=args.seed,
    )
    session, _ = build_open_calibration(
        raw_audio=y_open[:, None].astype(np.float32),
        selected_mono=y_open,
        schedule=schedule,
        sweep=sweep,
        audio_cfg=audio_cfg,
        geometry=geometry,
        det_cfg=det_cfg,
        runs_dir=runs_dir,
        mode="synthetic",
        activate=False,  # Never overwrite live active_calibration.json with synthetic mode!
    )
    session, _ = attach_cap_calibration(
        open_session=session,
        raw_audio=y_cap[:, None].astype(np.float32),
        selected_mono=y_cap,
        schedule=schedule,
        sweep=sweep,
        audio_cfg=audio_cfg,
        det_cfg=det_cfg,
        runs_dir=runs_dir,
        activate=False,
    )

    segments = segment_continuous_recording(y_scan, schedule)
    assert session.h_base is not None and session.baseline_mad is not None
    scan_agg, _ = process_sweep_segments(
        segments=segments,
        sweep=sweep,
        det_cfg=det_cfg,
        ref_ir=session.h_base,
        window_post_s=session.window_post_s,
        window_pre_s=session.window_pre_s,
    )
    scan_id = create_scan_id("synthetic")
    result = analyze_scan(
        scan_id=scan_id,
        mode="synthetic",
        scan_agg=scan_agg,
        h_base=session.h_base,
        baseline_mad=session.baseline_mad,
        geometry=geometry,
        excitation=exc,
        det_cfg=det_cfg,
        calibration_valid=session.valid,
        t_cap_s=session.cap.t_cap_s if (session.cap and session.cap.cap_valid) else None,
        cap_reference_valid=bool(session.cap and session.cap.cap_valid),
        cap_peak_amplitude=(
            session.cap.cap_peak_amplitude if (session.cap and session.cap.cap_valid) else None
        ),
        extra_warnings=["SYNTHETIC MODE: simulated pipe recording (not physical hardware data)."],
    )
    scan_dir = runs_dir / "scans" / scan_id
    plots = generate_all_scan_plots(result, geometry, exc, scan_dir)
    packet = build_ai_measurement_packet(result, geometry, exc)
    report = run_multimodal_diagnostics(
        packet=packet,
        image_paths=[plots["diagnostic_sheet"]],
        opt_in_external_upload=False,
    )
    save_scan_artifacts(runs_dir, result, session, y_scan[:, None].astype(np.float32), report.to_dict(), plots)
    zip_path = export_scan_bundle_zip(scan_dir)
    print(
        json.dumps(
            {
                "mode": "synthetic",
                "scan_dir": str(scan_dir),
                "zip_bundle": str(zip_path),
                "measurement": packet,
                "diagnostics": report.to_dict(),
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="probe.py",
        description="ANTRAPHON CLI — acoustic pipe reflectometry hardware probe & DSP runner.",
    )
    parser.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR), help="Directory for local run artifacts.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dev = sub.add_parser("devices", help="List PortAudio devices and recommend a WASAPI pair.")
    p_dev.add_argument("--json", action="store_true", help="Output JSON.")
    p_dev.set_defaults(func=cmd_devices)

    p_st = sub.add_parser("selftest", help="Run two-level (+6 dB) audio integrity self-test.")
    p_st.add_argument("--input-id", type=int, default=None)
    p_st.add_argument("--output-id", type=int, default=None)
    p_st.add_argument("--exclusive", action="store_true", help="Try WASAPI exclusive mode on Windows.")
    p_st.add_argument("--f-start", type=float, default=1000.0)
    p_st.add_argument("--f-end", type=float, default=6000.0)
    p_st.add_argument("--duration", type=float, default=0.8)
    p_st.add_argument("--low-dbfs", type=float, default=-18.0)
    p_st.add_argument("--high-dbfs", type=float, default=-12.0)
    p_st.set_defaults(func=cmd_selftest)

    p_rec = sub.add_parser("record", help="Play sweep and save raw full-duplex WAV smoke test.")
    p_rec.add_argument("--output", required=True, help="Output WAV path.")
    p_rec.add_argument("--input-id", type=int, default=None)
    p_rec.add_argument("--output-id", type=int, default=None)
    p_rec.add_argument("--exclusive", action="store_true")
    p_rec.add_argument("--method", choices=["ess", "linear_chirp"], default="ess")
    p_rec.add_argument("--f-start", type=float, default=1000.0)
    p_rec.add_argument("--f-end", type=float, default=6000.0)
    p_rec.add_argument("--duration", type=float, default=0.8)
    p_rec.add_argument("--repetitions", type=int, default=1)
    p_rec.add_argument("--amplitude-dbfs", type=float, default=-12.0)
    p_rec.set_defaults(func=cmd_record)

    p_cal = sub.add_parser("calibrate", help="Capture open-pipe baseline and persist active calibration.")
    p_cal.add_argument("--length-cm", type=float, required=True, help="Measured test pipe length (cm).")
    p_cal.add_argument("--diameter-mm", type=float, required=True, help="Measured inner diameter (mm).")
    p_cal.add_argument("--standoff-cm", type=float, default=0.0, help="Measured standoff length S (cm).")
    p_cal.add_argument("--temp-c", type=float, default=None, help="Measured room temperature (C).")
    p_cal.add_argument("--fixture-id", default="default", help="Fixture setup identifier.")
    p_cal.add_argument("--input-id", type=int, default=None)
    p_cal.add_argument("--output-id", type=int, default=None)
    p_cal.add_argument("--output-channel", type=int, default=0)
    p_cal.add_argument("--exclusive", action="store_true")
    p_cal.add_argument("--method", choices=["ess", "linear_chirp"], default="ess")
    p_cal.add_argument("--f-start", type=float, default=1000.0)
    p_cal.add_argument("--f-end", type=float, default=6000.0)
    p_cal.add_argument("--duration", type=float, default=0.8)
    p_cal.add_argument("--repetitions", type=int, default=5)
    p_cal.add_argument("--amplitude-dbfs", type=float, default=-12.0)
    p_cal.set_defaults(func=cmd_calibrate)

    p_cap = sub.add_parser("calibrate-cap", help="Attach far-end rigid-cap timing reference to active calibration.")
    p_cap.set_defaults(func=cmd_calibrate_cap)

    p_scan = sub.add_parser("scan", help="Run live pipe scan against active calibration.")
    p_scan.add_argument("--temp-c", type=float, help="Current pipe air temperature in degrees Celsius.")
    p_scan.add_argument("--enable-ai", action="store_true", help="Opt in to sending PNG+JSON to configured AI API.")
    p_scan.add_argument("--export-zip", action="store_true", help="Export scan bundle ZIP.")
    p_scan.set_defaults(func=cmd_scan)

    p_straight = sub.add_parser("scan-straight", help="Experimental baseline-free echo screen for a known dry straight pipe.")
    p_straight.add_argument("--length-cm", type=float, required=True)
    p_straight.add_argument("--diameter-mm", type=float, required=True)
    p_straight.add_argument("--temp-c", type=float, required=True)
    p_straight.add_argument("--standoff-cm", type=float, default=0.0)
    p_straight.add_argument("--input-id", type=int, default=None)
    p_straight.add_argument("--output-id", type=int, default=None)
    p_straight.set_defaults(func=cmd_scan_straight)

    p_rep = sub.add_parser("replay", help="Replay a recorded scan WAV using its saved metadata.")
    p_rep.add_argument("--wav", required=True, help="Path to saved raw.wav or scan directory.")
    p_rep.add_argument("--enable-ai", action="store_true", help="Opt in to external AI analysis.")
    p_rep.set_defaults(func=cmd_replay)

    p_syn = sub.add_parser("synthetic-demo", help="Run clearly labeled synthetic pipeline smoke test.")
    p_syn.add_argument("--length-cm", type=float, default=120.0)
    p_syn.add_argument("--diameter-mm", type=float, default=25.0)
    p_syn.add_argument("--standoff-cm", type=float, default=0.0)
    p_syn.add_argument("--obstruction-cm", type=float, default=45.0)
    p_syn.add_argument("--reverberations", action="store_true")
    p_syn.add_argument("--seed", type=int, default=100)
    p_syn.set_defaults(func=cmd_synthetic_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
