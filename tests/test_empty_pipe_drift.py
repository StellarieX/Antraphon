"""Regression coverage for an independent empty-pipe comparison and its archived floor."""

import pytest

from antraphon.calibration import build_open_calibration, load_active_calibration, recheck_empty_pipe
from antraphon.config import DetectionConfig, ExcitationConfig, PipeGeometry
from antraphon.detection import analyze_scan
from antraphon.dsp import process_sweep_segments
from antraphon.excitation import build_playback_schedule, generate_excitation, segment_continuous_recording
from antraphon.simulation import SyntheticEcho, SyntheticPipeScenario, make_synthetic_audio_config, synthesize_continuous_recording
from antraphon.storage import replay_saved_scan, save_scan_artifacts
import probe


def test_independent_empty_calibration_guards_drift_and_survives_replay(tmp_path):
    geometry = PipeGeometry(length_cm=300, inner_diameter_mm=25)
    excitation = ExcitationConfig.for_geometry(geometry)
    det_cfg = DetectionConfig.for_geometry(geometry)
    audio = make_synthetic_audio_config(excitation.sample_rate_hz)
    sweep = generate_excitation(excitation)
    schedule = build_playback_schedule(sweep, repetitions=excitation.repetitions, output_channels=1)

    def capture(joint_amplitude, seed, add_blockage=False):
        echoes = [SyntheticEcho(110, joint_amplitude)]
        if add_blockage:
            echoes.append(SyntheticEcho(220, 0.30))
        return synthesize_continuous_recording(
            sweep, schedule, SyntheticPipeScenario(geometry=geometry, obstructions=echoes, seed=seed, noise_std=0.0001)
        ).astype("float32")

    def calibrate(raw):
        calibration, _ = build_open_calibration(
            raw[:, None], raw, schedule, sweep, audio, geometry, det_cfg, tmp_path, mode="live"
        )
        assert calibration.valid, calibration.warnings
        return calibration

    earlier = calibrate(capture(0.17, seed=1))
    active = calibrate(capture(0.03, seed=2))
    assert probe.main(["--runs-dir", str(tmp_path), "recheck-baseline", earlier.calibration_id]) == 0
    session = load_active_calibration(tmp_path)
    floor = session.empty_pipe_drift_floor
    assert floor is not None and floor > 0
    assert session.calibration_id == active.calibration_id
    with pytest.raises(ValueError, match="two separate"):
        recheck_empty_pipe(tmp_path, active.calibration_id)
    assert load_active_calibration(tmp_path).empty_pipe_drift_floor == floor

    def scan(raw, drift_floor):
        aggregate, _ = process_sweep_segments(
            segment_continuous_recording(raw, schedule), sweep, det_cfg, ref_ir=session.h_base,
            window_pre_s=session.window_pre_s, window_post_s=session.window_post_s,
        )
        return analyze_scan(
            "fixture-check", "live", aggregate, session.h_base, session.baseline_mad,
            geometry, excitation, det_cfg, empty_pipe_drift_floor=drift_floor,
        )

    shifted_joint_raw = capture(0.12, seed=3)
    assert scan(shifted_joint_raw, None).dsp_status == "anomaly_detected"
    limited_scan = scan(shifted_joint_raw, floor)
    assert limited_scan.dsp_status == "inconclusive"
    assert limited_scan.estimated_location_cm is None
    assert any("measured empty-pipe drift" in warning for warning in limited_scan.warnings)

    blockage = scan(capture(0.12, seed=4, add_blockage=True), floor)
    assert blockage.dsp_status == "anomaly_detected"
    assert blockage.estimated_location_cm == pytest.approx(220, abs=6)

    scan_dir = save_scan_artifacts(tmp_path, limited_scan, session, shifted_joint_raw[:, None])
    calibrate(capture(0.03, seed=5))
    assert load_active_calibration(tmp_path).empty_pipe_drift_floor is None
    replayed, _, _ = replay_saved_scan(scan_dir, tmp_path)
    assert replayed.dsp_status == limited_scan.dsp_status
    assert replayed.detection_threshold == limited_scan.detection_threshold
