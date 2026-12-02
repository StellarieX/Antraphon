"""Checks for guarded excitation, fusion safety, temperature resampling, AI consistency, and persistence."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock
import argparse
import json
import threading
import time
import unittest
import urllib.request
import zipfile

import numpy as np
from scipy.io import wavfile

from antraphon.audio import load_wav, play_and_record, select_stable_input_channel
from antraphon.calibration import (
    CalibrationSession,
    attach_cap_calibration,
    build_open_calibration,
    validate_calibration_compatibility,
)
from antraphon.config import DetectionConfig, ExcitationConfig, PipeGeometry
from antraphon.detection import analyze_scan, fuse_bidirectional_scans, resample_baseline_for_temperature
from antraphon.diagnostics import run_multimodal_diagnostics
from antraphon.dsp import (
    align_and_scale_sweep,
    compute_direct_window_slice,
    compute_stft_reflectogram,
    process_sweep_segments,
)
from antraphon.excitation import build_playback_schedule, generate_excitation, segment_continuous_recording
from antraphon.plots import plot_differential_reflectogram, plot_signed_reflectogram
from antraphon.report import generate_inspection_report_html
from antraphon.simulation import (
    SyntheticEcho,
    SyntheticPipeScenario,
    make_synthetic_audio_config,
    synthesize_continuous_recording,
)
from antraphon.storage import (
    FRONTIER_AI_PROMPT,
    append_verification_trial,
    export_scan_bundle_zip,
    load_verification_log,
    replay_saved_scan,
    save_scan_artifacts,
)
import phone_bridge
import probe


class ReviewGuardTests(unittest.TestCase):
    def test_wide_pipe_band_is_clamped(self) -> None:
        pipe = PipeGeometry(length_cm=300, inner_diameter_mm=110)
        excitation = ExcitationConfig.for_geometry(pipe, f_end_hz=4800)
        self.assertLessEqual(excitation.f_end_hz, pipe.plane_wave_limit_hz)
        excitation.validate_for_geometry(pipe)
        with self.assertRaisesRegex(ValueError, "limit for this pipe"):
            ExcitationConfig(f_end_hz=4800).validate_for_geometry(pipe)

        # Very wide 200 mm duct (plane_wave_limit ~ 812 Hz) with explicit 1000 Hz start must clamp cleanly
        wide_duct = PipeGeometry(length_cm=300, inner_diameter_mm=200)
        wide_exc = ExcitationConfig.for_geometry(wide_duct, f_start_hz=1000.0, f_end_hz=4800.0)
        self.assertLess(wide_exc.f_start_hz, wide_exc.f_end_hz)
        self.assertLessEqual(wide_exc.f_end_hz, wide_duct.plane_wave_limit_hz)
        wide_exc.validate_for_geometry(wide_duct)

    def test_live_baseline_rejects_temperature_change_and_age(self) -> None:
        pipe = PipeGeometry(length_cm=50, inner_diameter_mm=25, temperature_c=25)
        now = datetime.now(timezone.utc)
        session = CalibrationSession(
            schema_version="1.0.0", calibration_id="test", created_utc=now.isoformat(), mode="live",
            audio=make_synthetic_audio_config(), excitation=ExcitationConfig.for_geometry(pipe),
            geometry=pipe, waveform_sha256="test", window_pre_s=.005, window_post_s=.04,
            valid=True, open_npz_relpath="baseline.npz", open_wav_relpath="baseline.wav",
        )
        self.assertTrue(validate_calibration_compatibility(session, geometry=pipe)[0])
        accepted, reasons = validate_calibration_compatibility(session, geometry=replace(pipe, temperature_c=27))
        self.assertFalse(accepted)
        self.assertTrue(any("temperature changed" in reason for reason in reasons))
        stale = replace(session, created_utc=(now - timedelta(hours=25)).isoformat())
        accepted, reasons = validate_calibration_compatibility(stale)
        self.assertFalse(accepted)
        self.assertTrue(any("older than 24 hours" in reason for reason in reasons))

    def test_boundary_status_appears_in_report_and_diagnostics(self) -> None:
        packet = {"dsp_status": "anomaly_suspected", "estimated_location_cm": None}
        diagnostics = run_multimodal_diagnostics(packet=packet, image_paths=[], opt_in_external_upload=False)
        self.assertEqual(diagnostics.authoritative_dsp_status, "anomaly_suspected")
        self.assertIsNone(diagnostics.authoritative_location_cm)
        with TemporaryDirectory() as directory:
            report = Path(directory) / "scan.html"
            generate_inspection_report_html(packet, diagnostics.to_dict(), None, report)
            self.assertIn("CHECK PIPE ENDS", report.read_text(encoding="utf-8"))

    def test_fusion_never_reports_clear_both_ends_when_one_end_failed_or_suspected(self) -> None:
        dist = np.linspace(0.0, 50.0, 200)
        flat = np.full_like(dist, 0.001)
        clear_scan = {
            "length_cm": 50.0,
            "distance_cm": dist,
            "h_delta_envelope": flat,
            "detection_threshold": 0.006,
            "near_end_exclusion_cm": 9.0,
            "far_end_start_cm": 43.2,
            "dsp_status": "no_detectable_anomaly",
            "estimated_location_cm": None,
            "far_end_shadowing_ratio": 0.0,
            "occlusion_severity": "Clear",
            "nominal_resolution_cm": 4.56,
        }
        clear_scan.update(
            inspection_id="bench", source_mode="live", inner_diameter_mm=25.0,
            capture_id="scan_a", pipe_end="A",
        )
        scan_b = {**clear_scan, "capture_id": "scan_b", "pipe_end": "B"}
        failed_scan = {**clear_scan, "dsp_status": "inconclusive"}
        fused_fail = fuse_bidirectional_scans(failed_scan, scan_b)
        self.assertEqual(fused_fail.fusion_verdict, "inconclusive")
        self.assertIn("End A", fused_fail.summary)

        suspected_scan = {
            **clear_scan,
            "dsp_status": "anomaly_suspected",
            "occlusion_severity": "Near-End Echo in Dead Zone (~6.1 cm)",
        }
        fused_susp = fuse_bidirectional_scans(suspected_scan, scan_b)
        self.assertEqual(fused_susp.fusion_verdict, "far_end_advisory")
        self.assertIn("Near-End Echo", fused_susp.summary)

        fused_clear = fuse_bidirectional_scans(clear_scan, scan_b)
        self.assertEqual(fused_clear.fusion_verdict, "clear_both_ends")
        self.assertLess(fused_clear.dual_end_direct_coverage_pct, 100.0)
        self.assertNotIn("full pipe", fused_clear.summary)
        for invalid_b in (
            {**scan_b, "capture_id": "scan_a"},
            {**scan_b, "inspection_id": "other-pipe"},
            {**scan_b, "pipe_end": "A"},
            {**scan_b, "inner_diameter_mm": 50.0},
        ):
            with self.assertRaises(ValueError):
                fuse_bidirectional_scans(clear_scan, invalid_b)

    def test_temperature_resampling_eliminates_joint_echo_drift_false_alarm(self) -> None:
        geom_base = PipeGeometry(length_cm=300.0, inner_diameter_mm=50.0, temperature_c=20.0)
        geom_warm = PipeGeometry(length_cm=300.0, inner_diameter_mm=50.0, temperature_c=24.0)
        exc = ExcitationConfig.for_geometry(geom_base, sample_rate_hz=48000, repetitions=5)
        det = DetectionConfig.for_geometry(geom_base)
        sweep = generate_excitation(exc)
        sched = build_playback_schedule(sweep, repetitions=exc.repetitions, output_channels=1)
        joints = [
            SyntheticEcho(distance_cm=100.0, amplitude=0.14),
            SyntheticEcho(distance_cm=200.0, amplitude=0.12),
        ]
        sim_base = synthesize_continuous_recording(
            sweep=sweep,
            schedule=sched,
            scenario=SyntheticPipeScenario(
                geometry=geom_base, obstructions=joints, noise_std=0.0005, seed=11
            ),
        )
        sim_warm = synthesize_continuous_recording(
            sweep=sweep,
            schedule=sched,
            scenario=SyntheticPipeScenario(
                geometry=geom_warm, obstructions=joints, noise_std=0.0005, seed=12
            ),
        )
        agg_base, _ = process_sweep_segments(
            segment_continuous_recording(sim_base, sched),
            sweep=sweep, det_cfg=det, ref_ir=None, window_post_s=0.045, window_pre_s=0.005,
        )
        agg_warm, _ = process_sweep_segments(
            segment_continuous_recording(sim_warm, sched),
            sweep=sweep, det_cfg=det, ref_ir=agg_base.h_median, window_post_s=0.045, window_pre_s=0.005,
        )
        # Without temperature resampling, the shifted joint echoes cause a false internal detection
        uncompensated = analyze_scan(
            scan_id="uncomp", mode="synthetic", scan_agg=agg_warm,
            h_base=agg_base.h_median, baseline_mad=agg_base.mad,
            geometry=geom_warm, excitation=exc, det_cfg=det,
        )
        self.assertEqual(uncompensated.dsp_status, "anomaly_detected")

        # With temperature resampling, joint echoes cancel cleanly -> no false internal alarm
        compensated = analyze_scan(
            scan_id="comp", mode="synthetic", scan_agg=agg_warm,
            h_base=agg_base.h_median, baseline_mad=agg_base.mad,
            geometry=geom_warm, excitation=exc, det_cfg=det,
            baseline_temperature_c=geom_base.temperature_c,
        )
        self.assertEqual(compensated.dsp_status, "no_detectable_anomaly")

    def test_corrupt_verification_log_is_backed_up_before_append(self) -> None:
        with TemporaryDirectory() as directory:
            runs_dir = Path(directory)
            log_path = runs_dir / "verification_log.json"
            log_path.write_text("{corrupt json", encoding="utf-8")
            self.assertEqual(load_verification_log(runs_dir), [])
            append_verification_trial(runs_dir, "scan_1", "anomaly_detected", 20.0, 20.5)
            backups = list(runs_dir.glob("verification_log.corrupt.*.json"))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_text(encoding="utf-8"), "{corrupt json")
            trials = load_verification_log(runs_dir)
            self.assertEqual(len(trials), 1)
            self.assertEqual(trials[0]["scan_id"], "scan_1")

    def test_ai_report_rejects_unstructured_verdicts_and_fault_claims(self) -> None:
        with TemporaryDirectory() as directory:
            img = Path(directory) / "sheet.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\n")
            packet = {
                "dsp_status": "anomaly_detected",
                "estimated_location_cm": 20.2,
                "validated_fault_classes": [],
            }
            contradictory = (
                '{"summary": "The pipe is completely clear with no obstruction.", '
                '"observations": ["Flat curve"], "possible_explanations": ["None"], '
                '"limitations": ["None"], "recommended_next_test": "Done"}'
            )
            rep = run_multimodal_diagnostics(
                packet=packet, image_paths=[img], opt_in_external_upload=True,
                provider_caller=lambda _p, _imgs: contradictory,
            )
            self.assertEqual(rep.source, "offline_deterministic_fallback")
            self.assertIn("hypothesis and verification codes", rep.api_error or "")
            self.assertNotIn("completely clear", rep.summary)

            fault_claim = (
                '{"hypotheses": ["Pipe integrity is compromised at 24 cm by a confirmed crack."], '
                '"next_test": "repeat_scan"}'
            )
            fault_report = run_multimodal_diagnostics(
                packet=packet, image_paths=[img], opt_in_external_upload=True,
                provider_caller=lambda _p, _imgs: fault_claim,
            )
            self.assertEqual(fault_report.source, "offline_deterministic_fallback")
            self.assertIn("Unknown model hypothesis code", fault_report.api_error or "")
            self.assertNotIn("confirmed crack", fault_report.summary)

    def test_play_and_record_timeout_stops_stalled_driver(self) -> None:
        class StalledSD:
            def __init__(self) -> None:
                self.stopped = False

            def playrec(self, buf, **kwargs):
                return np.zeros((len(buf), 1), dtype=np.float32)

            def wait(self) -> None:
                time.sleep(2.0)

            def stop(self) -> None:
                self.stopped = True

        sd = StalledSD()
        audio_cfg = make_synthetic_audio_config()
        pb = np.zeros((4800, 1), dtype=np.float32)
        with self.assertRaisesRegex(RuntimeError, "timed out"):
            play_and_record(pb, audio_cfg, sd_module=sd, retry_fallback_on_duplex_error=False, timeout_s=0.1)
        self.assertTrue(sd.stopped)

    def test_cancellation_db_is_scale_invariant_to_gain_alpha(self) -> None:
        fs = 48000
        n = 2000
        time_s = (np.arange(n, dtype=np.float64) - 240) / fs
        direct_slice = compute_direct_window_slice(time_s, pre_ms=1.5, post_ms=2.5)
        ref_ir = np.exp(-0.5 * (time_s / 0.0003) ** 2) * np.cos(2 * np.pi * 2500.0 * time_s)
        rng = np.random.default_rng(7)
        perturbation = np.zeros_like(ref_ir)
        perturbation[direct_slice] = 0.05 * rng.standard_normal(len(ref_ir[direct_slice]))

        results = []
        for alpha in (0.2, 1.0, 4.0):
            scaled_ir = alpha * (ref_ir + perturbation)
            aligned = align_and_scale_sweep(
                ir=scaled_ir,
                time_s=time_s,
                ref_ir=ref_ir,
                direct_slice=direct_slice,
                sweep_index=0,
                gain_bounds=(0.1, 10.0),
                fs=fs,
            )
            results.append(aligned)

        c_low, c_unit, c_high = (r.cancellation_db for r in results)
        self.assertAlmostEqual(c_low, c_unit, delta=0.05)
        self.assertAlmostEqual(c_high, c_unit, delta=0.05)

    def test_short_pipe_rigid_cap_anchor_detected(self) -> None:
        geom = PipeGeometry(length_cm=18.0, inner_diameter_mm=25.0, temperature_c=25.0)
        exc = ExcitationConfig.for_geometry(geom, sample_rate_hz=48000, repetitions=3)
        det = DetectionConfig.for_geometry(geom)
        sweep = generate_excitation(exc)
        sched = build_playback_schedule(sweep, repetitions=exc.repetitions, output_channels=1)
        audio_cfg = make_synthetic_audio_config(sample_rate_hz=48000)

        empty_rec = synthesize_continuous_recording(
            sweep=sweep,
            schedule=sched,
            scenario=SyntheticPipeScenario(geometry=geom, obstructions=[], noise_std=0.0005, seed=21),
        )
        cap_rec = synthesize_continuous_recording(
            sweep=sweep,
            schedule=sched,
            scenario=SyntheticPipeScenario(
                geometry=geom,
                obstructions=[SyntheticEcho(distance_cm=geom.length_cm, amplitude=0.35)],
                noise_std=0.0005,
                seed=22,
            ),
        )
        with TemporaryDirectory() as directory:
            runs_dir = Path(directory)
            open_session, _ = build_open_calibration(
                raw_audio=empty_rec[:, None].astype(np.float32),
                selected_mono=empty_rec,
                schedule=sched,
                sweep=sweep,
                audio_cfg=audio_cfg,
                geometry=geom,
                det_cfg=det,
                runs_dir=runs_dir,
                mode="synthetic",
                activate=True,
            )
            _, cap_data = attach_cap_calibration(
                open_session=open_session,
                raw_audio=cap_rec[:, None].astype(np.float32),
                selected_mono=cap_rec,
                schedule=sched,
                sweep=sweep,
                audio_cfg=audio_cfg,
                det_cfg=det,
                runs_dir=runs_dir,
                activate=True,
            )
        self.assertTrue(cap_data.cap_valid)
        expected_t_cap = 2.0 * geom.length_m / geom.sound_speed_m_s
        self.assertAlmostEqual(cap_data.t_cap_s, expected_t_cap, delta=0.0006)

    def test_interior_echo_does_not_become_cap_anchor(self) -> None:
        geometry = PipeGeometry(50.0, 25.0, temperature_c=25.0)
        exc = ExcitationConfig.for_geometry(geometry, f_end_hz=4800.0)
        det = DetectionConfig.for_geometry(geometry)
        sweep = generate_excitation(exc)
        schedule = build_playback_schedule(sweep)
        audio = make_synthetic_audio_config()

        def capture(seed: int, far_end_amplitude: float, obstructions: list[SyntheticEcho]) -> np.ndarray:
            return synthesize_continuous_recording(
                sweep, schedule, SyntheticPipeScenario(
                    geometry, obstructions=obstructions, far_end_amplitude=far_end_amplitude,
                    noise_std=0.0004, seed=seed,
                ),
            )

        baseline = capture(61, -0.12, [])
        with TemporaryDirectory() as directory:
            runs = Path(directory)
            session, _ = build_open_calibration(
                baseline, baseline, schedule, sweep, audio, geometry, det, runs, mode="synthetic",
            )
            for echo_amplitude, reflections, expected in (
                (-0.12, [SyntheticEcho(34.0, 0.20)], False),
                (0.22, [], True),
                (0.22, [SyntheticEcho(34.0, 0.20)], True),
            ):
                recording = capture(62, echo_amplitude, reflections)
                _, cap = attach_cap_calibration(
                    session, recording, recording, schedule, sweep, audio, det, runs, activate=False,
                )
                self.assertEqual(cap.cap_valid, expected)
                if expected:
                    arrival_cm = 50.0 * geometry.sound_speed_m_s * cap.t_cap_s
                    self.assertAlmostEqual(arrival_cm, 50.0, delta=1.5)

    def test_replay_prefix_deduplication_latest_guard_and_prompt_refresh(self) -> None:
        geom = PipeGeometry(length_cm=50.0, inner_diameter_mm=25.0, temperature_c=25.0)
        exc = ExcitationConfig.for_geometry(geom, sample_rate_hz=48000, repetitions=5)
        det = DetectionConfig.for_geometry(geom)
        sweep = generate_excitation(exc)
        sched = build_playback_schedule(sweep, repetitions=exc.repetitions, output_channels=1)
        audio_cfg = make_synthetic_audio_config(sample_rate_hz=48000)

        base_rec = synthesize_continuous_recording(
            sweep=sweep,
            schedule=sched,
            scenario=SyntheticPipeScenario(geometry=geom, obstructions=[], noise_std=0.0005, seed=31),
        )
        scan_rec = synthesize_continuous_recording(
            sweep=sweep,
            schedule=sched,
            scenario=SyntheticPipeScenario(
                geometry=geom,
                obstructions=[SyntheticEcho(distance_cm=22.0, amplitude=0.22)],
                noise_std=0.0005,
                seed=32,
            ),
        )
        with TemporaryDirectory() as directory:
            runs_dir = Path(directory)
            cal_session, _ = build_open_calibration(
                raw_audio=base_rec[:, None].astype(np.float32),
                selected_mono=base_rec,
                schedule=sched,
                sweep=sweep,
                audio_cfg=audio_cfg,
                geometry=geom,
                det_cfg=det,
                runs_dir=runs_dir,
                mode="synthetic",
                activate=True,
            )
            segs = segment_continuous_recording(scan_rec, sched)
            scan_agg, _ = process_sweep_segments(
                segments=segs,
                sweep=sweep,
                det_cfg=det,
                ref_ir=cal_session.h_base,
                window_post_s=cal_session.window_post_s,
                window_pre_s=cal_session.window_pre_s,
            )
            assert cal_session.h_base is not None and cal_session.baseline_mad is not None
            res1 = analyze_scan(
                scan_id="scan_test_001",
                mode="synthetic",
                scan_agg=scan_agg,
                h_base=cal_session.h_base,
                baseline_mad=cal_session.baseline_mad,
                geometry=geom,
                excitation=exc,
                det_cfg=det,
            )
            scan_dir1 = save_scan_artifacts(
                runs_dir, res1, cal_session, scan_rec[:, None].astype(np.float32), update_latest=True
            )
            save_scan_artifacts(
                runs_dir,
                replace(res1, scan_id="scan_other_002"),
                cal_session,
                scan_rec[:, None].astype(np.float32),
                update_latest=False,
            )
            latest_meta = json.loads((runs_dir / "latest_scan.json").read_text(encoding="utf-8"))
            self.assertEqual(latest_meta["scan_id"], "scan_test_001")

            (scan_dir1 / "FRONTIER_AI_PROMPT.txt").write_text("STALE_PROMPT", encoding="utf-8")
            zip_path = export_scan_bundle_zip(scan_dir1)
            with zipfile.ZipFile(zip_path) as zf:
                self.assertEqual(zf.read("FRONTIER_AI_PROMPT.txt").decode("utf-8"), FRONTIER_AI_PROMPT)

            rep1, rep1_sess, rep1_raw = replay_saved_scan(scan_dir1, runs_dir=runs_dir)
            self.assertEqual(rep1.scan_id, "replay_scan_test_001")
            rep1_dir = save_scan_artifacts(
                runs_dir, rep1, rep1_sess, rep1_raw, update_latest=False
            )
            rep2, _, _ = replay_saved_scan(rep1_dir, runs_dir=runs_dir)
            self.assertEqual(rep2.scan_id, "replay_scan_test_001")

    def test_phone_bridge_status_returns_full_calibration_fields(self) -> None:
        geom = PipeGeometry(length_cm=65.0, inner_diameter_mm=50.0, standoff_cm=3.0, temperature_c=23.5)
        exc = ExcitationConfig.for_geometry(geom, sample_rate_hz=48000, repetitions=4)
        det = DetectionConfig.for_geometry(geom, webaudio=True)
        sweep = generate_excitation(exc)
        sched = build_playback_schedule(sweep, repetitions=exc.repetitions, output_channels=1)
        audio_cfg = phone_bridge._make_phone_audio_config(48000, {})
        base_rec = synthesize_continuous_recording(
            sweep=sweep,
            schedule=sched,
            scenario=SyntheticPipeScenario(geometry=geom, obstructions=[], noise_std=0.0005, seed=41),
        )
        with TemporaryDirectory() as directory:
            runs_dir = Path(directory)
            build_open_calibration(
                raw_audio=base_rec[:, None].astype(np.float32),
                selected_mono=base_rec,
                schedule=sched,
                sweep=sweep,
                audio_cfg=audio_cfg,
                geometry=geom,
                det_cfg=det,
                runs_dir=runs_dir,
                mode="live",
                activate=True,
            )

            class _Handler(phone_bridge.PhoneBridgeHandler):
                pass

            _Handler.runs_dir = runs_dir
            _Handler.pairing_token = "unit-test-token"
            httpd = phone_bridge.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/status",
                    headers={"Authorization": "Bearer unit-test-token"},
                )
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
            finally:
                httpd.shutdown()
                httpd.server_close()
                thread.join(timeout=2.0)

        self.assertTrue(payload["calibrated"])
        self.assertEqual(payload["length_cm"], 65.0)
        self.assertEqual(payload["diameter_mm"], 50.0)
        self.assertEqual(payload["standoff_cm"], 3.0)
        self.assertEqual(payload["temperature_c"], 23.5)
        self.assertEqual(payload["f_start_hz"], exc.f_start_hz)
        self.assertEqual(payload["f_end_hz"], exc.f_end_hz)
        self.assertEqual(payload["repetitions"], 4)
        self.assertEqual(payload["amplitude_dbfs"], exc.amplitude_dbfs)

    def test_defensive_empty_segments_and_short_stft_guards(self) -> None:
        geom = PipeGeometry(length_cm=50.0, inner_diameter_mm=25.0)
        exc = ExcitationConfig.for_geometry(geom, sample_rate_hz=48000, repetitions=3)
        det = DetectionConfig.for_geometry(geom)
        sweep = generate_excitation(exc)

        with self.assertRaisesRegex(ValueError, "No sweep segments"):
            process_sweep_segments([], sweep=sweep, det_cfg=det)

        with self.assertRaisesRegex(ValueError, "Signal too short"):
            compute_stft_reflectogram(
                np.zeros(3, dtype=np.float64),
                np.zeros(3, dtype=np.float64),
                sample_rate_hz=48000,
                time_to_distance_cm=lambda t: t * 17171.0,
            )

    def test_geometry_and_excitation_reject_non_finite_values(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaisesRegex(ValueError, "finite"):
                PipeGeometry(length_cm=bad, inner_diameter_mm=25.0).validate()
            with self.assertRaisesRegex(ValueError, "finite"):
                ExcitationConfig(f_start_hz=bad, f_end_hz=4800.0).validate()
            with self.assertRaisesRegex(ValueError, "finite"):
                phone_bridge._build_configs_from_qs({"fs": "48000", "length_cm": str(bad), "diameter_mm": "25"})

    def test_wide_duct_does_not_self_mask_interior_obstruction(self) -> None:
        geom = PipeGeometry(length_cm=300.0, inner_diameter_mm=200.0, temperature_c=20.0)
        exc = ExcitationConfig.for_geometry(geom, sample_rate_hz=48000, repetitions=3)
        det = DetectionConfig.for_geometry(geom)
        sweep = generate_excitation(exc)
        sched = build_playback_schedule(sweep, repetitions=exc.repetitions, output_channels=1)
        audio_cfg = make_synthetic_audio_config(48000)

        base_rec = synthesize_continuous_recording(
            sweep=sweep,
            schedule=sched,
            scenario=SyntheticPipeScenario(geometry=geom, obstructions=[], noise_std=0.0004, seed=51),
        )
        scan_rec = synthesize_continuous_recording(
            sweep=sweep,
            schedule=sched,
            scenario=SyntheticPipeScenario(
                geometry=geom,
                obstructions=[SyntheticEcho(distance_cm=150.0, amplitude=0.25)],
                noise_std=0.0004,
                seed=52,
            ),
        )
        with TemporaryDirectory() as directory:
            sess, _ = build_open_calibration(
                raw_audio=base_rec[:, None].astype(np.float32),
                selected_mono=base_rec,
                schedule=sched,
                sweep=sweep,
                audio_cfg=audio_cfg,
                geometry=geom,
                det_cfg=det,
                runs_dir=Path(directory),
                mode="synthetic",
                activate=False,
            )
        segs = segment_continuous_recording(scan_rec, sched)
        assert sess.h_base is not None and sess.baseline_mad is not None
        agg, _ = process_sweep_segments(
            segs, sweep, det, ref_ir=sess.h_base, window_post_s=sess.window_post_s, window_pre_s=sess.window_pre_s
        )
        res = analyze_scan(
            scan_id="wide_200mm",
            mode="synthetic",
            scan_agg=agg,
            h_base=sess.h_base,
            baseline_mad=sess.baseline_mad,
            geometry=geom,
            excitation=exc,
            det_cfg=det,
        )
        self.assertEqual(res.dsp_status, "anomaly_detected")
        self.assertIsNotNone(res.estimated_location_cm)
        self.assertAlmostEqual(float(res.estimated_location_cm), 150.0, delta=15.0)

    def test_probe_cli_record_calibrate_replay_and_synthetic_clamp(self) -> None:
        audio_cfg = make_synthetic_audio_config(48000)
        with TemporaryDirectory() as directory:
            runs_dir = Path(directory)
            # cmd_record must run without undefined variable errors
            out_wav = runs_dir / "rec.wav"

            def fake_play_and_record(playback_2d, _acfg):
                mono = np.zeros(len(playback_2d), dtype=np.float64)
                return SimpleNamespace(
                    raw_audio=mono[:, None].astype(np.float32),
                    selected_mono=mono,
                    sample_rate_hz=48000,
                    peak_abs=0.0,
                    rms=0.0,
                    clipping_fraction=0.0,
                    is_clipped=False,
                    is_silent=True,
                    status_flags=[],
                )

            with (
                mock.patch.object(probe, "negotiate_audio_config", return_value=(audio_cfg, [])),
                mock.patch.object(probe, "play_and_record", side_effect=fake_play_and_record),
            ):
                rc_rec = probe.cmd_record(
                    argparse.Namespace(
                        input_id=0,
                        output_id=0,
                        exclusive=False,
                        method="ess",
                        f_start=1000.0,
                        f_end=6000.0,
                        duration=0.3,
                        repetitions=1,
                        amplitude_dbfs=-12.0,
                        output=str(out_wav),
                    )
                )
            self.assertEqual(rc_rec, 2)
            self.assertTrue(out_wav.is_file())

            # cmd_calibrate must clamp 6000 Hz to 110 mm plane-wave limit
            cal_geom = PipeGeometry(200.0, 110.0, temperature_c=20.0)
            cal_exc = ExcitationConfig.for_geometry(
                cal_geom, sample_rate_hz=48000, f_start_hz=1000.0, f_end_hz=6000.0, repetitions=3
            )
            cal_sweep = generate_excitation(cal_exc)
            cal_sched = build_playback_schedule(cal_sweep, repetitions=3, output_channels=1)
            cal_mono = synthesize_continuous_recording(
                cal_sweep,
                cal_sched,
                SyntheticPipeScenario(geometry=cal_geom, obstructions=[], noise_std=0.0004, seed=55),
            )

            def fake_cal_play_and_record(_playback_2d, _acfg):
                return SimpleNamespace(
                    raw_audio=cal_mono[:, None].astype(np.float32),
                    audio_config=audio_cfg,
                    selected_mono=cal_mono,
                    sample_rate_hz=48000,
                    peak_abs=float(np.max(np.abs(cal_mono))),
                    rms=float(np.sqrt(np.mean(cal_mono**2))),
                    clipping_fraction=0.0,
                    is_clipped=False,
                    is_silent=False,
                    status_flags=[],
                )

            with (
                mock.patch.object(probe, "negotiate_audio_config", return_value=(audio_cfg, [])),
                mock.patch.object(probe, "play_and_record", side_effect=fake_cal_play_and_record),
            ):
                rc_cal = probe.cmd_calibrate(
                    argparse.Namespace(
                        runs_dir=str(runs_dir),
                        length_cm=200.0,
                        diameter_mm=110.0,
                        standoff_cm=0.0,
                        temp_c=20.0,
                        fixture_id="default",
                        input_id=0,
                        output_id=0,
                        output_channel=0,
                        exclusive=False,
                        method="ess",
                        f_start=1000.0,
                        f_end=6000.0,
                        duration=0.8,
                        repetitions=3,
                        amplitude_dbfs=-12.0,
                    )
                )
            self.assertEqual(rc_cal, 0)
            manifest = json.loads((runs_dir / "active_calibration.json").read_text(encoding="utf-8"))
            self.assertLessEqual(
                manifest["excitation"]["f_end_hz"],
                cal_geom.plane_wave_limit_hz,
            )

            # cmd_synthetic_demo on wide 110 mm pipe must succeed and clamp excitation
            syn_runs = runs_dir / "syn"
            rc_syn = probe.cmd_synthetic_demo(
                argparse.Namespace(
                    runs_dir=str(syn_runs),
                    length_cm=200.0,
                    diameter_mm=110.0,
                    standoff_cm=0.0,
                    obstruction_cm=100.0,
                    reverberations=False,
                    seed=100,
                )
            )
            self.assertEqual(rc_syn, 0)
            latest_before = json.loads((syn_runs / "latest_scan.json").read_text(encoding="utf-8"))

            # cmd_replay must NOT overwrite latest_scan.json
            with mock.patch.object(probe, "save_scan_artifacts", wraps=probe.save_scan_artifacts) as spy_save:
                rc_rep = probe.cmd_replay(
                    argparse.Namespace(
                        runs_dir=str(syn_runs),
                        wav=str(syn_runs / latest_before["scan_dir"]),
                        enable_ai=False,
                    )
                )
            self.assertEqual(rc_rep, 0)
            self.assertFalse(spy_save.call_args.kwargs.get("update_latest", True))

    def test_phone_bridge_scan_persists_scan_temperature_in_metadata(self) -> None:
        geom_cal = PipeGeometry(
            length_cm=50.0,
            inner_diameter_mm=25.0,
            standoff_cm=0.0,
            temperature_c=25.0,
            temperature_assumed=False,
            fixture_id="iphone-webaudio",
        )
        geom_scan = PipeGeometry(
            length_cm=50.0,
            inner_diameter_mm=25.0,
            standoff_cm=0.0,
            temperature_c=26.0,
            temperature_assumed=False,
            fixture_id="iphone-webaudio",
        )
        exc = ExcitationConfig.for_geometry(geom_cal, sample_rate_hz=48000, f_start_hz=1000.0, f_end_hz=4800.0, repetitions=5)
        det = DetectionConfig.for_geometry(geom_cal, webaudio=True)
        sweep = generate_excitation(exc)
        sched = build_playback_schedule(sweep, repetitions=exc.repetitions, output_channels=1)
        audio_cfg = phone_bridge._make_phone_audio_config(48000, {})
        base_rec = synthesize_continuous_recording(
            sweep=sweep,
            schedule=sched,
            scenario=SyntheticPipeScenario(geometry=geom_cal, obstructions=[], noise_std=0.0004, seed=61),
        )
        scan_rec = synthesize_continuous_recording(
            sweep=sweep,
            schedule=build_playback_schedule(sweep, repetitions=3, output_channels=1),
            scenario=SyntheticPipeScenario(
                geometry=geom_scan,
                obstructions=[SyntheticEcho(distance_cm=25.0, amplitude=0.25)],
                noise_std=0.0004,
                seed=62,
            ),
        )
        with TemporaryDirectory() as directory:
            runs_dir = Path(directory)
            build_open_calibration(
                raw_audio=base_rec[:, None].astype(np.float32),
                selected_mono=base_rec,
                schedule=sched,
                sweep=sweep,
                audio_cfg=audio_cfg,
                geometry=geom_cal,
                det_cfg=det,
                runs_dir=runs_dir,
                mode="live",
                activate=True,
            )

            class _Handler(phone_bridge.PhoneBridgeHandler):
                pass

            _Handler.runs_dir = runs_dir
            _Handler.pairing_token = "temp-token"
            httpd = phone_bridge.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                qs = (
                    f"fs=48000&length_cm=50&diameter_mm=25&standoff_cm=0&temp_c=26.0"
                    f"&f_start={exc.f_start_hz}&f_end={exc.f_end_hz}&repetitions=3&amp_dbfs={exc.amplitude_dbfs}"
                    "&inspection_id=pipe-1&pipe_end=A"
                )
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/scan?{qs}",
                    data=scan_rec.astype("<f4").tobytes(),
                    headers={
                        "Authorization": "Bearer temp-token",
                        "Content-Type": "application/octet-stream",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=15.0) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
            finally:
                httpd.shutdown()
                httpd.server_close()
                thread.join(timeout=2.0)

            scan_id = payload["measurement"]["scan_id"]
            saved_meta = json.loads((runs_dir / "scans" / scan_id / "scan_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_meta["calibration_manifest"]["geometry"]["temperature_c"], 26.0)
            self.assertEqual(saved_meta["baseline_temperature_c"], 25.0)
            self.assertEqual(saved_meta["calibration_manifest"]["excitation"]["repetitions"], 5)
            self.assertEqual(saved_meta["capture"]["excitation"]["repetitions"], 3)
            self.assertEqual(payload["measurement"]["inspection_id"], "pipe-1")
            self.assertEqual(payload["measurement"]["pipe_end"], "A")
            scan_dir = runs_dir / "scans" / scan_id
            with TemporaryDirectory() as portable_dir:
                isolated = Path(portable_dir)
                with zipfile.ZipFile(export_scan_bundle_zip(scan_dir)) as bundle:
                    bundle.extractall(isolated)
                replayed, _, _ = replay_saved_scan(isolated, isolated)
            measurement = payload["measurement"]
            self.assertEqual(replayed.quality_metrics["total_sweeps"], 3)
            self.assertEqual(replayed.dsp_status, "anomaly_detected")
            self.assertEqual(round(replayed.estimated_location_cm, 2), measurement["estimated_location_cm"])
            self.assertEqual(replayed.capture.capture_id, scan_id)

    def test_wide_pipe_remains_compatible_under_one_degree_cooling(self) -> None:
        g_cal = PipeGeometry(200.0, 110.0, 0.0, 25.0, temperature_assumed=False)
        g_scan = PipeGeometry(200.0, 110.0, 0.0, 24.0, temperature_assumed=False)
        exc_cal = ExcitationConfig.for_geometry(g_cal, sample_rate_hz=48000, f_start_hz=1000.0, f_end_hz=4800.0, repetitions=3)
        exc_scan_synced = ExcitationConfig.for_geometry(
            g_scan, sample_rate_hz=48000, f_start_hz=1000.0, f_end_hz=exc_cal.f_end_hz, repetitions=3
        )
        det = DetectionConfig.for_geometry(g_cal)
        sweep = generate_excitation(exc_cal)
        sched = build_playback_schedule(sweep, repetitions=3, output_channels=1)
        base_rec = synthesize_continuous_recording(
            sweep=sweep,
            schedule=sched,
            scenario=SyntheticPipeScenario(geometry=g_cal, obstructions=[], noise_std=0.0004, seed=71),
        )
        with TemporaryDirectory() as directory:
            sess, _ = build_open_calibration(
                raw_audio=base_rec[:, None].astype(np.float32),
                selected_mono=base_rec,
                schedule=sched,
                sweep=sweep,
                audio_cfg=make_synthetic_audio_config(48000),
                geometry=g_cal,
                det_cfg=det,
                runs_dir=Path(directory),
                mode="live",
                activate=False,
            )
        ok1, reasons1 = validate_calibration_compatibility(sess, geometry=g_scan)
        self.assertTrue(ok1, f"Unexpected cooling rejection: {reasons1}")
        ok2, reasons2 = validate_calibration_compatibility(sess, geometry=g_scan, excitation=exc_scan_synced)
        self.assertTrue(ok2, f"Unexpected cooled band rejection: {reasons2}")

    def test_report_html_handles_empty_chirp_band_without_crashing(self) -> None:
        with TemporaryDirectory() as directory:
            out_path = Path(directory) / "report.html"
            generate_inspection_report_html(
                packet={"scan_id": "scan_empty_band", "dsp_status": "inconclusive", "chirp_band_hz": []},
                diagnostics=None,
                plot_paths=None,
                out_path=out_path,
            )
            content = out_path.read_text(encoding="utf-8")
            self.assertIn("RETRY REQUIRED", content)

    def test_replay_preserves_baseline_temperature_for_joint_compensation(self) -> None:
        geom_base = PipeGeometry(length_cm=300.0, inner_diameter_mm=50.0, temperature_c=20.0, temperature_assumed=False)
        geom_warm = PipeGeometry(length_cm=300.0, inner_diameter_mm=50.0, temperature_c=21.5, temperature_assumed=False)
        exc = ExcitationConfig.for_geometry(geom_base, sample_rate_hz=48000, repetitions=5)
        det = DetectionConfig.for_geometry(geom_base)
        sweep = generate_excitation(exc)
        sched = build_playback_schedule(sweep, repetitions=exc.repetitions, output_channels=1)
        joints = [
            SyntheticEcho(distance_cm=100.0, amplitude=0.14),
            SyntheticEcho(distance_cm=200.0, amplitude=0.12),
        ]
        sim_base = synthesize_continuous_recording(
            sweep=sweep,
            schedule=sched,
            scenario=SyntheticPipeScenario(geometry=geom_base, obstructions=joints, noise_std=0.0005, seed=81),
        )
        sim_warm = synthesize_continuous_recording(
            sweep=sweep,
            schedule=sched,
            scenario=SyntheticPipeScenario(geometry=geom_warm, obstructions=joints, noise_std=0.0005, seed=82),
        )
        with TemporaryDirectory() as directory:
            runs_dir = Path(directory)
            cal_session, _ = build_open_calibration(
                raw_audio=sim_base[:, None].astype(np.float32),
                selected_mono=sim_base,
                schedule=sched,
                sweep=sweep,
                audio_cfg=make_synthetic_audio_config(48000),
                geometry=geom_base,
                det_cfg=det,
                runs_dir=runs_dir,
                mode="synthetic",
                activate=True,
            )
            assert cal_session.h_base is not None and cal_session.baseline_mad is not None
            scan_agg, _ = process_sweep_segments(
                segment_continuous_recording(sim_warm, sched),
                sweep=sweep,
                det_cfg=det,
                ref_ir=cal_session.h_base,
                window_post_s=cal_session.window_post_s,
                window_pre_s=cal_session.window_pre_s,
            )
            res = analyze_scan(
                scan_id="scan_temp_shift",
                mode="synthetic",
                scan_agg=scan_agg,
                h_base=cal_session.h_base,
                baseline_mad=cal_session.baseline_mad,
                geometry=geom_warm,
                excitation=exc,
                det_cfg=det,
                baseline_temperature_c=geom_base.temperature_c,
            )
            scan_dir = save_scan_artifacts(
                runs_dir,
                res,
                replace(cal_session, geometry=geom_warm),
                sim_warm[:, None].astype(np.float32),
                baseline_temperature_c=geom_base.temperature_c,
            )
            replayed, replay_session, replay_raw = replay_saved_scan(scan_dir, runs_dir=runs_dir)
            replay_dir = save_scan_artifacts(
                runs_dir, replayed, replay_session, replay_raw, update_latest=False,
            )
            second, _, _ = replay_saved_scan(replay_dir, runs_dir=runs_dir)
            self.assertEqual(second.dsp_status, replayed.dsp_status)
            self.assertEqual(second.capture.baseline_temperature_c, 20.0)
            self.assertEqual(second.capture.source_mode, "synthetic")
            self.assertEqual(second.capture.capture_id, res.scan_id)
            with self.assertRaisesRegex(ValueError, "physical capture"):
                append_verification_trial(runs_dir, second.scan_id, second.dsp_status, None, None, capture=second.capture)
        self.assertEqual(replayed.dsp_status, "no_detectable_anomaly")

    def test_plots_audio_uint8_and_fusion_defensive_edge_cases(self) -> None:
        self.assertEqual(select_stable_input_channel(np.zeros((0, 2), dtype=np.float32)), 0)
        with TemporaryDirectory() as directory:
            tmp_dir = Path(directory)
            u8_path = tmp_dir / "u8.wav"
            wavfile.write(str(u8_path), 48000, np.array([0, 128, 255], dtype=np.uint8))
            loaded, fs = load_wav(u8_path)
            self.assertEqual(fs, 48000)
            self.assertAlmostEqual(float(loaded[1]), 0.0, delta=1e-6)
            self.assertAlmostEqual(float(loaded[0]), -1.0, delta=1e-6)

            # Empty plot display window must render placeholder cleanly instead of np.max crash
            geom = PipeGeometry(length_cm=50.0, inner_diameter_mm=25.0)
            empty_res = SimpleNamespace(
                mode="synthetic",
                scan_id="empty_plot",
                calibration_valid=True,
                distance_cm=np.array([], dtype=np.float64),
                time_s=np.array([], dtype=np.float64),
                h_base=np.array([], dtype=np.float64),
                h_scan=np.array([], dtype=np.float64),
                h_delta=np.array([], dtype=np.float64),
                h_delta_envelope=np.array([], dtype=np.float64),
                near_end_exclusion_cm=9.0,
                candidate_peaks=[],
                detection_threshold=0.01,
                dsp_status="inconclusive",
                estimated_location_cm=None,
            )
            p1 = plot_signed_reflectogram(empty_res, geom, tmp_dir / "signed.png")
            p2 = plot_differential_reflectogram(empty_res, geom, tmp_dir / "diff.png")
            self.assertTrue(p1.is_file() and p2.is_file())

        with self.assertRaisesRegex(ValueError, "empty or mismatched"):
            fuse_bidirectional_scans(
                {"length_cm": 50.0, "distance_cm": [], "h_delta_envelope": [], "detection_threshold": 0.01},
                {"length_cm": 50.0, "distance_cm": [1.0], "h_delta_envelope": [0.0], "detection_threshold": 0.01},
            )

        dist = np.linspace(0.0, 50.0, 100)
        flat = np.full_like(dist, 0.001)
        det_scan = {
            "length_cm": 50.0,
            "distance_cm": dist,
            "h_delta_envelope": flat,
            "detection_threshold": 0.006,
            "near_end_exclusion_cm": 9.0,
            "far_end_start_cm": 43.2,
            "dsp_status": "anomaly_detected",
            "estimated_location_cm": 22.0,
            "far_end_shadowing_ratio": 0.0,
        }
        det_scan.update(
            inspection_id="bench", source_mode="synthetic", inner_diameter_mm=25.0,
            capture_id="sim_a", pipe_end="A",
        )
        inc_scan = {
            **det_scan, "dsp_status": "inconclusive", "estimated_location_cm": None,
            "capture_id": "sim_b", "pipe_end": "B",
        }
        fused = fuse_bidirectional_scans(det_scan, inc_scan)
        self.assertEqual(fused.fusion_verdict, "single_end_confirmed")
        self.assertIn("End B was inconclusive", fused.summary)




