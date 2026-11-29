"""Checks for guarded excitation, fusion safety, temperature resampling, AI consistency, and persistence."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import threading
import time
import unittest
import urllib.request
import zipfile

import numpy as np

from antraphon.audio import play_and_record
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
        failed_scan = {**clear_scan, "dsp_status": "inconclusive"}
        fused_fail = fuse_bidirectional_scans(failed_scan, clear_scan)
        self.assertEqual(fused_fail.fusion_verdict, "inconclusive")
        self.assertIn("End A", fused_fail.summary)

        suspected_scan = {
            **clear_scan,
            "dsp_status": "anomaly_suspected",
            "occlusion_severity": "Near-End Echo in Dead Zone (~6.1 cm)",
        }
        fused_susp = fuse_bidirectional_scans(suspected_scan, clear_scan)
        self.assertEqual(fused_susp.fusion_verdict, "far_end_advisory")
        self.assertIn("Near-End Echo", fused_susp.summary)

        fused_clear = fuse_bidirectional_scans(clear_scan, clear_scan)
        self.assertEqual(fused_clear.fusion_verdict, "clear_both_ends")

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

    def test_ai_consistency_guard_rejects_contradictory_and_leak_claims(self) -> None:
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
            self.assertIn("contradicted", (rep.api_error or "").lower())

            leak_claim = (
                '{"summary": "Confirmed leak detected at 20.2 cm.", '
                '"observations": ["Peak at 20.2 cm"], "possible_explanations": ["Active water leak"], '
                '"limitations": ["None"], "recommended_next_test": "Patch pipe"}'
            )
            rep_leak = run_multimodal_diagnostics(
                packet=packet, image_paths=[img], opt_in_external_upload=True,
                provider_caller=lambda _p, _imgs: leak_claim,
            )
            self.assertEqual(rep_leak.source, "offline_deterministic_fallback")
            self.assertIn("leak", (rep_leak.api_error or "").lower())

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


