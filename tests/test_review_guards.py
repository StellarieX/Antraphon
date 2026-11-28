"""Checks for guarded excitation and live calibration reuse."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from antraphon.calibration import CalibrationSession, validate_calibration_compatibility
from antraphon.config import ExcitationConfig, PipeGeometry
from antraphon.diagnostics import run_multimodal_diagnostics
from antraphon.report import generate_inspection_report_html
from antraphon.simulation import make_synthetic_audio_config


class ReviewGuardTests(unittest.TestCase):
    def test_wide_pipe_band_is_clamped(self) -> None:
        pipe = PipeGeometry(length_cm=300, inner_diameter_mm=110)
        excitation = ExcitationConfig.for_geometry(pipe, f_end_hz=4800)
        self.assertLessEqual(excitation.f_end_hz, pipe.plane_wave_limit_hz)
        excitation.validate_for_geometry(pipe)
        with self.assertRaisesRegex(ValueError, "limit for this pipe"):
            ExcitationConfig(f_end_hz=4800).validate_for_geometry(pipe)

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
