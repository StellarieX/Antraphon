"""Regression tests for temperature alignment and baseline-free screening."""

from dataclasses import replace
import unittest

import numpy as np

from antraphon.config import DetectionConfig, ExcitationConfig, PipeGeometry
from antraphon.detection import analyze_scan
from antraphon.dsp import process_sweep_segments
from antraphon.excitation import segment_continuous_recording
from antraphon.installed import screen_straight_pipe
from antraphon.simulation import (
    SyntheticEcho,
    SyntheticPipeScenario,
    synthesize_continuous_recording,
    synthesize_open_cap_scan_suite,
)


class TemperatureAndInstalledTests(unittest.TestCase):
    def test_temperature_change_reduces_residual_at_unchanged_joints(self) -> None:
        reference = PipeGeometry(length_cm=300, inner_diameter_mm=25, temperature_c=20)
        warmed = replace(reference, temperature_c=21.5)
        exc = ExcitationConfig.for_geometry(reference)
        cfg = DetectionConfig.for_geometry(reference)
        sweep, schedule, *_ = synthesize_open_cap_scan_suite(reference, exc, obstruction_cm=None)
        joints = [SyntheticEcho(90, 0.16), SyntheticEcho(220, 0.14)]
        baseline = synthesize_continuous_recording(
            sweep, schedule, SyntheticPipeScenario(geometry=reference, obstructions=joints, noise_std=0.0001),
        )
        scan = synthesize_continuous_recording(
            sweep, schedule, SyntheticPipeScenario(geometry=warmed, obstructions=joints, noise_std=0.0001),
        )
        base, _ = process_sweep_segments(
            segment_continuous_recording(baseline, schedule), sweep, cfg, window_post_s=0.03,
        )
        captured, _ = process_sweep_segments(
            segment_continuous_recording(scan, schedule), sweep, cfg,
            ref_ir=base.h_median, window_post_s=0.03,
        )
        args = ("joints", "synthetic", captured, base.h_median, base.mad, reference, exc, cfg)
        uncorrected = analyze_scan(*args)
        corrected = analyze_scan(*args, scan_temperature_c=21.5)
        for location in (90, 220):
            region = np.abs(corrected.distance_cm - location) <= 4
            raw_residual = np.linalg.norm(uncorrected.h_delta[region])
            self.assertLess(np.linalg.norm(corrected.h_delta[region]), raw_residual * 0.75)
        self.assertEqual(corrected.quality_metrics["scan_temperature_c"], 21.5)
        with self.assertRaisesRegex(ValueError, "temperature changed"):
            analyze_scan("joints", "live", *args[2:], scan_temperature_c=22.0)

    def test_installed_screen_separates_interior_echo_from_termination(self) -> None:
        geometry = PipeGeometry(length_cm=120, inner_diameter_mm=25, temperature_c=20)
        exc = ExcitationConfig.for_geometry(geometry)
        cfg = DetectionConfig.for_geometry(geometry)
        sweep, schedule, empty, _, blocked = synthesize_open_cap_scan_suite(
            geometry, exc, obstruction_cm=55, obstruction_amplitude=0.25, noise_std=0.0005,
        )
        def response(raw):
            return process_sweep_segments(
                segment_continuous_recording(raw, schedule), sweep, cfg, window_post_s=0.02,
            )[0]

        clean = screen_straight_pipe(response(empty), geometry, exc, cfg)
        self.assertTrue(clean["expected_end_echo_seen"])
        self.assertEqual(clean["status"], "no_repeatable_internal_echo")
        self.assertEqual(clean["echo_distances_cm"], [])
        obstructed = screen_straight_pipe(response(blocked), geometry, exc, cfg)
        self.assertEqual(obstructed["status"], "unexplained_echo")
        self.assertTrue(any(abs(distance - 55) < 5 for distance in obstructed["echo_distances_cm"]))
        failed = screen_straight_pipe(response(blocked), geometry, exc, cfg, capture_clipped=True)
        self.assertEqual(failed["status"], "inconclusive")
        self.assertEqual(failed["echo_distances_cm"], [])
