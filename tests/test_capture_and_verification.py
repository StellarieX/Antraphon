"""Regression tests that exercise capture recovery and the live-trial ledger."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from antraphon.audio import play_and_record
from antraphon.simulation import make_synthetic_audio_config
from antraphon.storage import append_verification_trial, load_verification_log, summarize_verification_trials


class CaptureAndVerificationTests(unittest.TestCase):
    def test_timeout_aborts_closes_and_allows_retry(self) -> None:
        timeline = []
        stream = SimpleNamespace(
            active=True, abort=lambda: timeline.append("abort"), close=lambda: timeline.append("close")
        )
        def playrec(buffer, **kwargs):
            self.assertFalse(kwargs["blocking"])
            timeline.append("play")
            return np.zeros((len(buffer), kwargs["channels"]), dtype=np.float32)

        device = SimpleNamespace(playrec=playrec, get_stream=lambda: stream, get_status=lambda: None)
        playback = np.zeros((100, 1), dtype=np.float32)
        config = make_synthetic_audio_config()
        with patch("antraphon.audio.time.monotonic", side_effect=(0.0, 2.0)):
            with self.assertRaisesRegex(TimeoutError, "timed out"):
                play_and_record(playback, config, sd_module=device, timeout_s=1.0)
        self.assertEqual(timeline, ["play", "abort", "close"])
        stream.active = False
        result = play_and_record(playback, config, sd_module=device)
        self.assertEqual(result.raw_audio.shape, (100, 1))
        self.assertEqual(timeline[-2:], ["play", "close"])

    def test_live_trial_metrics_exclude_legacy_and_preserve_outcomes(self) -> None:
        with TemporaryDirectory() as directory:
            runs = Path(directory)
            append_verification_trial(runs, "legacy", "anomaly_detected", 4.0, None)
            trials = [
                ("s1", "anomaly_detected", 6.0, None, "day 1"),
                ("s2", "anomaly_detected", 5.0, 8.0, "day 1"),
                ("s3", "no_detectable_anomaly", None, 7.0, "day 2"),
                ("s4", "anomaly_suspected", None, 10.0, "day 2"),
                ("s5", "inconclusive", None, None, "day 2"),
            ]
            for scan_id, status, predicted, actual, session in trials:
                append_verification_trial(
                    runs, scan_id, status, predicted, actual, mode="live", experiment_session=session,
                )
            with self.assertRaisesRegex(ValueError, "already has"):
                append_verification_trial(runs, "s1", "anomaly_detected", 6.0, None)
            stats = summarize_verification_trials(load_verification_log(runs))
            self.assertEqual(stats["live_trials"], 5)
            self.assertEqual(stats["sessions"], 2)
            self.assertEqual(stats["false_positives"], 1)
            self.assertEqual(stats["missed_blockages"], 1)
            self.assertEqual(stats["inconclusive"], 1)
            self.assertEqual(stats["suspected"], 1)
            self.assertEqual(stats["localized_trials"], 1)
            self.assertEqual(stats["mean_absolute_error_cm"], 3.0)

    def test_unreadable_trial_log_is_preserved_if_backup_fails(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "verification_log.json"
            path.write_text("{", encoding="utf-8")
            original_open = Path.open

            def open_without_backup(file_path, *args, **kwargs):
                if file_path.name.startswith("verification_log.corrupt."):
                    raise OSError("Backup is unavailable")
                return original_open(file_path, *args, **kwargs)

            with patch.object(Path, "open", open_without_backup):
                with self.assertRaisesRegex(OSError, "Backup is unavailable"):
                    append_verification_trial(path.parent, "scan", "inconclusive", None, None)
            self.assertEqual(path.read_text(encoding="utf-8"), "{")
