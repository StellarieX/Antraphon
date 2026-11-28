"""Automated tests for audio negotiation, two-level self-test, calibration manifests, replay, and AI fallback."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from antraphon.audio import (
    CaptureResult,
    negotiate_audio_config,
    play_and_record,
    run_two_level_selftest,
)
from antraphon.calibration import (
    attach_cap_calibration,
    build_open_calibration,
    load_active_calibration,
    validate_calibration_compatibility,
)
from antraphon.config import AudioDeviceConfig, DetectionConfig, ExcitationConfig, PipeGeometry
from antraphon.detection import analyze_scan
from antraphon.diagnostics import (
    run_multimodal_diagnostics,
    validate_model_json_response,
)
from antraphon.dsp import fractional_shift, process_sweep_segments
from antraphon.excitation import segment_continuous_recording
from antraphon.plots import generate_all_scan_plots
from antraphon.simulation import make_synthetic_audio_config, synthesize_open_cap_scan_suite
from antraphon.storage import export_scan_bundle_zip, replay_saved_scan, save_scan_artifacts


class _FakeWasapiSettings:
    def __init__(self, exclusive: bool = False) -> None:
        self.exclusive = exclusive


class _FakeSoundDevice:
    """Mock sounddevice module testing WASAPI negotiation, stereo mic arrays, and duplex fallback."""

    WasapiSettings = _FakeWasapiSettings

    def __init__(
        self,
        reject_mono_in: bool = False,
        reject_mono_out: bool = False,
        reject_48k: bool = False,
        fail_exclusive_playrec: bool = False,
    ) -> None:
        self.reject_mono_in = reject_mono_in
        self.reject_mono_out = reject_mono_out
        self.reject_48k = reject_48k
        self.fail_exclusive_playrec = fail_exclusive_playrec
        self.playrec_calls: list[dict[str, Any]] = []

    def query_hostapis(self) -> list[dict[str, Any]]:
        return [{"name": "MME"}, {"name": "Windows WASAPI"}]

    def query_devices(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "Mic Array (Realtek)",
                "hostapi": 1,
                "max_input_channels": 2,
                "max_output_channels": 0,
                "default_samplerate": 48000.0,
            },
            {
                "name": "Speakers (Realtek)",
                "hostapi": 1,
                "max_input_channels": 0,
                "max_output_channels": 2,
                "default_samplerate": 48000.0,
            },
        ]

    def check_input_settings(self, **kwargs: Any) -> None:
        if self.reject_48k and kwargs["samplerate"] == 48000:
            raise ValueError("48 kHz unsupported on input")
        if self.reject_mono_in and kwargs["channels"] == 1:
            raise ValueError("Mic array requires 2 channels")

    def check_output_settings(self, **kwargs: Any) -> None:
        if self.reject_48k and kwargs["samplerate"] == 48000:
            raise ValueError("48 kHz unsupported on output")
        if self.reject_mono_out and kwargs["channels"] == 1:
            raise ValueError("Stereo output required")

    def playrec(self, data: np.ndarray, **kwargs: Any) -> np.ndarray:
        self.playrec_calls.append({"shape": data.shape, **kwargs})
        extra = kwargs.get("extra_settings")
        if self.fail_exclusive_playrec and extra is not None and getattr(extra, "exclusive", False):
            raise RuntimeError("WASAPI exclusive duplex stream busy")
        return np.zeros((data.shape[0], kwargs["channels"]), dtype=np.float32)

    def get_status(self) -> None:
        return None


def test_mocked_mic_array_stereo_negotiation_and_duplex_fallback() -> None:
    """Verify output shape, input channel negotiation, rate fallback, and duplex-open recovery."""
    fake_sd = _FakeSoundDevice(
        reject_mono_in=True,
        reject_mono_out=True,
        reject_48k=True,
        fail_exclusive_playrec=True,
    )
    cfg, warnings = negotiate_audio_config(
        input_id=0,
        output_id=1,
        preferred_rates=(48000, 44100),
        prefer_exclusive=True,
        selected_input_channel=1,
        selected_output_channel=0,
        sd_module=fake_sd,
    )
    assert cfg.sample_rate_hz == 44100
    assert cfg.input_channels == 2
    assert cfg.output_channels == 2
    assert cfg.selected_input_channel == 1
    assert cfg.audio_mode == "wasapi_exclusive"
    assert any("without downmixing" in w for w in warnings)

    playback_2d = np.zeros((1024, cfg.output_channels), dtype=np.float32)
    playback_2d[:, cfg.selected_output_channel] = 0.1
    cap = play_and_record(playback_2d, cfg, sd_module=fake_sd)
    assert cap.raw_audio.shape == (1024, 2)
    assert "duplex_fallback_from_wasapi_exclusive" in cap.status_flags
    assert len(fake_sd.playrec_calls) == 2


def test_two_level_selftest_linear_compressed_and_clipped() -> None:
    """Verify two-level (+6 dB) self-test for linear pass, compression warning, and clipping failure."""
    audio_cfg = make_synthetic_audio_config(48000)
    exc = ExcitationConfig(method="ess", sample_rate_hz=48000, f_start_hz=1000.0, f_end_hz=6000.0, duration_s=0.4, repetitions=1)

    def _sim_capture(mode: str):
        def _runner(pb: np.ndarray, cfg: AudioDeviceConfig) -> CaptureResult:
            mono_tx = pb[:, 0].astype(np.float64)
            delayed = 0.7 * fractional_shift(mono_tx, 480.0)
            if mode == "compressed":
                # Heavy soft compression causes < 6 dB step
                rx = 0.08 * np.tanh(delayed / 0.08)
            elif mode == "clipped":
                rx = np.clip(delayed * 8.0, -1.0, 1.0)
            else:
                rx = delayed
            return CaptureResult(
                raw_audio=rx[:, None].astype(np.float32),
                selected_mono=rx,
                sample_rate_hz=cfg.sample_rate_hz,
                audio_config=cfg,
                peak_abs=float(np.max(np.abs(rx))),
                rms=float(np.sqrt(np.mean(rx**2))),
                clipping_fraction=float(np.mean(np.abs(rx) >= 0.99)),
                is_silent=False,
                is_clipped=bool(np.mean(np.abs(rx) >= 0.99) > 0.001),
            )
        return _runner

    rep_linear = run_two_level_selftest(audio_cfg, exc, capture_fn=_sim_capture("linear"))
    assert rep_linear.passed and rep_linear.status == "pass"
    assert rep_linear.measured_direct_step_db == pytest.approx(6.0, abs=0.25)

    rep_comp = run_two_level_selftest(audio_cfg, exc, capture_fn=_sim_capture("compressed"))
    assert rep_comp.status == "warning"
    assert any("does not uniquely prove agc or aec" in w.lower() for w in rep_comp.warnings)

    rep_clip = run_two_level_selftest(audio_cfg, exc, capture_fn=_sim_capture("clipped"))
    assert not rep_clip.passed and rep_clip.status == "fail"


def test_calibration_manifest_roundtrip_invalidation_and_cap_guard(tmp_path: Path) -> None:
    """Verify atomic manifest round-trip, corruption handling, invalidation, and cap compatibility guard."""
    runs_dir = tmp_path / "runs"
    geom = PipeGeometry(length_cm=120.0, inner_diameter_mm=25.0, standoff_cm=10.0, temperature_c=20.0)
    exc = ExcitationConfig(method="ess", sample_rate_hz=48000, f_start_hz=1000.0, f_end_hz=6000.0, duration_s=0.4, repetitions=5)
    audio_cfg = make_synthetic_audio_config(48000)
    det_cfg = DetectionConfig()

    sweep, sched, y_open, y_cap, _ = synthesize_open_cap_scan_suite(
        geometry=geom, excitation=exc, obstruction_cm=50.0, noise_std=0.001, seed=701
    )
    session, _ = build_open_calibration(
        raw_audio=y_open[:, None].astype(np.float32),
        selected_mono=y_open,
        schedule=sched,
        sweep=sweep,
        audio_cfg=audio_cfg,
        geometry=geom,
        det_cfg=det_cfg,
        runs_dir=runs_dir,
        mode="synthetic",
        activate=True,
    )
    assert session.valid

    # Fresh reload across separate Python process
    code = (
        "from pathlib import Path; "
        "from antraphon.calibration import load_active_calibration; "
        f"s = load_active_calibration(Path({str(runs_dir)!r})); "
        "print(s.calibration_id)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == session.calibration_id

    # Calibration invalidation on geometry, chirp, and audio changes
    ok_same, _ = validate_calibration_compatibility(session, audio_cfg=audio_cfg, geometry=geom, excitation=exc)
    assert ok_same

    bad_geom = PipeGeometry(length_cm=130.0, inner_diameter_mm=25.0, standoff_cm=10.0)
    ok_g, reasons_g = validate_calibration_compatibility(session, geometry=bad_geom)
    assert not ok_g and any("length" in r.lower() for r in reasons_g)

    bad_exc = ExcitationConfig(method="ess", sample_rate_hz=48000, f_start_hz=800.0, f_end_hz=3000.0, duration_s=0.4)
    ok_e, reasons_e = validate_calibration_compatibility(session, excitation=bad_exc)
    assert not ok_e and any("band" in r.lower() for r in reasons_e)

    # Cap calibration refuses to attach with mismatched channel / waveform
    wrong_audio = AudioDeviceConfig(**(audio_cfg.to_dict() | {"selected_input_channel": 1}))
    with pytest.raises(ValueError, match="input channel"):
        attach_cap_calibration(session, y_cap[:, None].astype(np.float32), y_cap, sched, sweep, wrong_audio, det_cfg, runs_dir)

    # Failed open calibration does NOT overwrite valid active manifest
    failed_session, _ = build_open_calibration(
        raw_audio=np.zeros((len(y_open), 1), dtype=np.float32),
        selected_mono=np.zeros_like(y_open),
        schedule=sched,
        sweep=sweep,
        audio_cfg=audio_cfg,
        geometry=geom,
        det_cfg=det_cfg,
        runs_dir=runs_dir,
        mode="synthetic",
        is_silent=True,
        activate=True,
    )
    assert not failed_session.valid
    still_active = load_active_calibration(runs_dir)
    assert still_active.calibration_id == session.calibration_id

    # Corrupted manifest raises explicit ValueError
    (runs_dir / "active_calibration.json").write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupted"):
        load_active_calibration(runs_dir)


def test_replay_uses_own_metadata_and_export_zip(tmp_path: Path) -> None:
    """Verify replay loads its own saved metadata independently and ZIP export bundles all artifacts."""
    runs_dir = tmp_path / "runs"
    geom = PipeGeometry(length_cm=120.0, inner_diameter_mm=25.0, standoff_cm=0.0, temperature_c=20.0)
    exc = ExcitationConfig(method="ess", sample_rate_hz=48000, f_start_hz=1000.0, f_end_hz=6000.0, duration_s=0.4, repetitions=5)
    audio_cfg = make_synthetic_audio_config(48000)
    det_cfg = DetectionConfig()

    sweep, sched, y_open, y_cap, y_scan = synthesize_open_cap_scan_suite(
        geometry=geom, excitation=exc, obstruction_cm=52.0, noise_std=0.001, seed=801
    )
    session, _ = build_open_calibration(
        y_open[:, None].astype(np.float32), y_open, sched, sweep, audio_cfg, geom, det_cfg, runs_dir, mode="synthetic", activate=False
    )
    session, _ = attach_cap_calibration(
        session, y_cap[:, None].astype(np.float32), y_cap, sched, sweep, audio_cfg, det_cfg, runs_dir, activate=False
    )
    assert session.h_base is not None and session.baseline_mad is not None
    scan_agg, _ = process_sweep_segments(
        segment_continuous_recording(y_scan, sched), sweep, det_cfg, ref_ir=session.h_base, window_post_s=session.window_post_s
    )
    res = analyze_scan(
        scan_id="scan_save_test",
        mode="synthetic",
        scan_agg=scan_agg,
        h_base=session.h_base,
        baseline_mad=session.baseline_mad,
        geometry=geom,
        excitation=exc,
        det_cfg=det_cfg,
        t_cap_s=session.cap.t_cap_s if session.cap else None,
        cap_reference_valid=bool(session.cap and session.cap.cap_valid),
    )
    scan_dir = runs_dir / "scans" / res.scan_id
    plots = generate_all_scan_plots(res, geom, exc, scan_dir)
    save_scan_artifacts(runs_dir, res, session, y_scan[:, None].astype(np.float32), plot_paths=plots)

    # Replay WITHOUT any active_calibration.json present
    assert not (runs_dir / "active_calibration.json").exists()
    replayed, _, _ = replay_saved_scan(scan_dir / "raw.wav", runs_dir=runs_dir)
    assert replayed.mode == "replay"
    assert replayed.dsp_status == "anomaly_detected"
    assert replayed.estimated_location_cm == pytest.approx(res.estimated_location_cm, abs=0.5)

    zip_path = export_scan_bundle_zip(scan_dir)
    assert zip_path.is_file() and zip_path.stat().st_size > 10_000


def test_multimodal_api_failure_and_malformed_json_fallback(tmp_path: Path) -> None:
    """Verify API exceptions and malformed responses fall back cleanly without overriding DSP outputs."""
    dummy_png = tmp_path / "sheet.png"
    dummy_png.write_bytes(b"\x89PNG\r\n\x1a\n")
    packet = {
        "scan_id": "test_scan",
        "mode": "synthetic",
        "dsp_status": "anomaly_detected",
        "estimated_location_cm": 48.2,
        "nominal_resolution_cm": 3.4,
        "repeatability_spread_cm": 0.4,
        "cap_reference_valid": True,
        "quality_metrics": {"kept_sweeps": 5, "total_sweeps": 5, "direct_cancellation_db": 26.0, "direct_snr_db": 45.0},
        "candidate_peaks": [],
        "warnings": [],
        "validated_fault_classes": [],
    }

    # 1. Opt-out returns deterministic offline report
    rep_off = run_multimodal_diagnostics(packet, [dummy_png], opt_in_external_upload=False)
    assert rep_off.source == "offline_deterministic_fallback"
    assert rep_off.authoritative_dsp_status == "anomaly_detected"
    assert rep_off.authoritative_location_cm == 48.2

    # 2. Provider raises network error -> graceful fallback
    def _boom(_prompt: str, _imgs: list[Path]) -> str:
        raise TimeoutError("simulated API timeout")

    rep_err = run_multimodal_diagnostics(packet, [dummy_png], opt_in_external_upload=True, provider_caller=_boom)
    assert rep_err.source == "offline_deterministic_fallback"
    assert rep_err.api_error is not None and "timeout" in rep_err.api_error.lower()

    # 3. Malformed / missing-field JSON -> graceful fallback
    rep_bad_json = run_multimodal_diagnostics(
        packet, [dummy_png], opt_in_external_upload=True, provider_caller=lambda _p, _i: '{"summary": "incomplete"}'
    )
    assert rep_bad_json.source == "offline_deterministic_fallback"
    assert rep_bad_json.api_error is not None

    # 4. Valid JSON -> parsed cleanly, authoritative DSP fields preserved
    good_json = json.dumps(
        {
            "summary": "Repeatable reflection aligns with differential envelope peak near 48.2 cm.",
            "observations": ["Envelope peak exceeds threshold near 48.2 cm."],
            "possible_explanations": ["Possible obstruction or impedance discontinuity."],
            "limitations": ["Single synthetic test case."],
            "recommended_next_test": "Move stopper to verify peak tracking.",
        }
    )
    rep_ok = run_multimodal_diagnostics(
        packet, [dummy_png], opt_in_external_upload=True, provider_caller=lambda _p, _i: good_json
    )
    assert rep_ok.source == "multimodal_api"
    assert rep_ok.authoritative_dsp_status == "anomaly_detected"
    assert rep_ok.authoritative_location_cm == 48.2
    assert validate_model_json_response(good_json)["summary"].startswith("Repeatable")
