"""Console entry-point regressions with audio hardware replaced by synthetic capture."""

from dataclasses import replace
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

import app
import probe
from antraphon.audio import AudioDeviceInfo, play_and_record
from antraphon.calibration import load_active_calibration
from antraphon.config import ExcitationConfig, PipeGeometry
from antraphon.excitation import build_playback_schedule, generate_excitation
from antraphon.simulation import SyntheticPipeScenario, make_synthetic_audio_config, synthesize_continuous_recording


def test_console_replays_without_local_audio_and_excludes_synthetic_trials(tmp_path: Path, monkeypatch) -> None:
    assert probe.main(["--runs-dir", str(tmp_path), "synthetic-demo"]) == 0
    monkeypatch.setattr(app, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(app, "list_audio_devices", lambda: [])
    console = AppTest.from_string("import app\napp.main()").run(timeout=20)

    assert not console.exception
    assert any("Use iPhone" in element.label for element in console.get("expander"))
    assert all(button.label != "Record Trial" for button in console.button)
    replay = next(button for button in console.button if button.label == "Replay")
    replay.click().run(timeout=20)

    assert not console.exception
    assert any("Replayed" in message.value for message in console.success)
    assert console.session_state["last_result"].capture.source_mode == "synthetic"
    assert all(button.label != "Record Trial" for button in console.button)


def test_console_can_scan_after_calibrating_on_stereo_channel_one(tmp_path: Path, monkeypatch) -> None:
    device = AudioDeviceInfo(1, "Stereo device", 0, "Test", 2, 1, 48000, False, False)
    config = replace(
        make_synthetic_audio_config(), input_id=1, output_id=1, input_name=device.name,
        output_name=device.name, host_api_name=device.host_api_name, input_channels=2,
    )
    geometry = PipeGeometry(50.0, 25.0, temperature_c=25.0)
    excitation = ExcitationConfig.for_geometry(geometry, f_end_hz=8000.0, repetitions=7)
    sweep = generate_excitation(excitation)
    schedule = build_playback_schedule(sweep)
    baseline = synthesize_continuous_recording(
        sweep, schedule, SyntheticPipeScenario(geometry, noise_std=0.0004, seed=71),
    )

    class StereoDevice:
        def playrec(self, _playback, **_kwargs):
            # Channel zero clips. Channel one carries the baselined pipe response.
            return np.column_stack((np.ones_like(baseline), baseline))

    def negotiate(**kwargs):
        return replace(config, selected_input_channel=kwargs.get("selected_input_channel", 0)), []

    def record(playback, audio, **kwargs):
        return play_and_record(playback, audio, sd_module=StereoDevice(), **kwargs)

    monkeypatch.setattr(app, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(app, "list_audio_devices", lambda: [device])
    monkeypatch.setattr(app, "negotiate_audio_config", negotiate)
    monkeypatch.setattr(app, "play_and_record", record)
    console = AppTest.from_string("import app\napp.main()").run(timeout=20)
    next(button for button in console.button if button.label == "1. Calibrate Empty Pipe").click().run(timeout=20)

    assert not console.exception
    assert load_active_calibration(tmp_path).audio.selected_input_channel == 1
    scan = next(button for button in console.button if button.label == "2. Scan Pipe")
    assert not scan.disabled
    scan.click().run(timeout=20)
    assert not console.exception
    assert console.session_state["last_result"].dsp_status == "no_detectable_anomaly"
