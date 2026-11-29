"""Native PortAudio/sounddevice discovery, duplex negotiation, WAV I/O, and audio self-test."""

from __future__ import annotations

import math
import platform
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from scipy.io import wavfile

from antraphon.config import AudioDeviceConfig, ExcitationConfig
from antraphon.dsp import deconvolve_sweep
from antraphon.excitation import build_playback_schedule, generate_excitation


@dataclass
class AudioDeviceInfo:
    """Normalized audio device description from PortAudio."""

    device_id: int
    name: str
    host_api_index: int
    host_api_name: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float
    is_wasapi: bool
    is_bluetooth_likely: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CaptureResult:
    """Raw multi-channel capture result with stream diagnostics."""

    raw_audio: np.ndarray  # float32 (N_samples, input_channels)
    selected_mono: np.ndarray  # float64 (N_samples,)
    sample_rate_hz: int
    audio_config: AudioDeviceConfig
    status_flags: list[str] = field(default_factory=list)
    peak_abs: float = 0.0
    rms: float = 0.0
    clipping_fraction: float = 0.0
    is_silent: bool = False
    is_clipped: bool = False


@dataclass
class SelfTestReport:
    """Two-level (+6 dB) audio integrity self-test result."""

    passed: bool
    status: str  # "pass" | "warning" | "fail"
    low_level_dbfs: float
    high_level_dbfs: float
    expected_step_db: float
    measured_direct_step_db: float | None
    measured_passband_step_db: float | None
    step_deviation_db: float | None
    low_peak_abs: float
    high_peak_abs: float
    low_clipped: bool
    high_clipped: bool
    low_silent: bool
    high_silent: bool
    stream_flags: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _get_sounddevice(sd_module: Any = None) -> Any:
    if sd_module is not None:
        return sd_module
    import sounddevice as sd

    return sd


def _is_bluetooth_name(name: str) -> bool:
    lower = name.lower()
    tokens = ("bluetooth", "airpods", "hands-free", "headset", "buds", "bthhfenum", "a2dp")
    return any(tok in lower for tok in tokens)


def list_audio_devices(sd_module: Any = None) -> list[AudioDeviceInfo]:
    """Enumerate available audio devices, annotating WASAPI and Bluetooth heuristics."""
    sd = _get_sounddevice(sd_module)
    hostapis = list(sd.query_hostapis())
    devices = list(sd.query_devices())
    results: list[AudioDeviceInfo] = []
    for idx, dev in enumerate(devices):
        ha_idx = int(dev.get("hostapi", 0))
        ha_name = (
            str(hostapis[ha_idx]["name"])
            if 0 <= ha_idx < len(hostapis)
            else f"hostapi-{ha_idx}"
        )
        name = str(dev.get("name", f"device-{idx}"))
        results.append(
            AudioDeviceInfo(
                device_id=idx,
                name=name,
                host_api_index=ha_idx,
                host_api_name=ha_name,
                max_input_channels=int(dev.get("max_input_channels", 0)),
                max_output_channels=int(dev.get("max_output_channels", 0)),
                default_samplerate=float(dev.get("default_samplerate", 48000.0)),
                is_wasapi="wasapi" in ha_name.lower(),
                is_bluetooth_likely=_is_bluetooth_name(name),
            )
        )
    return results


def recommend_default_devices(
    devices: Sequence[AudioDeviceInfo],
) -> tuple[AudioDeviceInfo | None, AudioDeviceInfo | None]:
    """Pick preferred non-Bluetooth built-in input/output pair on the same WASAPI/native host API."""
    inputs = [d for d in devices if d.max_input_channels > 0]
    outputs = [d for d in devices if d.max_output_channels > 0]
    if not inputs or not outputs:
        return None, None

    def _is_remote_or_virtual(name: str) -> bool:
        low = name.lower()
        return any(tok in low for tok in ("iphone", "ipad", "continuity", "virtual", "blackhole", "aggregate", "multi-output"))

    def _is_builtin(name: str) -> bool:
        low = name.lower()
        return any(tok in low for tok in ("macbook", "built-in", "internal", "realtek", "speaker", "microphone array"))

    def _score_pair(inp: AudioDeviceInfo, out: AudioDeviceInfo) -> tuple[int, int, int, int, int, int]:
        same_api = 1 if inp.host_api_index == out.host_api_index else 0
        wasapi = 1 if (inp.is_wasapi and out.is_wasapi) else 0
        non_bt = 1 if (not inp.is_bluetooth_likely and not out.is_bluetooth_likely) else 0
        local_hw = 1 if (not _is_remote_or_virtual(inp.name) and not _is_remote_or_virtual(out.name)) else 0
        builtin = (1 if _is_builtin(inp.name) else 0) + (1 if _is_builtin(out.name) else 0)
        same_rate = 1 if int(round(inp.default_samplerate)) == int(round(out.default_samplerate)) else 0
        return (non_bt, local_hw, wasapi, same_api, builtin, same_rate)

    best_pair = max(
        ((inp, out) for inp in inputs for out in outputs),
        key=lambda pair: _score_pair(pair[0], pair[1]),
    )
    return best_pair


def _make_wasapi_extra(sd: Any, exclusive: bool, is_wasapi: bool) -> Any:
    if not (exclusive and is_wasapi):
        return None
    wasapi_cls = getattr(sd, "WasapiSettings", None)
    if wasapi_cls is None:
        return None
    try:
        return wasapi_cls(exclusive=True)
    except Exception:
        return None


def negotiate_audio_config(
    input_id: int | None = None,
    output_id: int | None = None,
    preferred_rates: Sequence[int] = (48000, 44100),
    prefer_exclusive: bool = False,
    preferred_input_channels: int = 1,
    preferred_output_channels: int = 1,
    selected_input_channel: int = 0,
    selected_output_channel: int = 0,
    sd_module: Any = None,
) -> tuple[AudioDeviceConfig, list[str]]:
    """Explicitly negotiate common sample rate, channel counts, and mode with PortAudio.

    Calls ``sd.check_input_settings`` and ``sd.check_output_settings`` with actual device
    IDs, channel counts, sample rate, and per-direction extra settings. Falls back cleanly
    across channel counts (e.g. stereo mic array when mono is rejected) and rates.
    """
    sd = _get_sounddevice(sd_module)
    devices = list_audio_devices(sd)
    if not devices:
        raise RuntimeError("No audio devices detected by PortAudio.")

    by_id = {d.device_id: d for d in devices}
    if input_id is None or output_id is None:
        rec_in, rec_out = recommend_default_devices(devices)
        if input_id is None:
            if rec_in is None:
                raise RuntimeError("No audio input device available.")
            input_id = rec_in.device_id
        if output_id is None:
            if rec_out is None:
                raise RuntimeError("No audio output device available.")
            output_id = rec_out.device_id

    if input_id not in by_id or output_id not in by_id:
        raise ValueError(f"Invalid audio device IDs: input={input_id}, output={output_id}.")

    in_dev = by_id[input_id]
    out_dev = by_id[output_id]
    if in_dev.max_input_channels < 1:
        raise ValueError(f"Device {input_id} ({in_dev.name}) has no input channels.")
    if out_dev.max_output_channels < 1:
        raise ValueError(f"Device {output_id} ({out_dev.name}) has no output channels.")

    warnings: list[str] = []
    if in_dev.host_api_index != out_dev.host_api_index:
        warnings.append(
            f"Input ({in_dev.host_api_name}) and output ({out_dev.host_api_name}) use different "
            "host APIs; full-duplex clock sync and latency may be unstable."
        )
    if in_dev.is_bluetooth_likely or out_dev.is_bluetooth_likely:
        warnings.append(
            "Bluetooth audio device detected; avoid Bluetooth due to codec latency and voice DSP."
        )
    if platform.system() == "Windows" and not (in_dev.is_wasapi and out_dev.is_wasapi):
        warnings.append(
            "Non-WASAPI host API selected on Windows; prefer matching Windows WASAPI devices."
        )

    candidate_rates: list[int] = []
    for r in list(preferred_rates) + [
        int(round(in_dev.default_samplerate)),
        int(round(out_dev.default_samplerate)),
    ]:
        if r >= 8000 and r not in candidate_rates:
            candidate_rates.append(r)

    in_chan_candidates = [
        c
        for c in (preferred_input_channels, 1, 2, in_dev.max_input_channels)
        if 1 <= c <= in_dev.max_input_channels
    ]
    in_chan_candidates = list(dict.fromkeys(in_chan_candidates))

    out_chan_candidates = [
        c
        for c in (preferred_output_channels, 1, 2, out_dev.max_output_channels)
        if 1 <= c <= out_dev.max_output_channels
    ]
    out_chan_candidates = list(dict.fromkeys(out_chan_candidates))

    both_wasapi = in_dev.is_wasapi and out_dev.is_wasapi
    mode_order = [True, False] if (prefer_exclusive and both_wasapi) else [False]

    errors: list[str] = []
    for exclusive in mode_order:
        in_extra = _make_wasapi_extra(sd, exclusive=exclusive, is_wasapi=in_dev.is_wasapi)
        out_extra = _make_wasapi_extra(sd, exclusive=exclusive, is_wasapi=out_dev.is_wasapi)
        for rate in candidate_rates:
            valid_in_ch: int | None = None
            for in_ch in in_chan_candidates:
                try:
                    kwargs: dict[str, Any] = {
                        "device": input_id,
                        "channels": in_ch,
                        "dtype": "float32",
                        "samplerate": rate,
                    }
                    if in_extra is not None:
                        kwargs["extra_settings"] = in_extra
                    sd.check_input_settings(**kwargs)
                    valid_in_ch = in_ch
                    break
                except Exception as exc:
                    errors.append(f"in(id={input_id},ch={in_ch},fs={rate},excl={exclusive}): {exc}")

            if valid_in_ch is None:
                continue

            valid_out_ch: int | None = None
            for out_ch in out_chan_candidates:
                try:
                    kwargs = {
                        "device": output_id,
                        "channels": out_ch,
                        "dtype": "float32",
                        "samplerate": rate,
                    }
                    if out_extra is not None:
                        kwargs["extra_settings"] = out_extra
                    sd.check_output_settings(**kwargs)
                    valid_out_ch = out_ch
                    break
                except Exception as exc:
                    errors.append(
                        f"out(id={output_id},ch={out_ch},fs={rate},excl={exclusive}): {exc}"
                    )

            if valid_out_ch is not None:
                sel_in = min(max(0, selected_input_channel), valid_in_ch - 1)
                sel_out = min(max(0, selected_output_channel), valid_out_ch - 1)
                if valid_in_ch > 1:
                    warnings.append(
                        f"Capturing {valid_in_ch} input channels; preserving raw multichannel WAV "
                        f"and analyzing channel {sel_in} without downmixing."
                    )
                mode_label = "wasapi_exclusive" if (exclusive and both_wasapi) else "shared"
                cfg = AudioDeviceConfig(
                    input_id=input_id,
                    output_id=output_id,
                    input_name=in_dev.name,
                    output_name=out_dev.name,
                    host_api_name=in_dev.host_api_name,
                    sample_rate_hz=rate,
                    input_channels=valid_in_ch,
                    output_channels=valid_out_ch,
                    selected_input_channel=sel_in,
                    selected_output_channel=sel_out,
                    audio_mode=mode_label,
                    dtype="float32",
                )
                return cfg, warnings

    detail = "; ".join(errors[:6])
    raise RuntimeError(
        f"Could not negotiate compatible input/output audio settings for devices "
        f"({input_id}, {output_id}). Details: {detail}"
    )


def select_stable_input_channel(raw_audio_2d: np.ndarray) -> int:
    """Select the single most energetic non-clipped channel during calibration."""
    arr = np.asarray(raw_audio_2d, dtype=np.float64)
    if arr.ndim == 1 or arr.shape[1] == 1:
        return 0
    best_ch = 0
    best_score = -1.0
    for ch in range(arr.shape[1]):
        col = arr[:, ch]
        clip_frac = float(np.mean(np.abs(col) >= 0.99))
        rms = float(np.sqrt(np.mean(col**2)))
        score = rms * (0.1 if clip_frac > 0.001 else 1.0)
        if score > best_score:
            best_score = score
            best_ch = ch
    return best_ch


def _compute_capture_stats(
    raw_2d: np.ndarray,
    audio_cfg: AudioDeviceConfig,
    status_flags: list[str],
    clip_threshold: float = 0.99,
) -> CaptureResult:
    raw_f32 = np.asarray(raw_2d, dtype=np.float32)
    if raw_f32.ndim == 1:
        raw_f32 = raw_f32[:, None]
    sel_ch = min(max(0, audio_cfg.selected_input_channel), raw_f32.shape[1] - 1)
    mono = raw_f32[:, sel_ch].astype(np.float64)
    peak_abs = float(np.max(np.abs(mono))) if len(mono) else 0.0
    rms = float(np.sqrt(np.mean(mono**2))) if len(mono) else 0.0
    clipping_fraction = float(np.mean(np.abs(mono) >= clip_threshold)) if len(mono) else 0.0
    is_silent = peak_abs < 1e-4 or rms < 1e-5
    is_clipped = clipping_fraction > 0.001 or peak_abs >= 0.999
    return CaptureResult(
        raw_audio=raw_f32,
        selected_mono=mono,
        sample_rate_hz=audio_cfg.sample_rate_hz,
        audio_config=audio_cfg,
        status_flags=status_flags,
        peak_abs=peak_abs,
        rms=rms,
        clipping_fraction=clipping_fraction,
        is_silent=is_silent,
        is_clipped=is_clipped,
    )


_CAPTURE_LOCK = threading.Lock()


class _CaptureBusyError(RuntimeError):
    pass


def play_and_record(
    playback_2d: np.ndarray,
    audio_cfg: AudioDeviceConfig,
    sd_module: Any = None,
    retry_fallback_on_duplex_error: bool = True,
    timeout_s: float | None = None,
) -> CaptureResult:
    """Execute simultaneous full-duplex playback and recording via sounddevice.

    Bound the wait for stream completion after the device opens. A timed-out
    capture is discarded and requires a fresh retry. A duplex-open failure can
    retry once in shared mode with a compatible configuration.
    """
    sd = _get_sounddevice(sd_module)
    pb = np.asarray(playback_2d, dtype=np.float32)
    if pb.ndim == 1:
        pb = pb[:, None]
    if pb.ndim != 2 or not len(pb):
        raise ValueError("Playback must contain at least one frame.")
    if pb.shape[1] != audio_cfg.output_channels:
        raise ValueError(
            f"playback_2d has {pb.shape[1]} channels, expected audio_cfg.output_channels={audio_cfg.output_channels}."
        )
    expected_duration_s = len(pb) / audio_cfg.sample_rate_hz
    effective_timeout_s = max(12.0, expected_duration_s + 10.0) if timeout_s is None else float(timeout_s)
    if not math.isfinite(effective_timeout_s) or effective_timeout_s <= 0:
        raise ValueError("Audio capture timeout must be a positive finite number.")

    def _attempt(cfg: AudioDeviceConfig, play_buf: np.ndarray) -> CaptureResult:
        is_wasapi = "wasapi" in cfg.host_api_name.lower()
        exclusive = cfg.audio_mode == "wasapi_exclusive"
        extra = _make_wasapi_extra(sd, exclusive=exclusive, is_wasapi=is_wasapi)
        get_stream = getattr(sd, "get_stream", None)
        use_stream_polling = callable(get_stream)
        use_timed_wait = callable(getattr(sd, "wait", None)) and callable(getattr(sd, "stop", None))
        kwargs: dict[str, Any] = {
            "samplerate": cfg.sample_rate_hz,
            "channels": cfg.input_channels,
            "device": (cfg.input_id, cfg.output_id),
            "dtype": cfg.dtype,
            "blocking": not (use_stream_polling or use_timed_wait),
        }
        if extra is not None:
            kwargs["extra_settings"] = extra

        if not _CAPTURE_LOCK.acquire(blocking=False):
            raise _CaptureBusyError("Another native audio capture is in progress.")
        try:
            recorded = sd.playrec(play_buf, **kwargs)
            timeout_message = (
                f"Full-duplex audio capture timed out after {effective_timeout_s:.1f} s. "
                "Check the audio device and retry."
            )
            if use_stream_polling:
                stream = get_stream()
                try:
                    deadline = time.monotonic() + effective_timeout_s
                    while stream.active:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            try:
                                stream.abort()
                            finally:
                                raise TimeoutError(timeout_message)
                        time.sleep(min(0.02, remaining))
                finally:
                    stream.close()
            elif use_timed_wait:
                # Compatibility for injected backends without a stream handle.
                wait_errors: list[Exception] = []

                def wait_for_backend() -> None:
                    try:
                        sd.wait()
                    except Exception as error:
                        wait_errors.append(error)

                waiter = threading.Thread(target=wait_for_backend, daemon=True)
                waiter.start()
                waiter.join(timeout=effective_timeout_s)
                if waiter.is_alive():
                    try:
                        sd.stop()
                    finally:
                        raise TimeoutError(timeout_message)
                if wait_errors:
                    raise wait_errors[0]

            get_status = getattr(sd, "get_status", None)
            status = get_status() if callable(get_status) else None
            flags = (
                "input_underflow", "input_overflow", "output_underflow", "output_overflow", "priming_output",
            )
            return _compute_capture_stats(recorded, cfg, [flag for flag in flags if getattr(status, flag, False)])
        finally:
            _CAPTURE_LOCK.release()

    try:
        return _attempt(audio_cfg, pb)
    except (TimeoutError, _CaptureBusyError):
        raise
    except Exception as first_exc:
        if not retry_fallback_on_duplex_error:
            raise RuntimeError(f"Full-duplex stream open/capture failed: {first_exc}") from first_exc

        # Retry once in shared mode with freshly negotiated settings
        try:
            fallback_cfg, _ = negotiate_audio_config(
                input_id=audio_cfg.input_id,
                output_id=audio_cfg.output_id,
                preferred_rates=(audio_cfg.sample_rate_hz, 48000, 44100),
                prefer_exclusive=False,
                preferred_input_channels=audio_cfg.input_channels,
                preferred_output_channels=audio_cfg.output_channels,
                selected_input_channel=audio_cfg.selected_input_channel,
                selected_output_channel=audio_cfg.selected_output_channel,
                sd_module=sd,
            )
            if fallback_cfg.sample_rate_hz != audio_cfg.sample_rate_hz:
                raise RuntimeError(
                    f"Fallback rate ({fallback_cfg.sample_rate_hz} Hz) differs from waveform rate "
                    f"({audio_cfg.sample_rate_hz} Hz); regenerate excitation before capture."
                )
            play_buf = pb
            if fallback_cfg.output_channels != pb.shape[1]:
                play_buf = np.zeros((pb.shape[0], fallback_cfg.output_channels), dtype=np.float32)
                play_buf[:, fallback_cfg.selected_output_channel] = pb[
                    :, audio_cfg.selected_output_channel
                ]
            result = _attempt(fallback_cfg, play_buf)
            result.status_flags.append(f"duplex_fallback_from_{audio_cfg.audio_mode}")
            return result
        except (TimeoutError, _CaptureBusyError):
            raise
        except Exception as second_exc:
            raise RuntimeError(
                f"Full-duplex audio capture failed ({first_exc}); fallback retry also failed ({second_exc})."
            ) from second_exc


def save_wav(path: Path | str, audio: np.ndarray, sample_rate_hz: int) -> Path:
    """Save raw PCM audio as float32 WAV without altering channel layout or scaling."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float32)
    wavfile.write(str(out), int(sample_rate_hz), arr)
    return out


def load_wav(path: Path | str) -> tuple[np.ndarray, int]:
    """Load WAV as float64 preserving channel dimensions (1-D or 2-D)."""
    fs, data = wavfile.read(str(path))
    arr = np.asarray(data)
    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        scale = float(max(abs(info.min), info.max))
        arr_f64 = arr.astype(np.float64) / scale
    else:
        arr_f64 = arr.astype(np.float64)
    return arr_f64, int(fs)


def _passband_rms(x: np.ndarray, fs: int, f_lo: float, f_hi: float) -> float:
    n = len(x)
    if n < 8:
        return 0.0
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(mask):
        return 0.0
    power = np.sum(np.abs(spec[mask]) ** 2) / (n**2)
    return float(math.sqrt(max(power, 0.0)))


def evaluate_two_level_captures(
    low_capture: CaptureResult,
    high_capture: CaptureResult,
    low_sweep_cfg: ExcitationConfig,
    high_sweep_cfg: ExcitationConfig,
    low_pre_roll_samples: int,
    high_pre_roll_samples: int,
    tolerance_db: float = 1.5,
) -> SelfTestReport:
    """Analyze two-level (+6 dB) ESS captures for clipping, silence, flags, and linearity."""
    expected_step = high_sweep_cfg.amplitude_dbfs - low_sweep_cfg.amplitude_dbfs
    sweep_lo = generate_excitation(low_sweep_cfg)
    sweep_hi = generate_excitation(high_sweep_cfg)

    dec_lo = deconvolve_sweep(
        low_capture.selected_mono,
        sweep=sweep_lo,
        local_pre_roll_samples=low_pre_roll_samples,
        bandpass_hz=(low_sweep_cfg.f_start_hz, low_sweep_cfg.f_end_hz),
    )
    dec_hi = deconvolve_sweep(
        high_capture.selected_mono,
        sweep=sweep_hi,
        local_pre_roll_samples=high_pre_roll_samples,
        bandpass_hz=(high_sweep_cfg.f_start_hz, high_sweep_cfg.f_end_hz),
    )

    # Note: sweep_hi.inverse_filter is normalized to 1/amp_hi, so recover unnormalized
    # received direct-path level by multiplying back by digital amplitude of each sweep.
    amp_lo = 10.0 ** (low_sweep_cfg.amplitude_dbfs / 20.0)
    amp_hi = 10.0 ** (high_sweep_cfg.amplitude_dbfs / 20.0)
    rx_direct_lo = dec_lo.direct_peak_raw * amp_lo
    rx_direct_hi = dec_hi.direct_peak_raw * amp_hi

    pb_lo = _passband_rms(
        low_capture.selected_mono,
        low_sweep_cfg.sample_rate_hz,
        low_sweep_cfg.f_start_hz,
        low_sweep_cfg.f_end_hz,
    )
    pb_hi = _passband_rms(
        high_capture.selected_mono,
        high_sweep_cfg.sample_rate_hz,
        high_sweep_cfg.f_start_hz,
        high_sweep_cfg.f_end_hz,
    )

    flags = list(dict.fromkeys(low_capture.status_flags + high_capture.status_flags))
    warnings: list[str] = []
    notes: list[str] = [
        "A passing level-ratio check cannot certify the absence of acoustic echo cancellation (AEC).",
    ]

    failed = False
    if low_capture.is_silent or high_capture.is_silent:
        failed = True
        warnings.append("Silence or near-zero PCM captured; check microphone permissions, mute, and volume.")
    if low_capture.is_clipped or high_capture.is_clipped:
        failed = True
        warnings.append("Clipping detected in captured PCM; lower speaker or microphone gain before scanning.")
    if flags:
        warnings.append(f"PortAudio stream status flags reported: {', '.join(flags)}.")

    measured_direct_step: float | None = None
    measured_pb_step: float | None = None
    deviation_db: float | None = None

    if rx_direct_lo > 1e-8 and rx_direct_hi > 1e-8:
        measured_direct_step = 20.0 * math.log10(rx_direct_hi / rx_direct_lo)
        deviation_db = measured_direct_step - expected_step
    if pb_lo > 1e-8 and pb_hi > 1e-8:
        measured_pb_step = 20.0 * math.log10(pb_hi / pb_lo)

    if measured_direct_step is None:
        failed = True
        warnings.append("Could not measure direct-path level ratio (signal too weak).")
    elif abs(deviation_db or 0.0) > tolerance_db:
        warnings.append(
            f"Recovered direct-path step ({measured_direct_step:+.2f} dB) deviated by "
            f"{deviation_db:+.2f} dB from expected {expected_step:+.2f} dB (>{tolerance_db:.1f} dB): "
            "possible compression, gain changes, noise, or other nonlinearity "
            "(does not uniquely prove AGC or AEC)."
        )

    if failed:
        status = "fail"
    elif warnings:
        status = "warning"
    else:
        status = "pass"

    return SelfTestReport(
        passed=(status != "fail"),
        status=status,
        low_level_dbfs=low_sweep_cfg.amplitude_dbfs,
        high_level_dbfs=high_sweep_cfg.amplitude_dbfs,
        expected_step_db=expected_step,
        measured_direct_step_db=measured_direct_step,
        measured_passband_step_db=measured_pb_step,
        step_deviation_db=deviation_db,
        low_peak_abs=low_capture.peak_abs,
        high_peak_abs=high_capture.peak_abs,
        low_clipped=low_capture.is_clipped,
        high_clipped=high_capture.is_clipped,
        low_silent=low_capture.is_silent,
        high_silent=high_capture.is_silent,
        stream_flags=flags,
        warnings=warnings,
        notes=notes,
    )


def run_two_level_selftest(
    audio_cfg: AudioDeviceConfig,
    base_excitation: ExcitationConfig,
    low_dbfs: float = -18.0,
    high_dbfs: float = -12.0,
    capture_fn: Callable[[np.ndarray, AudioDeviceConfig], CaptureResult] | None = None,
    sd_module: Any = None,
) -> SelfTestReport:
    """Play identical ESS sweeps at two digital levels separated by 6 dB and verify linearity."""
    low_cfg = ExcitationConfig(
        method="ess",
        sample_rate_hz=audio_cfg.sample_rate_hz,
        f_start_hz=base_excitation.f_start_hz,
        f_end_hz=base_excitation.f_end_hz,
        duration_s=base_excitation.duration_s,
        fade_ms=base_excitation.fade_ms,
        pre_roll_s=base_excitation.pre_roll_s,
        post_roll_s=base_excitation.post_roll_s,
        gap_s=base_excitation.gap_s,
        repetitions=1,
        amplitude_dbfs=low_dbfs,
    )
    high_cfg = ExcitationConfig(
        method="ess",
        sample_rate_hz=audio_cfg.sample_rate_hz,
        f_start_hz=base_excitation.f_start_hz,
        f_end_hz=base_excitation.f_end_hz,
        duration_s=base_excitation.duration_s,
        fade_ms=base_excitation.fade_ms,
        pre_roll_s=base_excitation.pre_roll_s,
        post_roll_s=base_excitation.post_roll_s,
        gap_s=base_excitation.gap_s,
        repetitions=1,
        amplitude_dbfs=high_dbfs,
    )

    sweep_lo = generate_excitation(low_cfg)
    sweep_hi = generate_excitation(high_cfg)
    sched_lo = build_playback_schedule(
        sweep_lo,
        repetitions=1,
        output_channels=audio_cfg.output_channels,
        selected_output_channel=audio_cfg.selected_output_channel,
    )
    sched_hi = build_playback_schedule(
        sweep_hi,
        repetitions=1,
        output_channels=audio_cfg.output_channels,
        selected_output_channel=audio_cfg.selected_output_channel,
    )

    runner = capture_fn or (lambda buf, cfg: play_and_record(buf, cfg, sd_module=sd_module))
    cap_lo = runner(sched_lo.playback_2d, audio_cfg)
    cap_hi = runner(sched_hi.playback_2d, audio_cfg)
    return evaluate_two_level_captures(
        low_capture=cap_lo,
        high_capture=cap_hi,
        low_sweep_cfg=low_cfg,
        high_sweep_cfg=high_cfg,
        low_pre_roll_samples=sched_lo.pre_roll_samples,
        high_pre_roll_samples=sched_hi.pre_roll_samples,
    )
