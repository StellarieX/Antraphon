"""Experimental echo screening for a known straight, dry pipe without a baseline."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.signal import find_peaks

from antraphon.config import DetectionConfig, ExcitationConfig, PipeGeometry
from antraphon.detection import time_to_range_m
from antraphon.dsp import AggregatedResponse, compute_envelope


def screen_straight_pipe(
    response: AggregatedResponse,
    geometry: PipeGeometry,
    excitation: ExcitationConfig,
    detection: DetectionConfig,
    *,
    capture_clipped: bool = False,
    capture_silent: bool = False,
    stream_flags: list[str] | None = None,
) -> dict[str, Any]:
    """Report approximate echo distances and withhold a blockage verdict."""
    excitation.validate_for_geometry(geometry)
    resolution = geometry.sound_speed_m_s * 50.0 / excitation.effective_bandwidth_hz
    distance = time_to_range_m(response.time_s, geometry, t_direct_s=0.0) * 100.0
    start = max(detection.near_end_exclusion_cm, 3.0 * resolution)
    end = geometry.length_cm - max(detection.far_end_margin_cm, 1.5 * resolution)
    kept = set(response.kept_indices)
    valid_sweeps = [sweep for sweep in response.aligned_sweeps if sweep.valid and sweep.sweep_index in kept]
    result: dict[str, Any] = {
        "experimental": True,
        "scope": "Known straight, dry, air-filled pipe. Distance origin is approximate.",
        "status": "inconclusive",
        "echo_distances_cm": [],
        "expected_end_echo_seen": None,
        "nominal_resolution_cm": round(resolution, 2),
        "sweeps_kept": len(valid_sweeps),
        "sweeps_total": len(response.aligned_sweeps),
    }
    if end <= start:
        result["reason"] = "The usable frequency band leaves no measurable interior."
        return result
    io_errors = {"input_underflow", "input_overflow", "output_underflow", "output_overflow"}
    if capture_clipped or capture_silent or io_errors.intersection(stream_flags or ()):
        result["reason"] = "The capture clipped, was silent, or returned an audio I/O error."
        return result
    if len(valid_sweeps) < detection.min_valid_sweeps or response.drift.warning:
        result["reason"] = "Too few stable sweeps. Refit the sensor and try again."
        return result

    quiet = response.h_median[response.time_s < -0.0015]
    direct_window = np.abs(response.time_s) <= 0.001
    far = np.abs(distance - geometry.length_cm) <= max(resolution, detection.far_end_margin_cm)
    if not len(quiet) or not np.any(direct_window) or not np.any(far) or not np.all(np.isfinite(response.h_median)):
        result["reason"] = "The recording does not cover the required pipe distances."
        return result
    noise = max(float(1.4826 * np.median(np.abs(quiet - np.median(quiet)))), 1e-6)
    direct = float(np.max(np.abs(response.h_median[direct_window])))
    if direct < max(detection.min_direct_peak_amplitude, noise * 10 ** (detection.min_direct_snr_db / 20)):
        result["reason"] = "Direct coupling signal was too weak."
        return result

    envelope = compute_envelope(response.h_median, detection.use_hilbert_envelope)
    sweep_envelopes = [compute_envelope(sweep.ir_scaled, detection.use_hilbert_envelope) for sweep in valid_sweeps]
    threshold = max(8.0 * noise, 0.05 * direct)
    required = math.ceil(detection.min_sweep_agreement_fraction * len(valid_sweeps))
    spacing_cm = geometry.sound_speed_m_s * 50.0 / excitation.sample_rate_hz
    peaks, _ = find_peaks(
        envelope, height=threshold, prominence=threshold / 2,
        distance=max(1, math.ceil(resolution / spacing_cm)),
    )

    def repeated(mask: np.ndarray) -> bool:
        return sum(bool(np.any(values[mask] >= threshold)) for values in sweep_envelopes) >= required

    result["expected_end_echo_seen"] = bool(any(far[peak] for peak in peaks) and repeated(far))
    candidates = [
        float(distance[i]) for i in peaks
        if start <= distance[i] <= end and repeated(np.abs(distance - distance[i]) <= resolution / 2)
    ]
    result["echo_distances_cm"] = [round(value, 1) for value in candidates]
    result["status"] = "unexplained_echo" if candidates else "no_repeatable_internal_echo"
    result["reason"] = (
        "Verify repeatable echoes with another scan position or an independent inspection."
        if candidates else "No internal echo met the screening threshold. Obstructions can still be present."
    )
    return result
