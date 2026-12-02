"""Range conversion, candidate peak detection, reverberation annotation, and quality gates."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
from scipy import signal

from antraphon.config import (
    DetectionConfig,
    ExcitationConfig,
    InspectionPosition,
    PipeGeometry,
    speed_of_sound_m_s,
)
from antraphon.dsp import (
    AggregatedResponse,
    SpectralReflectogram,
    compute_differential,
    compute_envelope,
    compute_stft_reflectogram,
)

DSPStatus = Literal["anomaly_detected", "anomaly_suspected", "no_detectable_anomaly", "inconclusive"]


@dataclass
class CandidatePeak:
    """Detected differential reflectogram peak with region, polarity, and reverberation metadata."""

    sample_index: int
    time_s: float
    distance_cm: float
    envelope_amplitude: float
    signed_amplitude: float
    prominence: float
    snr_sigma: float
    region: Literal["near_end_excluded", "internal", "far_end_region", "beyond_pipe"]
    label: str  # "primary_internal_candidate" | "secondary_internal_candidate" | "possible_reverberation_multiple" | "far_end_change" | "near_end_excluded"
    sweep_agreement_fraction: float | None = None
    sweep_spread_cm: float | None = None
    reverberation_note: str | None = None
    cap_normalized_amplitude_index: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScanCapture:
    """Acquisition details that remain fixed when an archive is replayed."""

    capture_id: str
    source_mode: str
    excitation: ExcitationConfig
    baseline_temperature_c: float | None = None
    detection: DetectionConfig | None = None
    stream_flags: tuple[str, ...] = ()
    inspection: InspectionPosition | None = None

    def identity_dict(self) -> dict[str, Any]:
        return {
            "capture_id": self.capture_id,
            "source_mode": self.source_mode,
            "inspection_id": self.inspection.inspection_id if self.inspection else None,
            "pipe_end": self.inspection.pipe_end if self.inspection else None,
        }


@dataclass
class ScanAnalysisResult:
    """Complete deterministic DSP scan output."""

    scan_id: str
    mode: Literal["live", "replay", "synthetic"]
    dsp_status: DSPStatus
    estimated_location_cm: float | None
    nominal_resolution_cm: float
    sample_spacing_cm: float
    repeatability_spread_cm: float | None
    calibration_valid: bool
    cap_reference_valid: bool
    range_origin_mode: Literal["cap_anchored", "direct_approximate"]
    near_end_exclusion_cm: float
    far_end_start_cm: float
    detection_threshold: float
    noise_sigma: float
    time_s: np.ndarray
    distance_cm: np.ndarray
    h_base: np.ndarray
    h_scan: np.ndarray
    h_delta: np.ndarray
    h_delta_envelope: np.ndarray
    spectral_map: SpectralReflectogram
    candidate_peaks: list[CandidatePeak] = field(default_factory=list)
    quality_metrics: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    validated_fault_classes: list[str] = field(default_factory=list)
    occlusion_severity: str | None = None
    far_end_shadowing_ratio: float | None = None
    capture: ScanCapture | None = None

    def to_summary_dict(
        self, geometry: PipeGeometry, excitation: ExcitationConfig
    ) -> dict[str, Any]:
        """Return compact JSON-serializable measurement packet (no raw arrays, no ground truth)."""
        excitation = self.capture.excitation if self.capture else excitation
        return {
            "scan_id": self.scan_id,
            "mode": self.mode,
            **(self.capture.identity_dict() if self.capture else {
                "capture_id": self.scan_id, "source_mode": self.mode,
                "inspection_id": None, "pipe_end": None,
            }),
            "pipe": {
                "length_cm": round(geometry.length_cm, 3),
                "inner_diameter_mm": round(geometry.inner_diameter_mm, 3),
            },
            "sample_rate_hz": excitation.sample_rate_hz,
            "chirp_band_hz": [excitation.f_start_hz, excitation.f_end_hz],
            "temperature_c": geometry.temperature_c,
            "calibration_valid": self.calibration_valid,
            "cap_reference_valid": self.cap_reference_valid,
            "standoff_cm": round(geometry.standoff_cm, 3),
            "effective_bandwidth_hz": excitation.effective_bandwidth_hz,
            "dsp_status": self.dsp_status,
            "estimated_location_cm": (
                round(self.estimated_location_cm, 2)
                if self.estimated_location_cm is not None
                else None
            ),
            "nominal_resolution_cm": round(self.nominal_resolution_cm, 2),
            "repeatability_spread_cm": (
                round(self.repeatability_spread_cm, 2)
                if self.repeatability_spread_cm is not None
                else None
            ),
            "occlusion_severity": self.occlusion_severity,
            "far_end_shadowing_ratio": (
                round(self.far_end_shadowing_ratio, 3)
                if self.far_end_shadowing_ratio is not None
                else None
            ),
            "quality_metrics": self.quality_metrics,
            "candidate_peaks": [c.to_dict() for c in self.candidate_peaks],
            "warnings": self.warnings,
            "validated_fault_classes": list(self.validated_fault_classes),
        }


def time_to_range_m(
    time_s: np.ndarray | float,
    geometry: PipeGeometry,
    t_cap_s: float | None = None,
    t_direct_s: float = 0.0,
) -> np.ndarray:
    """Convert aligned echo time to distance in meters from test-pipe entrance (x = 0).

    Cap-anchored branch (preferred when valid far-end cap exists):
        t_pipe_zero = t_cap_s - 2 * L / c
        range_m = c * (t - t_pipe_zero) / 2  == L + c * (t - t_cap_s) / 2
        (Never subtract standoff S again in this branch.)

    Direct-approximate branch (fallback without valid cap):
        range_m = c * (t - t_direct_s) / 2 - S
    """
    c = geometry.sound_speed_m_s
    t = np.asarray(time_s, dtype=np.float64)
    if t_cap_s is not None:
        t_pipe_zero = float(t_cap_s) - (2.0 * geometry.length_m / c)
        return c * (t - t_pipe_zero) / 2.0
    return (c * (t - float(t_direct_s)) / 2.0) - geometry.standoff_m


def annotate_reverberation_multiples(
    internal_candidates: list[CandidatePeak],
    primary_distance_cm: float,
    geometry: PipeGeometry,
    tolerance_cm: float,
    primary_amplitude: float | None = None,
) -> None:
    """Annotate secondary internal peaks consistent with k=2,3 round-trip multiples.

    Tests plausible entrance reflection planes in test-pipe coordinates:
      - p = 0 (test-pipe entrance): x_k = k * x1
      - p = -S (upstream standoff mouth, when S > 0): x_k = -S + k * (x1 + S)
        e.g. for k = 2: x_2 = 2 * x1 + S.

    Requires secondary amplitude <= 75% of primary amplitude when provided so
    equal-strength real reflections (e.g., extended object back edge) are not
    misclassified as attenuated round-trip reverberations.
    """
    planes_cm: list[tuple[str, float]] = [("test_pipe_entrance", 0.0)]
    if geometry.standoff_cm > 1e-3:
        planes_cm.append(("standoff_mouth", -geometry.standoff_cm))

    x1 = float(primary_distance_cm)
    for cand in internal_candidates:
        if abs(cand.distance_cm - x1) < 1e-6:
            continue
        if primary_amplitude is not None and cand.envelope_amplitude > 0.75 * primary_amplitude:
            continue
        matches: list[str] = []
        for plane_name, p_cm in planes_cm:
            for k in (2, 3):
                predicted_cm = p_cm + k * (x1 - p_cm)
                if predicted_cm <= 0.0 or predicted_cm > geometry.length_cm + 15.0:
                    continue
                if abs(cand.distance_cm - predicted_cm) <= tolerance_cm:
                    matches.append(
                        f"k={k} via {plane_name} (p={p_cm:.1f} cm, predicted {predicted_cm:.1f} cm)"
                    )
        if matches:
            cand.label = "possible_reverberation_multiple"
            cand.reverberation_note = (
                "Tentative multiple match: " + "; ".join(matches) + "."
            )


def compute_far_end_shadowing(
    h_base: np.ndarray,
    h_scan: np.ndarray,
    distance_cm: np.ndarray,
    geometry: PipeGeometry,
    noise_sigma: float,
    direct_peak: float,
    use_hilbert: bool = True,
) -> float | None:
    """Measure fractional far-end open-pipe echo attenuation relative to empty baseline."""
    far_half_cm = max(5.0, 0.08 * geometry.length_cm)
    far_mask = np.abs(distance_cm - geometry.length_cm) <= far_half_cm
    if not np.any(far_mask):
        return None
    base_far_env = float(np.max(compute_envelope(h_base[far_mask], use_hilbert=use_hilbert)))
    scan_far_env = float(np.max(compute_envelope(h_scan[far_mask], use_hilbert=use_hilbert)))
    if base_far_env >= max(3.5 * noise_sigma, 0.015 * max(direct_peak, 1e-6)):
        return float(np.clip(1.0 - (scan_far_env / base_far_env), 0.0, 1.0))
    return None


def estimate_occlusion_severity(
    primary: CandidatePeak,
    h_base: np.ndarray,
    h_scan: np.ndarray,
    distance_cm: np.ndarray,
    geometry: PipeGeometry,
    noise_sigma: float,
    direct_peak: float,
    use_hilbert: bool = True,
) -> tuple[str, float | None]:
    """Compute an empirical dual-feature acoustic occlusion indicator.

    Combines (1) reflection amplitude relative to cap reference or direct blast, and
    (2) far-end open-pipe echo attenuation (shadowing) when the baseline far-end
    echo is clearly above the noise floor.

    Returns ``(severity_label, far_end_shadowing_ratio)``. This is an empirical acoustic
    indicator, not a certified geometric cross-sectional blockage measurement.
    """
    shadowing = compute_far_end_shadowing(
        h_base=h_base,
        h_scan=h_scan,
        distance_cm=distance_cm,
        geometry=geometry,
        noise_sigma=noise_sigma,
        direct_peak=direct_peak,
        use_hilbert=use_hilbert,
    )

    if primary.cap_normalized_amplitude_index is not None:
        refl_index = float(primary.cap_normalized_amplitude_index)
    else:
        # Normalize relative to a typical strong rigid-reflection-to-direct ratio (~0.25)
        refl_index = float(primary.envelope_amplitude / max(0.25 * direct_peak, 1e-6))

    if shadowing is not None:
        if shadowing >= 0.65 or (refl_index >= 0.55 and shadowing >= 0.40):
            label = "High (Substantial Blockage)"
        elif shadowing >= 0.25 or refl_index >= 0.25:
            label = "Moderate (Partial)"
        else:
            label = "Low (Minor Discontinuity)"
    else:
        if refl_index >= 0.55:
            label = "High (Substantial Blockage)"
        elif refl_index >= 0.22:
            label = "Moderate (Partial)"
        else:
            label = "Low (Minor Discontinuity)"

    return label, shadowing


def _signed_value_near_peak(
    h_delta: np.ndarray, peak_idx: int, half_width_samples: int
) -> float:
    lo = max(0, peak_idx - half_width_samples)
    hi = min(len(h_delta), peak_idx + half_width_samples + 1)
    seg = h_delta[lo:hi]
    local_i = int(np.argmax(np.abs(seg)))
    return float(seg[local_i])


def _evaluate_sweep_repeatability(
    cand_distance_cm: float,
    distance_cm: np.ndarray,
    scan_agg: AggregatedResponse,
    h_base: np.ndarray,
    det_cfg: DetectionConfig,
    search_half_width_cm: float,
    per_sweep_threshold: float,
) -> tuple[float, float | None]:
    """Measure per-sweep presence and peak-distance spread for a candidate."""
    kept = [a for a in scan_agg.aligned_sweeps if a.valid]
    if not kept:
        return 0.0, None
    mask = np.abs(distance_cm - cand_distance_cm) <= search_half_width_cm
    if not np.any(mask):
        return 0.0, None
    region_idx = np.flatnonzero(mask)

    detected_positions: list[float] = []
    for sw in kept:
        delta_i = sw.ir_scaled - h_base
        env_i = compute_envelope(delta_i, use_hilbert=det_cfg.use_hilbert_envelope)
        sub = env_i[region_idx]
        best_local = int(np.argmax(sub))
        if float(sub[best_local]) >= per_sweep_threshold:
            detected_positions.append(float(distance_cm[region_idx[best_local]]))

    agreement = len(detected_positions) / len(kept)
    if len(detected_positions) >= 2:
        spread_cm = float(max(detected_positions) - min(detected_positions))
    elif len(detected_positions) == 1:
        spread_cm = 0.0
    else:
        spread_cm = None
    return agreement, spread_cm


def resample_baseline_for_temperature(
    h_base: np.ndarray,
    baseline_mad: np.ndarray,
    time_s: np.ndarray,
    baseline_temperature_c: float,
    scan_temperature_c: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp positive-lag baseline echoes into the current temperature's arrival-time grid.

    For a fixed reflector at physical distance x, arrival time scales inversely with
    sound speed: t_base = t_scan * (c_scan / c_base). Negative and zero lags (direct
    speaker-to-microphone coupling) remain anchored at t = 0.
    """
    if abs(float(scan_temperature_c) - float(baseline_temperature_c)) <= 0.05:
        return h_base, baseline_mad

    c_base = speed_of_sound_m_s(baseline_temperature_c)
    c_scan = speed_of_sound_m_s(scan_temperature_c)
    ratio = c_scan / max(c_base, 1e-6)

    t = np.asarray(time_s, dtype=np.float64)
    t_query = np.where(t > 0.0, t * ratio, t)
    h_warped = np.interp(t_query, t, np.asarray(h_base, dtype=np.float64))
    mad_warped = np.interp(t_query, t, np.asarray(baseline_mad, dtype=np.float64))
    return h_warped, mad_warped


def analyze_scan(
    scan_id: str,
    mode: Literal["live", "replay", "synthetic"],
    scan_agg: AggregatedResponse,
    h_base: np.ndarray,
    baseline_mad: np.ndarray,
    geometry: PipeGeometry,
    excitation: ExcitationConfig,
    det_cfg: DetectionConfig,
    calibration_valid: bool = True,
    t_cap_s: float | None = None,
    cap_reference_valid: bool = False,
    cap_peak_amplitude: float | None = None,
    raw_clipping_fraction: float = 0.0,
    raw_is_silent: bool = False,
    stream_flags: list[str] | None = None,
    extra_warnings: list[str] | None = None,
    baseline_temperature_c: float | None = None,
    inspection: InspectionPosition | None = None,
) -> ScanAnalysisResult:
    """Run full differential reflectometry, quality gates, peak detection, and STFT mapping."""
    capture = ScanCapture(
        scan_id, mode, excitation, baseline_temperature_c, det_cfg, tuple(stream_flags or ()), inspection
    )
    c = geometry.sound_speed_m_s
    fs = excitation.sample_rate_hz
    time_s = scan_agg.time_s
    sample_spacing_cm = (c / (2.0 * fs)) * 100.0
    nominal_resolution_cm = (c / (2.0 * excitation.effective_bandwidth_hz)) * 100.0

    use_cap_origin = bool(cap_reference_valid and t_cap_s is not None)
    range_origin_mode: Literal["cap_anchored", "direct_approximate"] = (
        "cap_anchored" if use_cap_origin else "direct_approximate"
    )
    t_anchor_cap = t_cap_s if use_cap_origin else None
    distance_cm = time_to_range_m(time_s, geometry, t_cap_s=t_anchor_cap, t_direct_s=0.0) * 100.0

    if baseline_temperature_c is not None and abs(geometry.temperature_c - baseline_temperature_c) > 0.05:
        h_base, baseline_mad = resample_baseline_for_temperature(
            h_base=h_base,
            baseline_mad=baseline_mad,
            time_s=time_s,
            baseline_temperature_c=baseline_temperature_c,
            scan_temperature_c=geometry.temperature_c,
        )

    h_scan = scan_agg.h_median
    h_delta = compute_differential(h_scan, h_base)
    h_delta_env = compute_envelope(h_delta, use_hilbert=det_cfg.use_hilbert_envelope)

    spectral_map = compute_stft_reflectogram(
        h_delta=h_delta,
        time_s=time_s,
        sample_rate_hz=fs,
        time_to_distance_cm=lambda ts: time_to_range_m(
            ts, geometry, t_cap_s=t_anchor_cap, t_direct_s=0.0
        )
        * 100.0,
        sound_speed_m_s=c,
        nperseg_at_48k=det_cfg.stft_nperseg_48k,
        hop=det_cfg.stft_hop,
        nfft=det_cfg.stft_nfft,
    )

    warnings: list[str] = list(extra_warnings or [])
    if geometry.temperature_assumed:
        warnings.append(
            f"Room temperature assumed to be {geometry.temperature_c:.1f} C (c={c:.1f} m/s)."
        )
    if not use_cap_origin:
        warnings.append(
            "No validated far-end rigid-cap anchor; range origin uses approximate direct-path "
            "alignment minus standoff length (higher absolute distance uncertainty)."
        )
    if scan_agg.drift.warning:
        warnings.append(scan_agg.drift.warning)
    if stream_flags:
        warnings.append(f"Audio stream status flags: {', '.join(stream_flags)}.")

    # Derive near-end exclusion zone from config + nominal resolution
    near_end_excl_cm = max(det_cfg.near_end_exclusion_cm, 1.5 * nominal_resolution_cm)
    far_end_start_cm = geometry.length_cm - max(det_cfg.far_end_margin_cm, 1.5 * nominal_resolution_cm)

    # Compute direct peak & SNR from aligned scan vs signal-free quiet margin
    quiet_cutoff_s = max(0.0015, 3.0 / max(excitation.effective_bandwidth_hz, 1.0))
    direct_mask = np.abs(time_s) <= 0.0025
    direct_peak = float(np.max(np.abs(h_scan[direct_mask]))) if np.any(direct_mask) else 0.0
    quiet_mask = time_s < -quiet_cutoff_s
    late_mask = distance_cm > (geometry.length_cm + max(20.0, 2.0 * nominal_resolution_cm))
    if np.any(quiet_mask):
        quiet_vals = h_scan[quiet_mask]
        quiet_noise = 1.4826 * float(np.median(np.abs(quiet_vals - np.median(quiet_vals))))
    elif np.any(late_mask):
        late_vals = h_scan[late_mask]
        quiet_noise = 1.4826 * float(np.median(np.abs(late_vals - np.median(late_vals))))
    else:
        quiet_noise = 1e-6
    direct_snr_db = 20.0 * math.log10(max(direct_peak, 1e-12) / max(quiet_noise, 1e-12))

    # Estimate robust noise sigma from signal-free repeatability & quiet regions.
    # On short pipes (internal span <= 75 cm), a real obstruction plus its band-limited
    # pulse can span a large fraction of the interior, so using MAD(h_delta[internal_mask])
    # self-masks real echoes by treating the reflection itself as noise.
    internal_mask = (distance_cm >= near_end_excl_cm) & (distance_cm <= far_end_start_cm)
    internal_span_cm = max(0.0, far_end_start_cm - near_end_excl_cm)
    pre_delta_sigma = (
        1.4826 * float(np.median(np.abs(h_delta[quiet_mask] - np.median(h_delta[quiet_mask]))))
        if np.any(quiet_mask)
        else 0.0
    )
    late_delta_sigma = (
        1.4826 * float(np.median(np.abs(h_delta[late_mask] - np.median(h_delta[late_mask]))))
        if np.any(late_mask)
        else 0.0
    )
    if np.any(internal_mask):
        base_sigma = float(np.median(baseline_mad[internal_mask]))
        scan_sigma = float(np.median(scan_agg.mad[internal_mask]))
        if internal_span_cm > max(75.0, 12.0 * nominal_resolution_cm):
            delta_vals = h_delta[internal_mask]
            delta_sigma = 1.4826 * float(np.median(np.abs(delta_vals - np.median(delta_vals))))
        else:
            delta_sigma = 0.0
        noise_sigma = max(base_sigma, scan_sigma, pre_delta_sigma, late_delta_sigma, delta_sigma, quiet_noise, 1e-6)
    else:
        noise_sigma = max(pre_delta_sigma, late_delta_sigma, quiet_noise, 1e-6)

    detection_threshold = max(
        det_cfg.threshold_noise_sigma * noise_sigma,
        det_cfg.min_peak_relative_to_direct * max(direct_peak, 1e-6),
    )

    quality_metrics: dict[str, Any] = {
        "kept_sweeps": len(scan_agg.kept_indices),
        "total_sweeps": len(scan_agg.aligned_sweeps),
        "rejected_sweeps": len(scan_agg.rejected_indices),
        "direct_peak": round(direct_peak, 6),
        "direct_snr_db": round(direct_snr_db, 2),
        "direct_cancellation_db": round(scan_agg.median_cancellation_db, 2),
        "median_gain_alpha": round(scan_agg.median_gain_alpha, 4),
        "max_alignment_shift_ms": round(scan_agg.max_shift_ms, 3),
        "raw_clipping_fraction": round(raw_clipping_fraction, 6),
        "noise_sigma": round(noise_sigma, 6),
        "detection_threshold": round(detection_threshold, 6),
        "sweep_drift_db": (
            round(scan_agg.drift.drift_db, 2) if scan_agg.drift.drift_db is not None else None
        ),
        "range_origin_mode": range_origin_mode,
        "stft_window_footprint_cm": round(spectral_map.window_footprint_cm, 2),
        "stft_unpadded_df_hz": round(spectral_map.unpadded_df_hz, 1),
    }

    # Hard quality gates -> inconclusive
    inconclusive_reasons: list[str] = []
    if not calibration_valid:
        inconclusive_reasons.append("Active calibration is invalid or mismatched; recalibrate first.")
    if raw_is_silent or direct_peak < det_cfg.min_direct_peak_amplitude:
        inconclusive_reasons.append("Captured signal is silent or direct coupling is too weak.")
    if raw_clipping_fraction > det_cfg.max_clipping_fraction:
        inconclusive_reasons.append(
            f"Raw audio clipping ({raw_clipping_fraction * 100:.2f}%) exceeded limit."
        )
    if len(scan_agg.kept_indices) < min(det_cfg.min_valid_sweeps, max(1, len(scan_agg.aligned_sweeps))):
        inconclusive_reasons.append(
            f"Insufficient valid aligned sweeps ({len(scan_agg.kept_indices)}/{len(scan_agg.aligned_sweeps)})."
        )
    if direct_snr_db < det_cfg.min_direct_snr_db:
        inconclusive_reasons.append(
            f"Direct-path SNR ({direct_snr_db:.1f} dB) below minimum ({det_cfg.min_direct_snr_db:.1f} dB)."
        )
    if scan_agg.kept_indices and scan_agg.median_cancellation_db < det_cfg.min_cancellation_db:
        inconclusive_reasons.append(
            f"Poor direct-window cancellation ({scan_agg.median_cancellation_db:.1f} dB < "
            f"{det_cfg.min_cancellation_db:.1f} dB); fixture or coupling may have moved."
        )
    if far_end_start_cm <= near_end_excl_cm + 0.5 * nominal_resolution_cm:
        inconclusive_reasons.append(
            f"No resolvable internal pipe window between near-end exclusion ({near_end_excl_cm:.1f} cm) "
            f"and far-end margin ({far_end_start_cm:.1f} cm)."
        )
    # Guard against pipe-wide non-localized standing-wave/resonance plateaus (e.g. sealed mouth)
    if np.any(internal_mask):
        int_env = h_delta_env[internal_mask]
        int_max = float(np.max(int_env))
        int_med = float(np.median(int_env))
        if int_max > 0.0 and int_med >= 0.85 * detection_threshold and (int_med / int_max) >= 0.78:
            inconclusive_reasons.append(
                f"Non-localized standing-wave plateau across pipe interior (median/max={int_med / int_max:.2f}); "
                "leave an unsealed ~5 mm air gap at pipe mouth, stabilize coupling, and retry."
            )

    if inconclusive_reasons:
        warnings.extend(inconclusive_reasons)
        return ScanAnalysisResult(
            scan_id=scan_id,
            mode=mode,
            dsp_status="inconclusive",
            estimated_location_cm=None,
            nominal_resolution_cm=nominal_resolution_cm,
            sample_spacing_cm=sample_spacing_cm,
            repeatability_spread_cm=None,
            calibration_valid=calibration_valid,
            cap_reference_valid=use_cap_origin,
            range_origin_mode=range_origin_mode,
            near_end_exclusion_cm=near_end_excl_cm,
            far_end_start_cm=far_end_start_cm,
            detection_threshold=detection_threshold,
            noise_sigma=noise_sigma,
            time_s=time_s,
            distance_cm=distance_cm,
            h_base=h_base,
            h_scan=h_scan,
            h_delta=h_delta,
            h_delta_envelope=h_delta_env,
            spectral_map=spectral_map,
            candidate_peaks=[],
            quality_metrics=quality_metrics,
            warnings=warnings,
            validated_fault_classes=list(det_cfg.validated_fault_classes),
            capture=capture,
        )

    # Peak detection on differential envelope across [0, L + far_end_margin]
    # Bounded wlen (~6x nominal resolution) enforces local prominence so flat plateaus do not masquerade as peaks
    min_sep_samples = max(2, int(round((0.8 * nominal_resolution_cm) / max(sample_spacing_cm, 1e-4))))
    local_prom_wlen = max(15, int(round((6.0 * nominal_resolution_cm) / max(sample_spacing_cm, 1e-4))))
    min_prominence = max(det_cfg.min_prominence_sigma * noise_sigma, 0.5 * detection_threshold)
    peak_indices, props = signal.find_peaks(
        h_delta_env,
        height=detection_threshold,
        prominence=min_prominence,
        distance=min_sep_samples,
        wlen=local_prom_wlen,
    )

    # Suppress band-limited ringing sidelobes flanking much taller main reflections
    sidelobe_radius_cm = 3.0 * nominal_resolution_cm
    raw_peaks: list[tuple[int, float, float, float]] = []
    for k, idx in enumerate(peak_indices):
        dist_cm = float(distance_cm[idx])
        raw_peaks.append((int(idx), dist_cm, float(h_delta_env[idx]), float(props["prominences"][k])))

    filtered_peaks: list[tuple[int, float, float, float]] = []
    for idx, dist_cm, amp, prom in raw_peaks:
        is_sidelobe = any(
            other_idx != idx
            and abs(other_dist - dist_cm) <= sidelobe_radius_cm
            and other_amp >= 2.2 * amp
            for other_idx, other_dist, other_amp, _ in raw_peaks
        )
        if not is_sidelobe:
            filtered_peaks.append((idx, dist_cm, amp, prom))

    # Quarter-wavelength half-window for accurate signed amplitude readout
    center_freq = 0.5 * (excitation.f_start_hz + excitation.f_end_hz)
    sign_half_win = max(1, int(round(fs / (4.0 * max(center_freq, 100.0)))))

    all_candidates: list[CandidatePeak] = []
    internal_candidates: list[CandidatePeak] = []
    far_end_candidates: list[CandidatePeak] = []

    far_end_upper_cm = geometry.length_cm + max(det_cfg.far_end_margin_cm, nominal_resolution_cm)
    search_half_cm = max(nominal_resolution_cm, 6.0)
    per_sweep_thresh = 0.6 * detection_threshold

    for idx, dist_cm, env_amp, prom in filtered_peaks:
        if dist_cm < 0.0 or dist_cm > far_end_upper_cm:
            continue
        signed_amp = _signed_value_near_peak(h_delta, int(idx), sign_half_win)
        snr_sig = env_amp / max(noise_sigma, 1e-12)

        if dist_cm < near_end_excl_cm:
            region: Literal["near_end_excluded", "internal", "far_end_region", "beyond_pipe"] = (
                "near_end_excluded"
            )
            label = "near_end_excluded"
            agree, spread = None, None
        elif dist_cm <= far_end_start_cm:
            region = "internal"
            label = "secondary_internal_candidate"
            agree, spread = _evaluate_sweep_repeatability(
                cand_distance_cm=dist_cm,
                distance_cm=distance_cm,
                scan_agg=scan_agg,
                h_base=h_base,
                det_cfg=det_cfg,
                search_half_width_cm=search_half_cm,
                per_sweep_threshold=per_sweep_thresh,
            )
        else:
            region = "far_end_region"
            label = "far_end_change"
            agree, spread = None, None

        cap_idx: float | None = None
        if use_cap_origin and cap_peak_amplitude is not None and cap_peak_amplitude > 1e-6:
            cap_idx = env_amp / float(cap_peak_amplitude)

        cand = CandidatePeak(
            sample_index=int(idx),
            time_s=float(time_s[idx]),
            distance_cm=round(dist_cm, 2),
            envelope_amplitude=round(env_amp, 6),
            signed_amplitude=round(signed_amp, 6),
            prominence=round(prom, 6),
            snr_sigma=round(snr_sig, 2),
            region=region,
            label=label,
            sweep_agreement_fraction=round(agree, 3) if agree is not None else None,
            sweep_spread_cm=round(spread, 2) if spread is not None else None,
            cap_normalized_amplitude_index=round(cap_idx, 4) if cap_idx is not None else None,
        )
        all_candidates.append(cand)
        if region == "internal":
            internal_candidates.append(cand)
        elif region == "far_end_region":
            far_end_candidates.append(cand)

    # Filter repeatable internal candidates supported by raw scan energy
    credible_internal: list[CandidatePeak] = []
    for cand in sorted(internal_candidates, key=lambda c_item: c_item.distance_cm):
        agree = cand.sweep_agreement_fraction or 0.0
        spread = cand.sweep_spread_cm if cand.sweep_spread_cm is not None else 999.0
        # Verify raw scan has non-trivial energy near the candidate (not pure baseline dropout)
        win_mask = np.abs(distance_cm - cand.distance_cm) <= max(nominal_resolution_cm, 4.0)
        raw_scan_env = (
            float(np.max(compute_envelope(h_scan[win_mask], det_cfg.use_hilbert_envelope)))
            if np.any(win_mask)
            else 0.0
        )
        if (
            agree >= det_cfg.min_sweep_agreement_fraction
            and spread <= det_cfg.max_repeatability_spread_cm
            and raw_scan_env >= 0.35 * detection_threshold
        ):
            credible_internal.append(cand)

    if credible_internal:
        # Prefer earliest credible internal reflection rather than global maximum
        primary = credible_internal[0]
        primary.label = "primary_internal_candidate"

        reverb_tol_cm = max(
            det_cfg.reverberation_tolerance_factor * nominal_resolution_cm,
            (primary.sweep_spread_cm or 0.0) + 1.5,
        )
        annotate_reverberation_multiples(
            internal_candidates=internal_candidates,
            primary_distance_cm=primary.distance_cm,
            geometry=geometry,
            tolerance_cm=reverb_tol_cm,
            primary_amplitude=primary.envelope_amplitude,
        )
        if far_end_candidates:
            warnings.append(
                "Far-end differential change observed alongside primary internal candidate "
                "(consistent with downstream shadowing/termination change)."
            )
        if scan_agg.median_cancellation_db < det_cfg.target_cancellation_db:
            warnings.append(
                f"Direct-window cancellation ({scan_agg.median_cancellation_db:.1f} dB) is below "
                f"the aspirational {det_cfg.target_cancellation_db:.0f} dB target; monitor stability."
            )
        quality_metrics["primary_peak_snr_sigma"] = primary.snr_sigma
        quality_metrics["primary_sweep_agreement"] = primary.sweep_agreement_fraction
        if primary.cap_normalized_amplitude_index is not None:
            quality_metrics["cap_normalized_echo_index"] = primary.cap_normalized_amplitude_index

        occlusion_label, far_shadowing = estimate_occlusion_severity(
            primary=primary,
            h_base=h_base,
            h_scan=h_scan,
            distance_cm=distance_cm,
            geometry=geometry,
            noise_sigma=noise_sigma,
            direct_peak=direct_peak,
            use_hilbert=det_cfg.use_hilbert_envelope,
        )
        quality_metrics["occlusion_severity"] = occlusion_label
        if far_shadowing is not None:
            quality_metrics["far_end_shadowing_ratio"] = round(far_shadowing, 3)

        return ScanAnalysisResult(
            scan_id=scan_id,
            mode=mode,
            dsp_status="anomaly_detected",
            estimated_location_cm=primary.distance_cm,
            nominal_resolution_cm=nominal_resolution_cm,
            sample_spacing_cm=sample_spacing_cm,
            repeatability_spread_cm=primary.sweep_spread_cm,
            calibration_valid=calibration_valid,
            cap_reference_valid=use_cap_origin,
            range_origin_mode=range_origin_mode,
            near_end_exclusion_cm=near_end_excl_cm,
            far_end_start_cm=far_end_start_cm,
            detection_threshold=detection_threshold,
            noise_sigma=noise_sigma,
            time_s=time_s,
            distance_cm=distance_cm,
            h_base=h_base,
            h_scan=h_scan,
            h_delta=h_delta,
            h_delta_envelope=h_delta_env,
            spectral_map=spectral_map,
            candidate_peaks=all_candidates,
            quality_metrics=quality_metrics,
            warnings=warnings,
            validated_fault_classes=list(det_cfg.validated_fault_classes),
            capture=capture,
            occlusion_severity=occlusion_label,
            far_end_shadowing_ratio=far_shadowing,
        )

    # Non-repeatable internal candidates -> inconclusive rather than false positive
    if internal_candidates:
        warnings.append(
            "Internal differential peaks were detected in the averaged response but failed "
            "per-sweep repeatability or raw-scan support checks."
        )
        return ScanAnalysisResult(
            scan_id=scan_id,
            mode=mode,
            dsp_status="inconclusive",
            estimated_location_cm=None,
            nominal_resolution_cm=nominal_resolution_cm,
            sample_spacing_cm=sample_spacing_cm,
            repeatability_spread_cm=None,
            calibration_valid=calibration_valid,
            cap_reference_valid=use_cap_origin,
            range_origin_mode=range_origin_mode,
            near_end_exclusion_cm=near_end_excl_cm,
            far_end_start_cm=far_end_start_cm,
            detection_threshold=detection_threshold,
            noise_sigma=noise_sigma,
            time_s=time_s,
            distance_cm=distance_cm,
            h_base=h_base,
            h_scan=h_scan,
            h_delta=h_delta,
            h_delta_envelope=h_delta_env,
            spectral_map=spectral_map,
            candidate_peaks=all_candidates,
            quality_metrics=quality_metrics,
            warnings=warnings,
            validated_fault_classes=list(det_cfg.validated_fault_classes),
            capture=capture,
        )

    # Always measure far-end shadowing on valid scans so far-end obstructions are never silently labeled Clear
    far_shadowing = compute_far_end_shadowing(
        h_base=h_base,
        h_scan=h_scan,
        distance_cm=distance_cm,
        geometry=geometry,
        noise_sigma=noise_sigma,
        direct_peak=direct_peak,
        use_hilbert=det_cfg.use_hilbert_envelope,
    )
    if far_shadowing is not None:
        quality_metrics["far_end_shadowing_ratio"] = round(far_shadowing, 3)

    near_end_candidates = [c for c in all_candidates if c.region == "near_end_excluded"]
    strong_near = max(near_end_candidates, key=lambda c: c.snr_sigma) if near_end_candidates else None

    # Disambiguate near-end dead-zone blockages vs far-end attenuation/termination changes
    if strong_near is not None and strong_near.snr_sigma >= 10.0 and far_shadowing is not None and far_shadowing >= 0.50:
        pct = int(round(far_shadowing * 100.0))
        warnings.append(
            f"Strong echo inside near-end dead zone (~{strong_near.distance_cm:.1f} cm, {strong_near.snr_sigma:.1f} σ) "
            f"combined with {pct}% far-end blackout: likely substantial blockage near the pipe entrance "
            "(scan from the opposite pipe end to localize cleanly)."
        )
        occlusion_note = f"Near-End Blockage Suspected ({pct}% Shadowing)"
    elif strong_near is not None and strong_near.snr_sigma >= 12.0 and scan_agg.median_cancellation_db >= 14.0:
        warnings.append(
            f"Strong reflection inside near-end dead zone (~{strong_near.distance_cm:.1f} cm, {strong_near.snr_sigma:.1f} σ) "
            f"with no confirmed peak in the {near_end_excl_cm:.0f}–{far_end_start_cm:.0f} cm window; "
            "scan from the opposite pipe end to confirm."
        )
        occlusion_note = f"Near-End Echo in Dead Zone (~{strong_near.distance_cm:.1f} cm)"
    elif far_shadowing is not None and far_shadowing >= 0.20:
        pct = int(round(far_shadowing * 100.0))
        if far_end_candidates:
            warnings.append(
                "Far-end-only differential change observed without a credible internal reflection; "
                "possible obstruction near the far end or termination change (scan from opposite end to verify)."
            )
        warnings.append(
            f"Far-end open-pipe echo attenuated by ~{pct}% with no confirmed peak inside "
            f"{near_end_excl_cm:.0f}–{far_end_start_cm:.0f} cm; possible partial obstruction near the far end "
            "(scan from the opposite pipe end to verify)."
        )
        occlusion_note = f"Far-End Attenuation ({pct}%)"
    elif far_end_candidates:
        warnings.append(
            "Far-end-only differential change observed without a credible internal reflection; "
            "possible obstruction near the far end or termination change (scan from opposite end to verify)."
        )
        occlusion_note = "Far-End Change Noted"
    else:
        occlusion_note = "Clear"
    quality_metrics["occlusion_severity"] = occlusion_note

    return ScanAnalysisResult(
        scan_id=scan_id,
        mode=mode,
        dsp_status="anomaly_suspected" if occlusion_note != "Clear" else "no_detectable_anomaly",
        estimated_location_cm=None,
        nominal_resolution_cm=nominal_resolution_cm,
        sample_spacing_cm=sample_spacing_cm,
        repeatability_spread_cm=None,
        calibration_valid=calibration_valid,
        cap_reference_valid=use_cap_origin,
        range_origin_mode=range_origin_mode,
        near_end_exclusion_cm=near_end_excl_cm,
        far_end_start_cm=far_end_start_cm,
        detection_threshold=detection_threshold,
        noise_sigma=noise_sigma,
        time_s=time_s,
        distance_cm=distance_cm,
        h_base=h_base,
        h_scan=h_scan,
        h_delta=h_delta,
        h_delta_envelope=h_delta_env,
        spectral_map=spectral_map,
        candidate_peaks=all_candidates,
        quality_metrics=quality_metrics,
        warnings=warnings,
        validated_fault_classes=list(det_cfg.validated_fault_classes),
        capture=capture,
        occlusion_severity=occlusion_note,
        far_end_shadowing_ratio=far_shadowing,
    )


@dataclass
class BidirectionalFusionResult:
    """Unified End-A coordinate fusion of two opposite-end scans (End A and End B)."""

    length_cm: float
    x_grid_cm: np.ndarray
    norm_a: np.ndarray
    norm_b_flipped: np.ndarray
    fused_norm: np.ndarray
    valid_a_mask: np.ndarray
    valid_b_mask: np.ndarray
    fusion_verdict: Literal[
        "cross_verified_single",
        "dual_obstruction_or_span",
        "single_end_confirmed",
        "far_end_advisory",
        "clear_both_ends",
        "inconclusive",
    ]
    fused_locations_cm: list[float]
    loc_a_cm: float | None
    loc_b_in_a_cm: float | None
    agreement_delta_cm: float | None
    single_end_coverage_pct: float
    dual_end_direct_coverage_pct: float
    cross_verified_overlap_pct: float
    shadowing_a: float | None
    shadowing_b: float | None
    summary: str


def fuse_bidirectional_scans(
    scan_a: dict[str, Any],
    scan_b: dict[str, Any],
) -> BidirectionalFusionResult:
    """Fuse an End-A scan and an opposite-end End-B scan into unified End-A coordinates.

    Normalizes each scan's differential envelope by its own detection threshold so scans
    with different microphone gains or noise floors combine cleanly. Flips End B via
    ``x_A = L - x_B`` so obstructions inside End A's dead zone or far-end margin are
    directly imaged from End B, and mid-pipe obstructions are cross-verified from both sides.
    """
    length_cm = float(scan_a["length_cm"])
    length_b = float(scan_b["length_cm"])
    if not (math.isfinite(length_cm) and math.isfinite(length_b) and length_cm > 0.0 and length_b > 0.0):
        raise ValueError("Pipe lengths for fusion must be positive finite numbers.")
    if abs(length_cm - length_b) > 2.0:
        raise ValueError(
            f"Cannot fuse scans with mismatched pipe lengths ({length_cm:.1f} cm vs {length_b:.1f} cm)."
        )

    x_grid = np.linspace(0.0, length_cm, 251)

    dist_a = np.asarray(scan_a["distance_cm"], dtype=np.float64)
    env_a = np.asarray(scan_a["h_delta_envelope"], dtype=np.float64)
    thr_a = max(float(scan_a["detection_threshold"]), 1e-9)
    near_a = float(scan_a.get("near_end_exclusion_cm", 9.0))
    far_a = float(scan_a.get("far_end_start_cm", max(near_a + 1.0, length_cm - 6.8)))
    status_a = str(scan_a.get("dsp_status", "inconclusive"))

    dist_b = np.asarray(scan_b["distance_cm"], dtype=np.float64)
    env_b = np.asarray(scan_b["h_delta_envelope"], dtype=np.float64)
    thr_b = max(float(scan_b["detection_threshold"]), 1e-9)
    near_b = float(scan_b.get("near_end_exclusion_cm", 9.0))
    far_b = float(scan_b.get("far_end_start_cm", max(near_b + 1.0, length_cm - 6.8)))
    status_b = str(scan_b.get("dsp_status", "inconclusive"))

    if len(dist_a) == 0 or len(dist_b) == 0 or len(dist_a) != len(env_a) or len(dist_b) != len(env_b):
        raise ValueError("Cannot fuse scans with empty or mismatched reflectogram curves.")

    if not scan_a.get("capture_id") or not scan_b.get("capture_id") or scan_a["capture_id"] == scan_b["capture_id"]:
        raise ValueError("Fusion requires two independently acquired scans.")
    if not scan_a.get("inspection_id") or scan_a["inspection_id"] != scan_b.get("inspection_id"):
        raise ValueError("Fusion requires both scans to share the same inspection ID.")
    if scan_a.get("pipe_end") != "A" or scan_b.get("pipe_end") != "B":
        raise ValueError("Fusion requires a labeled End A scan and a labeled End B scan.")
    diameter_a = float(scan_a["inner_diameter_mm"])
    diameter_b = float(scan_b["inner_diameter_mm"])
    if not (math.isfinite(diameter_a) and math.isfinite(diameter_b) and diameter_a > 0
            and diameter_b > 0 and abs(diameter_a - diameter_b) <= 1e-3):
        raise ValueError("Fusion requires matching pipe inner diameters.")
    if scan_a.get("source_mode") != scan_b.get("source_mode"):
        raise ValueError("Fusion requires scans from the same acquisition mode.")

    order_a = np.argsort(dist_a)
    norm_a = np.interp(x_grid, dist_a[order_a], (env_a / thr_a)[order_a], left=0.0, right=0.0)
    x_b_in_a = length_cm - dist_b
    order_b = np.argsort(x_b_in_a)
    norm_b_flipped = np.interp(x_grid, x_b_in_a[order_b], (env_b / thr_b)[order_b], left=0.0, right=0.0)

    valid_a = (x_grid >= near_a) & (x_grid <= far_a) if status_a != "inconclusive" else np.zeros_like(x_grid, dtype=bool)
    valid_b = (
        (x_grid >= (length_cm - far_b)) & (x_grid <= (length_cm - near_b))
        if status_b != "inconclusive"
        else np.zeros_like(x_grid, dtype=bool)
    )

    valid_a &= (x_grid >= dist_a.min()) & (x_grid <= dist_a.max())
    valid_b &= (x_grid >= x_b_in_a.min()) & (x_grid <= x_b_in_a.max())

    fused_norm = np.full_like(x_grid, np.nan, dtype=np.float64)
    both = valid_a & valid_b
    only_a = valid_a & (~valid_b)
    only_b = valid_b & (~valid_a)
    fused_norm[both] = np.maximum(norm_a[both], norm_b_flipped[both])
    fused_norm[only_a] = norm_a[only_a]
    fused_norm[only_b] = norm_b_flipped[only_b]

    loc_a_raw = scan_a.get("estimated_location_cm")
    loc_b_raw = scan_b.get("estimated_location_cm")
    loc_a = float(loc_a_raw) if (status_a == "anomaly_detected" and loc_a_raw is not None) else None
    loc_b_in_a = (
        round(length_cm - float(loc_b_raw), 2)
        if (status_b == "anomaly_detected" and loc_b_raw is not None)
        else None
    )

    shadow_a = scan_a.get("far_end_shadowing_ratio")
    shadow_b = scan_b.get("far_end_shadowing_ratio")
    occ_a = str(scan_a.get("occlusion_severity") or "")
    occ_b = str(scan_b.get("occlusion_severity") or "")
    res_max = max(float(scan_a.get("nominal_resolution_cm", 4.5)), float(scan_b.get("nominal_resolution_cm", 4.5)))

    single_cov = 100.0 * max(0.0, far_a - near_a) / max(length_cm, 1e-6)
    dual_cov = 100.0 * float(np.mean(valid_a | valid_b))
    overlap_cov = 100.0 * float(np.mean(both))

    agreement_delta: float | None = None
    fused_locs: list[float] = []
    suspected_a = status_a == "anomaly_suspected" or (shadow_a is not None and shadow_a >= 0.20)
    suspected_b = status_b == "anomaly_suspected" or (shadow_b is not None and shadow_b >= 0.20)

    if status_a == "inconclusive" and status_b == "inconclusive":
        verdict: Literal[
            "cross_verified_single",
            "dual_obstruction_or_span",
            "single_end_confirmed",
            "far_end_advisory",
            "clear_both_ends",
            "inconclusive",
        ] = "inconclusive"
        summary = "Both End A and End B scans were inconclusive; re-acquire with stable coupling."
    elif loc_a is not None and loc_b_in_a is not None:
        agreement_delta = round(abs(loc_a - loc_b_in_a), 2)
        match_tol = max(2.2 * res_max, 8.0)
        if agreement_delta <= match_tol:
            fused_x = round(0.5 * (loc_a + loc_b_in_a), 2)
            fused_locs = [fused_x]
            verdict = "cross_verified_single"
            summary = (
                f"Cross-verified from both ends: End A located {loc_a:.1f} cm and flipped End B "
                f"located {loc_b_in_a:.1f} cm (Δ = {agreement_delta:.1f} cm) → fused position {fused_x:.1f} cm."
            )
        else:
            lo_x, hi_x = sorted([round(loc_a, 2), round(loc_b_in_a, 2)])
            fused_locs = [lo_x, hi_x]
            verdict = "dual_obstruction_or_span"
            summary = (
                f"End A detected a leading reflection at {loc_a:.1f} cm and flipped End B detected "
                f"a reflection at {loc_b_in_a:.1f} cm — consistent with an extended object spanning "
                f"~{lo_x:.1f}–{hi_x:.1f} cm or two distinct obstructions."
            )
    elif loc_a is not None or loc_b_in_a is not None:
        chosen = round(loc_a if loc_a is not None else float(loc_b_in_a), 2)
        fused_locs = [chosen]
        verdict = "single_end_confirmed"
        if loc_a is not None:
            if status_b != "inconclusive" and shadow_b is not None and shadow_b >= 0.20:
                extra = f" (corroborated by {int(round(shadow_b * 100))}% far-end shadowing from End B)"
            elif status_b == "inconclusive":
                extra = " (End B was inconclusive; repeat End B scan to cross-verify)"
            else:
                extra = ""
            summary = f"Confirmed from End A at {chosen:.1f} cm{extra}."
        else:
            if status_a != "inconclusive" and shadow_a is not None and shadow_a >= 0.20:
                extra = f" (corroborated by {int(round(shadow_a * 100))}% far-end shadowing from End A)"
            elif status_a == "inconclusive":
                extra = " (End A was inconclusive; repeat End A scan to cross-verify)"
            else:
                extra = ""
            summary = f"Confirmed from End B at {chosen:.1f} cm (End-A coordinates){extra}."
    elif suspected_a or suspected_b:
        verdict = "far_end_advisory"
        parts = []
        if suspected_a:
            if shadow_a is not None and shadow_a >= 0.20:
                parts.append(f"End A saw {int(round(shadow_a * 100))}% attenuation near End B")
            else:
                parts.append(f"End A flagged boundary advisory ({occ_a or 'anomaly_suspected'})")
        if suspected_b:
            if shadow_b is not None and shadow_b >= 0.20:
                parts.append(f"End B saw {int(round(shadow_b * 100))}% attenuation near End A")
            else:
                parts.append(f"End B flagged boundary advisory ({occ_b or 'anomaly_suspected'})")
        summary = "No sharp internal peak in either scan, but boundary change noted: " + "; ".join(parts) + "."
    elif status_a == "inconclusive" or status_b == "inconclusive":
        verdict = "inconclusive"
        failed_end = "End A" if status_a == "inconclusive" else "End B"
        summary = (
            f"Incomplete bidirectional coverage: {failed_end} was inconclusive, so the full pipe "
            f"cannot be declared clear ({dual_cov:.0f}% single-end coverage). Repeat {failed_end} to verify."
        )
    else:
        verdict = "clear_both_ends"
        summary = (
            f"No detectable internal anomaly in the measured regions from either end "
            f"({dual_cov:.0f}% direct internal coverage, {overlap_cov:.0f}% dual-angle overlap)."
        )

    return BidirectionalFusionResult(
        length_cm=length_cm,
        x_grid_cm=x_grid,
        norm_a=norm_a,
        norm_b_flipped=norm_b_flipped,
        fused_norm=fused_norm,
        valid_a_mask=valid_a,
        valid_b_mask=valid_b,
        fusion_verdict=verdict,
        fused_locations_cm=fused_locs,
        loc_a_cm=loc_a,
        loc_b_in_a_cm=loc_b_in_a,
        agreement_delta_cm=agreement_delta,
        single_end_coverage_pct=round(single_cov, 1),
        dual_end_direct_coverage_pct=round(dual_cov, 1),
        cross_verified_overlap_pct=round(overlap_cov, 1),
        shadowing_a=shadow_a,
        shadowing_b=shadow_b,
        summary=summary,
    )
