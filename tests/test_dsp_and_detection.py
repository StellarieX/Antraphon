"""Automated numerical DSP, ESS, fractional alignment, range, reverberation, and STFT tests."""

from __future__ import annotations

import math

import numpy as np
import pytest

from antraphon.config import DetectionConfig, ExcitationConfig, PipeGeometry, speed_of_sound_m_s
from antraphon.detection import analyze_scan, fuse_bidirectional_scans, time_to_range_m
from antraphon.dsp import (
    align_and_scale_sweep,
    compute_direct_window_slice,
    compute_stft_reflectogram,
    compute_sweep_drift,
    crop_around_direct,
    deconvolve_sweep,
    fractional_shift,
    process_sweep_segments,
)
from antraphon.excitation import (
    build_playback_schedule,
    generate_ess,
    generate_excitation,
    segment_continuous_recording,
)
from antraphon.simulation import (
    SyntheticEcho,
    SyntheticPipeScenario,
    synthesize_continuous_recording,
    synthesize_open_cap_scan_suite,
)


@pytest.mark.parametrize("fs", [44100, 48000])
def test_known_positive_delay_and_cap_anchored_range_conversion(fs: int) -> None:
    """Verify exact lag-to-distance conversion at 44.1 & 48 kHz with nonzero pre-roll and standoff."""
    geometry = PipeGeometry(length_cm=120.0, inner_diameter_mm=25.0, standoff_cm=30.0, temperature_c=20.0)
    c = speed_of_sound_m_s(20.0)
    exc = ExcitationConfig(
        method="ess", sample_rate_hz=fs, f_start_hz=1000.0, f_end_hz=6000.0, duration_s=0.5, pre_roll_s=0.22, repetitions=1
    )
    sweep = generate_ess(exc)
    pre_roll = int(round(exc.pre_roll_s * fs))
    latency_s = 0.015
    target_x_m = 0.55
    dt_target = 2.0 * (target_x_m + geometry.standoff_m) / c
    dt_cap = 2.0 * (geometry.length_m + geometry.standoff_m) / c

    total_n = pre_roll + len(sweep.waveform) + int(0.15 * fs)
    tx = np.zeros(total_n, dtype=np.float64)
    tx[pre_roll : pre_roll + len(sweep.waveform)] = sweep.waveform

    rx = (
        0.7 * fractional_shift(tx, latency_s * fs)
        + 0.2 * fractional_shift(tx, (latency_s + dt_target) * fs)
        + 0.25 * fractional_shift(tx, (latency_s + dt_cap) * fs)
    )
    dec = deconvolve_sweep(rx, sweep, local_pre_roll_samples=pre_roll, bandpass_hz=(1000.0, 6000.0))
    assert abs(dec.direct_time_s - latency_s) < 2.0 / fs

    # Verify cap anchor maps exactly to L and entrance maps to 0 (no double subtraction of S)
    t_cap = latency_s + dt_cap
    t_entrance = latency_s + 2.0 * geometry.standoff_m / c
    assert time_to_range_m(t_cap, geometry, t_cap_s=t_cap) == pytest.approx(geometry.length_m, abs=1e-9)
    assert time_to_range_m(t_entrance, geometry, t_cap_s=t_cap) == pytest.approx(0.0, abs=1e-9)

    # Check recovered echo peak relative to direct maps to target_x_m
    ir_win, rel_t = crop_around_direct(dec, pre_s=0.005, post_s=0.030)
    t_cap_rel = dt_cap
    dist_m = time_to_range_m(rel_t, geometry, t_cap_s=t_cap_rel)
    mask = (dist_m >= 0.40) & (dist_m <= 0.70)
    idx_sub = np.flatnonzero(mask)
    est_x_m = float(dist_m[idx_sub[np.argmax(np.abs(ir_win[idx_sub]))]])
    assert abs(est_x_m - target_x_m) < 0.015  # within 1.5 cm


def test_ess_self_convolution_alignment_and_harmonic_separation() -> None:
    """Verify ESS self-convolution zero-lag reference and negative-lag 2nd/3rd harmonic separation."""
    exc = ExcitationConfig(
        method="ess", sample_rate_hz=48000, f_start_hz=1000.0, f_end_hz=6000.0, duration_s=0.8, pre_roll_s=0.22, repetitions=1
    )
    sweep = generate_ess(exc)
    assert sweep.self_conv_peak == pytest.approx(1.0, abs=1e-4)
    assert sweep.k_rate is not None

    # Create nonlinear distorted sweep with 2nd and 3rd harmonics
    pre_roll = int(round(0.22 * exc.sample_rate_hz))
    post_roll = int(round(0.20 * exc.sample_rate_hz))
    y = np.zeros(pre_roll + len(sweep.waveform) + post_roll, dtype=np.float64)
    x = sweep.waveform
    y[pre_roll : pre_roll + len(x)] = x + 0.15 * (x**2) + 0.12 * (x**3)

    y_lin = np.zeros(pre_roll + len(sweep.waveform) + post_roll, dtype=np.float64)
    y_lin[pre_roll : pre_roll + len(x)] = x
    dec_lin = deconvolve_sweep(y_lin, sweep, local_pre_roll_samples=pre_roll, bandpass_hz=None)

    dec = deconvolve_sweep(y, sweep, local_pre_roll_samples=pre_roll, bandpass_hz=None)
    assert abs(dec.direct_time_s) < 1e-4
    # 2nd and 3rd harmonic arrivals must appear at negative lags -K*ln(2) and -K*ln(3)
    assert dec.harmonics.h2_lag_s is not None and dec.harmonics.h2_lag_s < -0.25
    assert dec.harmonics.h3_lag_s is not None and dec.harmonics.h3_lag_s < dec.harmonics.h2_lag_s
    assert dec.harmonics.h2_ratio_db is not None and dec_lin.harmonics.h2_ratio_db is not None
    assert dec.harmonics.h3_ratio_db is not None and dec_lin.harmonics.h3_ratio_db is not None
    assert dec.harmonics.h2_ratio_db > dec_lin.harmonics.h2_ratio_db + 40.0
    assert dec.harmonics.h3_ratio_db > dec_lin.harmonics.h3_ratio_db + 40.0

    # Very short sweep triggers overlap limitation warning
    short_exc = ExcitationConfig(
        method="ess", sample_rate_hz=48000, f_start_hz=1000.0, f_end_hz=6000.0, duration_s=0.10, pre_roll_s=0.20, repetitions=1
    )
    short_sweep = generate_ess(short_exc)
    y_short = np.zeros(pre_roll + len(short_sweep.waveform) + post_roll, dtype=np.float64)
    y_short[pre_roll : pre_roll + len(short_sweep.waveform)] = short_sweep.waveform
    dec_short = deconvolve_sweep(y_short, short_sweep, local_pre_roll_samples=pre_roll, bandpass_hz=None)
    assert dec_short.harmonics.overlap_warning is not None


def test_fractional_delay_alignment_improves_over_integer_alignment() -> None:
    """Verify fractional shift sign, gain fit on direct window, and better cancellation than integer shift."""
    fs = 48000
    n = 1200
    t = (np.arange(n) - 240) / fs
    # Bandlimited pulse for loud direct path at t=0 + weak echo at t=4.2 ms
    direct = np.exp(-0.5 * (t / 0.00025) ** 2) * np.cos(2 * np.pi * 3200.0 * t)
    echo_t = t - 0.0042
    weak_echo = 0.06 * np.exp(-0.5 * (echo_t / 0.00025) ** 2) * np.cos(2 * np.pi * 3200.0 * echo_t)

    ref_ir = direct.copy()
    true_shift = 2.37  # fractional positive sample delay
    true_gain = 1.18
    rng = np.random.default_rng(7)
    sig_unchanged = true_gain * fractional_shift(ref_ir, true_shift) + rng.normal(0, 1e-4, n)
    sig_changed = true_gain * fractional_shift(ref_ir + weak_echo, true_shift) + rng.normal(0, 1e-4, n)

    direct_slice = compute_direct_window_slice(t, pre_ms=0.8, post_ms=2.0)

    # Fractional alignment
    aligned_unchanged = align_and_scale_sweep(
        sig_unchanged, t, ref_ir, direct_slice, max_shift_samples=40, fs=fs
    )
    aligned_changed = align_and_scale_sweep(
        sig_changed, t, ref_ir, direct_slice, max_shift_samples=40, fs=fs
    )

    assert aligned_unchanged.valid
    assert abs(aligned_unchanged.shift_samples - true_shift) < 0.03
    assert abs(aligned_unchanged.gain_alpha - true_gain) < 0.02

    # Compare against integer-only shift cancellation
    int_shift = round(true_shift)
    int_aligned = np.roll(sig_unchanged, -int_shift) / true_gain
    int_resid = np.linalg.norm(int_aligned[direct_slice] - ref_ir[direct_slice])
    frac_resid = np.linalg.norm(aligned_unchanged.ir_scaled[direct_slice] - ref_ir[direct_slice])
    assert frac_resid < 0.15 * int_resid
    assert aligned_unchanged.cancellation_db > 30.0

    # Weak echo survives differential subtraction on changed trial
    delta = aligned_changed.ir_scaled - ref_ir
    echo_mask = (t >= 0.0035) & (t <= 0.0050)
    assert float(np.max(np.abs(delta[echo_mask]))) > 0.04


def test_same_level_sweep_drift_stable_vs_attenuating() -> None:
    """Verify pre-normalization raw amplitude drift check does not claim confirmed AEC."""
    stable = compute_sweep_drift([0.50, 0.49, 0.51, 0.50, 0.495], noise_floor=0.001)
    assert stable.warning is None
    assert stable.drift_db is not None and abs(stable.drift_db) < 0.5

    attenuating = compute_sweep_drift([0.50, 0.44, 0.39, 0.35, 0.31], noise_floor=0.001)
    assert attenuating.drift_db is not None and attenuating.drift_db < -3.0
    assert attenuating.warning is not None
    assert "possible" in attenuating.warning.lower()
    assert "not confirmed aec" in attenuating.warning.lower()


def test_reverberation_annotation_with_and_without_standoff_and_no_double_s_subtraction() -> None:
    """Test x1=45 cm: p=0 -> x2=90 cm, and S=30 cm (p=-30 cm) -> x2=120 cm, preserving secondary peaks."""
    det_cfg = DetectionConfig()
    # Case A: S=0 cm, x1=45 cm, x2=90 cm inside L=140 cm pipe
    geom_no_s = PipeGeometry(length_cm=140.0, inner_diameter_mm=25.0, standoff_cm=0.0, temperature_c=20.0)
    exc = ExcitationConfig(method="ess", sample_rate_hz=48000, f_start_hz=1000.0, f_end_hz=6000.0, duration_s=0.5, repetitions=5)
    sweep, sched, y_open, y_cap, y_scan = synthesize_open_cap_scan_suite(
        geometry=geom_no_s,
        excitation=exc,
        obstruction_cm=45.0,
        obstruction_amplitude=0.18,
        include_reverberations=True,
        reverberation_planes=("entrance",),
        noise_std=0.001,
        seed=201,
    )
    open_agg, _ = process_sweep_segments(segment_continuous_recording(y_open, sched), sweep, det_cfg)
    cap_agg, _ = process_sweep_segments(segment_continuous_recording(y_cap, sched), sweep, det_cfg, ref_ir=open_agg.h_median)
    scan_agg, _ = process_sweep_segments(segment_continuous_recording(y_scan, sched), sweep, det_cfg, ref_ir=open_agg.h_median)

    cap_delta = np.abs(cap_agg.h_median - open_agg.h_median)
    far_mask = (open_agg.time_s > 0.005) & (open_agg.time_s < 0.015)
    idx_far = np.flatnonzero(far_mask)
    t_cap_s = float(open_agg.time_s[idx_far[np.argmax(cap_delta[idx_far])]])

    res_a = analyze_scan(
        scan_id="reverb_a",
        mode="synthetic",
        scan_agg=scan_agg,
        h_base=open_agg.h_median,
        baseline_mad=open_agg.mad,
        geometry=geom_no_s,
        excitation=exc,
        det_cfg=det_cfg,
        t_cap_s=t_cap_s,
        cap_reference_valid=True,
    )
    assert res_a.dsp_status == "anomaly_detected"
    assert res_a.estimated_location_cm is not None and abs(res_a.estimated_location_cm - 45.0) < 3.0
    reverb_peaks_a = [c for c in res_a.candidate_peaks if c.label == "possible_reverberation_multiple"]
    assert any(abs(c.distance_cm - 90.0) < 4.5 for c in reverb_peaks_a)

    # Case B: S=30 cm, L=160 cm, x1=45 cm -> standoff plane p=-30 cm predicts x2 = 2*45 + 30 = 120 cm
    geom_s = PipeGeometry(length_cm=160.0, inner_diameter_mm=25.0, standoff_cm=30.0, temperature_c=20.0)
    sweep_b, sched_b, y_open_b, y_cap_b, y_scan_b = synthesize_open_cap_scan_suite(
        geometry=geom_s,
        excitation=exc,
        obstruction_cm=45.0,
        obstruction_amplitude=0.18,
        include_reverberations=True,
        reverberation_planes=("standoff",),
        noise_std=0.001,
        seed=202,
    )
    open_b, _ = process_sweep_segments(segment_continuous_recording(y_open_b, sched_b), sweep_b, det_cfg)
    cap_b, _ = process_sweep_segments(segment_continuous_recording(y_cap_b, sched_b), sweep_b, det_cfg, ref_ir=open_b.h_median)
    scan_b, _ = process_sweep_segments(segment_continuous_recording(y_scan_b, sched_b), sweep_b, det_cfg, ref_ir=open_b.h_median)

    cap_delta_b = np.abs(cap_b.h_median - open_b.h_median)
    far_mask_b = (open_b.time_s > 0.007) & (open_b.time_s < 0.018)
    idx_far_b = np.flatnonzero(far_mask_b)
    t_cap_b = float(open_b.time_s[idx_far_b[np.argmax(cap_delta_b[idx_far_b])]])

    res_b = analyze_scan(
        scan_id="reverb_b",
        mode="synthetic",
        scan_agg=scan_b,
        h_base=open_b.h_median,
        baseline_mad=open_b.mad,
        geometry=geom_s,
        excitation=exc,
        det_cfg=det_cfg,
        t_cap_s=t_cap_b,
        cap_reference_valid=True,
    )
    # Primary MUST be near 45 cm (NOT 15 cm from double-subtracting S=30 cm!)
    assert res_b.dsp_status == "anomaly_detected"
    assert res_b.estimated_location_cm is not None and abs(res_b.estimated_location_cm - 45.0) < 3.0
    reverb_peaks_b = [c for c in res_b.candidate_peaks if c.label == "possible_reverberation_multiple"]
    assert any(abs(c.distance_cm - 120.0) < 5.0 for c in reverb_peaks_b)


def test_arbitrary_latency_shift_and_echo_polarity_preservation() -> None:
    """Verify stable recovery across large latency shifts and preserved positive/negative echo signs."""
    geom = PipeGeometry(length_cm=120.0, inner_diameter_mm=25.0, standoff_cm=0.0, temperature_c=20.0)
    exc = ExcitationConfig(method="ess", sample_rate_hz=48000, f_start_hz=1000.0, f_end_hz=6000.0, duration_s=0.5, repetitions=5)
    det_cfg = DetectionConfig()

    for sign in (+1.0, -1.0):
        sweep, sched, y_open, y_cap, y_scan = synthesize_open_cap_scan_suite(
            geometry=geom,
            excitation=exc,
            obstruction_cm=58.0,
            obstruction_amplitude=sign * 0.16,
            latency_open_ms=6.5,
            latency_cap_ms=28.3,
            latency_scan_ms=41.7,
            noise_std=0.001,
            seed=300 if sign > 0 else 301,
        )
        open_agg, _ = process_sweep_segments(segment_continuous_recording(y_open, sched), sweep, det_cfg)
        cap_agg, _ = process_sweep_segments(segment_continuous_recording(y_cap, sched), sweep, det_cfg, ref_ir=open_agg.h_median)
        scan_agg, _ = process_sweep_segments(segment_continuous_recording(y_scan, sched), sweep, det_cfg, ref_ir=open_agg.h_median)

        far_mask = (open_agg.time_s > 0.004) & (open_agg.time_s < 0.012)
        idx_far = np.flatnonzero(far_mask)
        t_cap = float(open_agg.time_s[idx_far[np.argmax(np.abs(cap_agg.h_median[idx_far] - open_agg.h_median[idx_far]))]])

        res = analyze_scan(
            scan_id=f"sign_{int(sign)}",
            mode="synthetic",
            scan_agg=scan_agg,
            h_base=open_agg.h_median,
            baseline_mad=open_agg.mad,
            geometry=geom,
            excitation=exc,
            det_cfg=det_cfg,
            t_cap_s=t_cap,
            cap_reference_valid=True,
        )
        assert res.dsp_status == "anomaly_detected"
        assert res.estimated_location_cm is not None and abs(res.estimated_location_cm - 58.0) < 2.5
        primary = next(c for c in res.candidate_peaks if c.label == "primary_internal_candidate")
        assert math.copysign(1.0, primary.signed_amplitude) == sign


def test_far_end_only_change_rejected_as_internal_obstruction() -> None:
    """A large far-end differential change alone must NOT be reported as an internal obstruction."""
    geom = PipeGeometry(length_cm=110.0, inner_diameter_mm=25.0, standoff_cm=0.0, temperature_c=20.0)
    exc = ExcitationConfig(method="ess", sample_rate_hz=48000, f_start_hz=1000.0, f_end_hz=6000.0, duration_s=0.5, repetitions=5)
    det_cfg = DetectionConfig()
    sweep = generate_ess(exc)
    sched = build_playback_schedule(sweep, repetitions=5)

    y_open = synthesize_continuous_recording(
        sweep, sched, SyntheticPipeScenario(geometry=geom, far_end_amplitude=-0.10, noise_std=0.001, seed=401)
    )
    y_far_changed = synthesize_continuous_recording(
        sweep, sched, SyntheticPipeScenario(geometry=geom, far_end_amplitude=+0.22, noise_std=0.001, seed=402)
    )
    open_agg, _ = process_sweep_segments(segment_continuous_recording(y_open, sched), sweep, det_cfg)
    scan_agg, _ = process_sweep_segments(segment_continuous_recording(y_far_changed, sched), sweep, det_cfg, ref_ir=open_agg.h_median)

    t_cap = 2.0 * geom.length_m / geom.sound_speed_m_s
    res = analyze_scan(
        scan_id="far_only",
        mode="synthetic",
        scan_agg=scan_agg,
        h_base=open_agg.h_median,
        baseline_mad=open_agg.mad,
        geometry=geom,
        excitation=exc,
        det_cfg=det_cfg,
        t_cap_s=t_cap,
        cap_reference_valid=True,
    )
    assert res.dsp_status == "anomaly_suspected"
    assert res.estimated_location_cm is None
    assert any(c.region == "far_end_region" for c in res.candidate_peaks)
    assert any("far-end-only" in w.lower() for w in res.warnings)


def test_empty_pipe_and_quality_gate_failures() -> None:
    """Verify empty-pipe no-anomaly, invalid calibration, clipping, silence, and low SNR handling."""
    geom = PipeGeometry(length_cm=120.0, inner_diameter_mm=25.0, standoff_cm=0.0, temperature_c=20.0)
    exc = ExcitationConfig(method="ess", sample_rate_hz=48000, f_start_hz=1000.0, f_end_hz=6000.0, duration_s=0.5, repetitions=5)
    det_cfg = DetectionConfig()
    sweep, sched, y_open, y_cap, y_empty = synthesize_open_cap_scan_suite(
        geometry=geom, excitation=exc, obstruction_cm=None, noise_std=0.002, seed=500
    )
    open_agg, _ = process_sweep_segments(segment_continuous_recording(y_open, sched), sweep, det_cfg)
    empty_agg, _ = process_sweep_segments(segment_continuous_recording(y_empty, sched), sweep, det_cfg, ref_ir=open_agg.h_median)

    # Empty pipe -> no_detectable_anomaly
    res_empty = analyze_scan(
        scan_id="empty", mode="synthetic", scan_agg=empty_agg, h_base=open_agg.h_median,
        baseline_mad=open_agg.mad, geometry=geom, excitation=exc, det_cfg=det_cfg,
        t_cap_s=2.0 * geom.length_m / geom.sound_speed_m_s, cap_reference_valid=True,
    )
    assert res_empty.dsp_status == "no_detectable_anomaly"
    assert res_empty.estimated_location_cm is None

    # Invalid calibration -> inconclusive
    res_bad_cal = analyze_scan(
        scan_id="bad_cal", mode="synthetic", scan_agg=empty_agg, h_base=open_agg.h_median,
        baseline_mad=open_agg.mad, geometry=geom, excitation=exc, det_cfg=det_cfg,
        calibration_valid=False,
    )
    assert res_bad_cal.dsp_status == "inconclusive"

    # Clipping -> inconclusive
    res_clip = analyze_scan(
        scan_id="clip", mode="synthetic", scan_agg=empty_agg, h_base=open_agg.h_median,
        baseline_mad=open_agg.mad, geometry=geom, excitation=exc, det_cfg=det_cfg,
        raw_clipping_fraction=0.05,
    )
    assert res_clip.dsp_status == "inconclusive"

    # Silence -> inconclusive
    res_silent = analyze_scan(
        scan_id="silent", mode="synthetic", scan_agg=empty_agg, h_base=open_agg.h_median,
        baseline_mad=open_agg.mad, geometry=geom, excitation=exc, det_cfg=det_cfg,
        raw_is_silent=True,
    )
    assert res_silent.dsp_status == "inconclusive"

    # Severe noise / insufficient SNR -> inconclusive
    y_noisy = synthesize_continuous_recording(
        sweep, sched, SyntheticPipeScenario(geometry=geom, direct_amplitude=0.002, noise_std=0.05, seed=509)
    )
    noisy_agg, _ = process_sweep_segments(segment_continuous_recording(y_noisy, sched), sweep, det_cfg, ref_ir=open_agg.h_median)
    res_noisy = analyze_scan(
        scan_id="noisy", mode="synthetic", scan_agg=noisy_agg, h_base=open_agg.h_median,
        baseline_mad=open_agg.mad, geometry=geom, excitation=exc, det_cfg=det_cfg,
    )
    assert res_noisy.dsp_status == "inconclusive"


def test_continuous_repeated_ess_segmentation_matches_isolated_and_filter_before_crop() -> None:
    """Verify continuous segmentation agrees with isolated sweeps and rejects short filter segments."""
    geom = PipeGeometry(length_cm=100.0, inner_diameter_mm=25.0, standoff_cm=0.0, temperature_c=20.0)
    exc = ExcitationConfig(
        method="ess", sample_rate_hz=48000, f_start_hz=800.0, f_end_hz=3000.0, duration_s=0.4, repetitions=3
    )
    sweep = generate_excitation(exc)
    sched_cont = build_playback_schedule(sweep, repetitions=3)
    scn = SyntheticPipeScenario(
        geometry=geom,
        latency_ms=13.5,
        obstructions=[SyntheticEcho(distance_cm=50.0, amplitude=0.15)],
        harmonic_2_coeff=0.08,
        noise_std=0.0,
        per_sweep_jitter_samples=0.0,
        per_sweep_gain_jitter=0.0,
        seed=601,
    )
    y_cont = synthesize_continuous_recording(sweep, sched_cont, scn)
    segs_cont = segment_continuous_recording(y_cont, sched_cont)

    # Compare against an isolated single-sweep capture
    sched_iso = build_playback_schedule(sweep, repetitions=1)
    y_iso = synthesize_continuous_recording(sweep, sched_iso, scn)
    seg_iso = segment_continuous_recording(y_iso, sched_iso)[0]

    dec_cont = deconvolve_sweep(segs_cont[1].samples, sweep, segs_cont[1].local_pre_roll_samples, bandpass_hz=(800.0, 3000.0))
    dec_iso = deconvolve_sweep(seg_iso.samples, sweep, seg_iso.local_pre_roll_samples, bandpass_hz=(800.0, 3000.0))

    assert dec_cont.bandpass_applied and dec_iso.bandpass_applied
    assert abs(dec_cont.direct_time_s - dec_iso.direct_time_s) < 2.0 / exc.sample_rate_hz
    w_cont, _ = crop_around_direct(dec_cont, pre_s=0.004, post_s=0.020)
    w_iso, _ = crop_around_direct(dec_iso, pre_s=0.004, post_s=0.020)
    corr = float(np.dot(w_cont, w_iso) / (np.linalg.norm(w_cont) * np.linalg.norm(w_iso)))
    assert corr > 0.999


@pytest.mark.parametrize("fs", [44100, 48000])
def test_spectral_reflectogram_window_footprint_and_center_mapping(fs: int) -> None:
    """Verify STFT axes, scaled short-window footprint at 44.1/48 kHz, and window-center range mapping."""
    geom = PipeGeometry(length_cm=120.0, inner_diameter_mm=25.0, standoff_cm=0.0, temperature_c=20.0)
    c = geom.sound_speed_m_s
    t = np.arange(-240, 2400, dtype=np.float64) / fs
    target_cm = 60.0
    target_t = 2.0 * (target_cm / 100.0) / c
    # Tone burst at 3 kHz centered at target_t
    h_delta = np.exp(-0.5 * ((t - target_t) / 0.0003) ** 2) * np.sin(2.0 * np.pi * 3000.0 * (t - target_t))

    smap = compute_stft_reflectogram(
        h_delta=h_delta,
        time_s=t,
        sample_rate_hz=fs,
        time_to_distance_cm=lambda ts: time_to_range_m(ts, geom, t_cap_s=None, t_direct_s=0.0) * 100.0,
        sound_speed_m_s=c,
        nperseg_at_48k=64,
        hop=3,
        nfft=256,
    )
    # Physical window footprint should be ~22-24 cm at both 44.1 and 48 kHz
    assert 20.0 <= smap.window_footprint_cm <= 25.0
    # Unpadded frequency spacing must reflect physical window length, NOT zero-padded nfft
    assert smap.unpadded_df_hz == pytest.approx(fs / smap.nperseg, rel=1e-6)
    assert smap.unpadded_df_hz > (fs / smap.nfft) * 2.0

    # Peak in STFT power map should align near target_cm and 3 kHz
    f_idx, t_idx = np.unravel_index(int(np.argmax(smap.power_db)), smap.power_db.shape)
    assert abs(float(smap.distance_cm[t_idx]) - target_cm) < 3.5
    assert abs(float(smap.freqs_hz[f_idx]) - 3000.0) < smap.unpadded_df_hz


def test_linear_chirp_fallback_and_moderate_noise_repeatability() -> None:
    """Verify linear_chirp fallback excitation and repeatable recovery under moderate seeded noise."""
    geom = PipeGeometry(length_cm=120.0, inner_diameter_mm=25.0, standoff_cm=0.0, temperature_c=20.0)
    exc = ExcitationConfig(
        method="linear_chirp", sample_rate_hz=48000, f_start_hz=1000.0, f_end_hz=5000.0, duration_s=0.4, repetitions=5
    )
    det_cfg = DetectionConfig()
    sweep, sched, y_open, y_cap, y_scan = synthesize_open_cap_scan_suite(
        geometry=geom,
        excitation=exc,
        obstruction_cm=64.0,
        obstruction_amplitude=0.16,
        noise_std=0.008,
        seed=901,
    )
    open_agg, _ = process_sweep_segments(segment_continuous_recording(y_open, sched), sweep, det_cfg)
    cap_agg, _ = process_sweep_segments(segment_continuous_recording(y_cap, sched), sweep, det_cfg, ref_ir=open_agg.h_median)
    scan_agg, _ = process_sweep_segments(segment_continuous_recording(y_scan, sched), sweep, det_cfg, ref_ir=open_agg.h_median)

    far_mask = (open_agg.time_s > 0.004) & (open_agg.time_s < 0.012)
    idx_far = np.flatnonzero(far_mask)
    t_cap = float(open_agg.time_s[idx_far[np.argmax(np.abs(cap_agg.h_median[idx_far] - open_agg.h_median[idx_far]))]])

    res = analyze_scan(
        scan_id="linear_noisy",
        mode="synthetic",
        scan_agg=scan_agg,
        h_base=open_agg.h_median,
        baseline_mad=open_agg.mad,
        geometry=geom,
        excitation=exc,
        det_cfg=det_cfg,
        t_cap_s=t_cap,
        cap_reference_valid=True,
    )
    assert res.dsp_status == "anomaly_detected"
    assert res.estimated_location_cm is not None and abs(res.estimated_location_cm - 64.0) < 3.5
    assert res.repeatability_spread_cm is not None and res.repeatability_spread_cm <= 4.0


@pytest.mark.parametrize("obs_cm", [20.0, 25.0, 35.0])
def test_short_50cm_20mm_pipe_localization(obs_cm: float) -> None:
    """Verify 50 cm / 20 mm short pipe uses tight direct window and 1-8 kHz sweep cleanly."""
    geom = PipeGeometry(length_cm=50.0, inner_diameter_mm=20.0, standoff_cm=0.0, temperature_c=20.0)
    assert geom.first_mode_cutoff_hz > 9500.0
    exc = ExcitationConfig(
        method="ess", sample_rate_hz=48000, f_start_hz=1000.0, f_end_hz=8000.0, duration_s=0.4, repetitions=5
    )
    det_cfg = DetectionConfig.for_geometry(geom)
    assert det_cfg.direct_window_post_ms <= 0.5
    assert det_cfg.stft_nperseg_48k == 32

    sweep, sched, y_open, y_cap, y_scan = synthesize_open_cap_scan_suite(
        geometry=geom,
        excitation=exc,
        obstruction_cm=obs_cm,
        obstruction_amplitude=0.16,
        noise_std=0.002,
        seed=int(950 + obs_cm),
    )
    open_agg, _ = process_sweep_segments(segment_continuous_recording(y_open, sched), sweep, det_cfg)
    cap_agg, _ = process_sweep_segments(segment_continuous_recording(y_cap, sched), sweep, det_cfg, ref_ir=open_agg.h_median)
    scan_agg, _ = process_sweep_segments(segment_continuous_recording(y_scan, sched), sweep, det_cfg, ref_ir=open_agg.h_median)

    far_mask = (open_agg.time_s > 0.002) & (open_agg.time_s < 0.0045)
    idx_far = np.flatnonzero(far_mask)
    t_cap = float(open_agg.time_s[idx_far[np.argmax(np.abs(cap_agg.h_median[idx_far] - open_agg.h_median[idx_far]))]])

    res = analyze_scan(
        scan_id=f"short50_{int(obs_cm)}",
        mode="synthetic",
        scan_agg=scan_agg,
        h_base=open_agg.h_median,
        baseline_mad=open_agg.mad,
        geometry=geom,
        excitation=exc,
        det_cfg=det_cfg,
        t_cap_s=t_cap,
        cap_reference_valid=True,
    )
    assert res.dsp_status == "anomaly_detected"
    assert res.estimated_location_cm is not None and abs(res.estimated_location_cm - obs_cm) < 2.0


def test_fast_short_pipe_excitation_config() -> None:
    """Verify ExcitationConfig.for_geometry selects fast ~2.2 s capture for short <=75 cm pipes."""
    short_geom = PipeGeometry(length_cm=50.0, inner_diameter_mm=20.0, temperature_c=25.0)
    exc_short = ExcitationConfig.for_geometry(short_geom, sample_rate_hz=48000, repetitions=5)
    assert exc_short.duration_s == pytest.approx(0.30)
    assert exc_short.gap_s == pytest.approx(0.15)
    assert exc_short.f_end_hz <= 8000.0
    sweep = generate_excitation(exc_short)
    sched = build_playback_schedule(sweep, repetitions=5)
    total_s = len(sched.mono_reference) / exc_short.sample_rate_hz
    assert total_s < 2.6

    long_geom = PipeGeometry(length_cm=150.0, inner_diameter_mm=25.0, temperature_c=25.0)
    exc_long = ExcitationConfig.for_geometry(long_geom, sample_rate_hz=48000, repetitions=5)
    assert exc_long.duration_s == pytest.approx(0.80)


def test_occlusion_severity_full_vs_partial_blockage_and_clear() -> None:
    """Verify dual-feature occlusion severity distinguishes full blockage, partial obstruction, and clear pipe."""
    geom = PipeGeometry(length_cm=50.0, inner_diameter_mm=20.0, standoff_cm=0.0, temperature_c=25.0)
    exc = ExcitationConfig.for_geometry(geom, sample_rate_hz=48000, f_start_hz=1000.0, f_end_hz=8000.0, repetitions=5)
    det_cfg = DetectionConfig.for_geometry(geom)
    sweep = generate_excitation(exc)
    sched = build_playback_schedule(sweep, repetitions=5)

    y_open = synthesize_continuous_recording(
        sweep, sched, SyntheticPipeScenario(geometry=geom, far_end_amplitude=-0.12, noise_std=0.001, seed=1001)
    )
    y_cap = synthesize_continuous_recording(
        sweep, sched, SyntheticPipeScenario(geometry=geom, far_end_amplitude=+0.22, noise_std=0.001, seed=1002)
    )
    # Full rigid blockage: strong reflection AND strong far-end shadowing (-0.12 -> -0.01)
    y_full = synthesize_continuous_recording(
        sweep,
        sched,
        SyntheticPipeScenario(
            geometry=geom,
            far_end_amplitude=-0.01,
            obstructions=[SyntheticEcho(distance_cm=25.0, amplitude=0.20)],
            noise_std=0.001,
            seed=1003,
        ),
    )
    # Partial minor obstruction: modest reflection AND far-end echo largely survives (-0.12 -> -0.10)
    y_partial = synthesize_continuous_recording(
        sweep,
        sched,
        SyntheticPipeScenario(
            geometry=geom,
            far_end_amplitude=-0.10,
            obstructions=[SyntheticEcho(distance_cm=25.0, amplitude=0.045)],
            noise_std=0.001,
            seed=1004,
        ),
    )

    open_agg, _ = process_sweep_segments(segment_continuous_recording(y_open, sched), sweep, det_cfg)
    cap_agg, _ = process_sweep_segments(segment_continuous_recording(y_cap, sched), sweep, det_cfg, ref_ir=open_agg.h_median)
    full_agg, _ = process_sweep_segments(segment_continuous_recording(y_full, sched), sweep, det_cfg, ref_ir=open_agg.h_median)
    part_agg, _ = process_sweep_segments(segment_continuous_recording(y_partial, sched), sweep, det_cfg, ref_ir=open_agg.h_median)

    far_mask = (open_agg.time_s > 0.002) & (open_agg.time_s < 0.0045)
    idx_far = np.flatnonzero(far_mask)
    cap_diff = np.abs(cap_agg.h_median - open_agg.h_median)
    best_far = int(idx_far[np.argmax(cap_diff[idx_far])])
    t_cap = float(open_agg.time_s[best_far])
    cap_peak = float(cap_diff[best_far])

    res_full = analyze_scan(
        scan_id="occ_full", mode="synthetic", scan_agg=full_agg, h_base=open_agg.h_median,
        baseline_mad=open_agg.mad, geometry=geom, excitation=exc, det_cfg=det_cfg,
        t_cap_s=t_cap, cap_reference_valid=True, cap_peak_amplitude=cap_peak,
    )
    res_part = analyze_scan(
        scan_id="occ_part", mode="synthetic", scan_agg=part_agg, h_base=open_agg.h_median,
        baseline_mad=open_agg.mad, geometry=geom, excitation=exc, det_cfg=det_cfg,
        t_cap_s=t_cap, cap_reference_valid=True, cap_peak_amplitude=cap_peak,
    )
    assert res_full.dsp_status == "anomaly_detected"
    assert res_full.occlusion_severity == "High (Substantial Blockage)"
    assert res_full.far_end_shadowing_ratio is not None and res_full.far_end_shadowing_ratio > 0.65

    assert res_part.dsp_status == "anomaly_detected"
    assert res_part.occlusion_severity in ("Low (Minor Discontinuity)", "Moderate (Partial)")
    assert res_part.far_end_shadowing_ratio is not None and res_part.far_end_shadowing_ratio < 0.35


def test_webaudio_agc_gain_bounds_and_positive_peak_lock() -> None:
    """Verify WebAudio gain_bounds accept clean AGC-scaled sweeps and avoid false polarity flips."""
    fs = 48000
    n = 1200
    t = (np.arange(n) - 240) / fs
    direct = np.exp(-0.5 * (t / 0.00022) ** 2) * np.cos(2 * np.pi * 2800.0 * t)
    direct_slice = compute_direct_window_slice(t, pre_ms=0.45, post_ms=0.45)

    geom = PipeGeometry(length_cm=50.0, inner_diameter_mm=20.0)
    det_desktop = DetectionConfig.for_geometry(geom, webaudio=False)
    det_webaudio = DetectionConfig.for_geometry(geom, webaudio=True)

    # Simulate iOS Safari AGC reducing mic gain to 0.16x while preserving clean waveform shape
    agc_sig = 0.16 * fractional_shift(direct, 0.7)
    res_desktop = align_and_scale_sweep(
        agc_sig, t, direct, direct_slice, gain_bounds=det_desktop.gain_bounds, fs=fs
    )
    res_webaudio = align_and_scale_sweep(
        agc_sig, t, direct, direct_slice, gain_bounds=det_webaudio.gain_bounds, fs=fs
    )
    assert not res_desktop.valid  # Desktop native PortAudio keeps tight [0.5, 2.0] guard
    assert res_webaudio.valid
    assert res_webaudio.cancellation_db > 25.0

    # True polarity inversion must still be rejected
    inv_sig = -0.8 * direct
    res_inv = align_and_scale_sweep(
        inv_sig, t, direct, direct_slice, gain_bounds=det_webaudio.gain_bounds, fs=fs
    )
    assert not res_inv.valid
    assert res_inv.polarity_reversed


def test_short_pipe_partial_obstruction_not_self_masked() -> None:
    """Verify a partial echo on a 50 cm pipe does not inflate noise_sigma and hide itself."""
    geom = PipeGeometry(length_cm=50.0, inner_diameter_mm=25.0, temperature_c=25.0)
    exc = ExcitationConfig.for_geometry(geom, sample_rate_hz=48000, f_start_hz=1000.0, f_end_hz=4800.0, repetitions=5)
    det_cfg = DetectionConfig.for_geometry(geom)
    sweep = generate_excitation(exc)
    sched = build_playback_schedule(sweep, repetitions=exc.repetitions, output_channels=1)

    y_open = synthesize_continuous_recording(
        sweep, sched, SyntheticPipeScenario(geometry=geom, far_end_amplitude=-0.12, noise_std=0.0008, seed=1101)
    )
    # Slim ~9% partial obstruction in middle of 50 cm pipe (comparable to an 8-9 mm pen in 25 mm ID)
    y_pen = synthesize_continuous_recording(
        sweep,
        sched,
        SyntheticPipeScenario(
            geometry=geom,
            far_end_amplitude=-0.11,
            obstructions=[SyntheticEcho(distance_cm=22.0, amplitude=0.055)],
            noise_std=0.0008,
            seed=1102,
        ),
    )
    y_empty2 = synthesize_continuous_recording(
        sweep, sched, SyntheticPipeScenario(geometry=geom, far_end_amplitude=-0.12, noise_std=0.0008, seed=1103)
    )

    open_agg, _ = process_sweep_segments(segment_continuous_recording(y_open, sched), sweep, det_cfg)
    pen_agg, _ = process_sweep_segments(segment_continuous_recording(y_pen, sched), sweep, det_cfg, ref_ir=open_agg.h_median)
    emp_agg, _ = process_sweep_segments(segment_continuous_recording(y_empty2, sched), sweep, det_cfg, ref_ir=open_agg.h_median)

    res_pen = analyze_scan(
        scan_id="short_pen", mode="synthetic", scan_agg=pen_agg, h_base=open_agg.h_median,
        baseline_mad=open_agg.mad, geometry=geom, excitation=exc, det_cfg=det_cfg,
    )
    res_emp = analyze_scan(
        scan_id="short_empty", mode="synthetic", scan_agg=emp_agg, h_base=open_agg.h_median,
        baseline_mad=open_agg.mad, geometry=geom, excitation=exc, det_cfg=det_cfg,
    )
    assert res_pen.dsp_status == "anomaly_detected"
    assert res_pen.estimated_location_cm is not None and abs(res_pen.estimated_location_cm - 22.0) < 3.0
    assert res_emp.dsp_status == "no_detectable_anomaly"


def test_bidirectional_fusion_cross_verifies_and_recovers_far_end() -> None:
    """Verify Dual-End Fusion cross-verifies mid-pipe peaks and resolves near-exit obstructions."""
    x = np.linspace(0.0, 50.0, 201)
    # Case 1: Single mid-pipe blockage at 22 cm from End A (28 cm from End B)
    env_a = 0.0005 + 0.006 * np.exp(-0.5 * ((x - 22.0) / 2.0) ** 2)
    env_b = 0.0005 + 0.006 * np.exp(-0.5 * ((x - 28.4) / 2.0) ** 2)
    scan_a = {
        "distance_cm": x, "h_delta_envelope": env_a, "detection_threshold": 0.002,
        "near_end_exclusion_cm": 9.0, "far_end_start_cm": 43.2, "length_cm": 50.0,
        "estimated_location_cm": 22.0, "dsp_status": "anomaly_detected",
        "far_end_shadowing_ratio": 0.2, "nominal_resolution_cm": 4.5,
    }
    scan_b = {
        "distance_cm": x, "h_delta_envelope": env_b, "detection_threshold": 0.002,
        "near_end_exclusion_cm": 9.0, "far_end_start_cm": 43.2, "length_cm": 50.0,
        "estimated_location_cm": 28.4, "dsp_status": "anomaly_detected",
        "far_end_shadowing_ratio": 0.2, "nominal_resolution_cm": 4.5,
    }
    scan_a.update(inspection_id="bench", capture_id="a", pipe_end="A", source_mode="synthetic", inner_diameter_mm=25.0)
    scan_b.update(inspection_id="bench", capture_id="b", pipe_end="B", source_mode="synthetic", inner_diameter_mm=25.0)
    fused = fuse_bidirectional_scans(scan_a, scan_b)
    assert fused.fusion_verdict == "cross_verified_single"
    assert fused.agreement_delta_cm is not None and fused.agreement_delta_cm < 1.0
    assert abs(fused.fused_locations_cm[0] - 21.8) < 0.5
    assert fused.dual_end_direct_coverage_pct > fused.single_end_coverage_pct

    # Case 2: Obstruction at 40 cm from End A (10 cm from End B): End A sees 37% shadowing, End B pinpoints 10 cm
    scan_a_far = {
        **scan_a,
        "h_delta_envelope": np.full_like(x, 0.0005),
        "estimated_location_cm": None,
        "dsp_status": "no_detectable_anomaly",
        "far_end_shadowing_ratio": 0.37,
    }
    scan_b_near = {
        **scan_b,
        "h_delta_envelope": 0.0005 + 0.007 * np.exp(-0.5 * ((x - 10.2) / 2.0) ** 2),
        "estimated_location_cm": 10.2,
        "dsp_status": "anomaly_detected",
    }
    fused_far = fuse_bidirectional_scans(scan_a_far, scan_b_near)
    assert fused_far.fusion_verdict == "single_end_confirmed"
    assert abs(fused_far.fused_locations_cm[0] - 39.8) < 0.5
    assert "37%" in fused_far.summary


def test_standing_wave_plateau_rejected_as_inconclusive() -> None:
    """Verify a non-localized pipe-wide standing-wave plateau never fabricates an obstruction."""
    geom = PipeGeometry(length_cm=50.0, inner_diameter_mm=25.0, temperature_c=25.0)
    exc = ExcitationConfig.for_geometry(geom, sample_rate_hz=48000, f_start_hz=1000.0, f_end_hz=4800.0, repetitions=5)
    det_cfg = DetectionConfig.for_geometry(geom)
    sweep = generate_excitation(exc)
    sched = build_playback_schedule(sweep, repetitions=exc.repetitions, output_channels=1)
    y_open = synthesize_continuous_recording(
        sweep, sched, SyntheticPipeScenario(geometry=geom, far_end_amplitude=-0.12, noise_std=0.0005, seed=1201)
    )
    open_agg, _ = process_sweep_segments(segment_continuous_recording(y_open, sched), sweep, det_cfg)
    # Inject a uniform 1.8 kHz standing wave well above detection threshold across the pipe interior
    t = open_agg.time_s
    standing = 0.04 * np.sin(2.0 * np.pi * 1800.0 * t) * ((t > 0.0004) & (t < 0.0028))
    bad_agg = type(open_agg)(
        **{**open_agg.__dict__, "h_median": open_agg.h_median + standing}
    )
    res = analyze_scan(
        scan_id="standing_wave_test", mode="synthetic", scan_agg=bad_agg,
        h_base=open_agg.h_median, baseline_mad=open_agg.mad,
        geometry=geom, excitation=exc, det_cfg=det_cfg,
    )
    assert res.dsp_status == "inconclusive"
    assert res.estimated_location_cm is None
    assert any("standing-wave" in w.lower() for w in res.warnings)







