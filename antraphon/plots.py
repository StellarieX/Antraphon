"""Exportable Matplotlib acoustic visualizations and composite multimodal diagnostic sheet."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from antraphon.config import ExcitationConfig, PipeGeometry
from antraphon.detection import ScanAnalysisResult

MODE_BADGE_COLORS = {
    "live": ("#0F5132", "#D1E7DD"),
    "replay": ("#055160", "#CFF4FC"),
    "synthetic": ("#664D03", "#FFF3CD"),
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FAFAFA",
            "axes.edgecolor": "#CCCCCC",
            "axes.grid": True,
            "grid.color": "#E5E7EB",
            "grid.linestyle": "--",
            "grid.alpha": 0.8,
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 9.5,
        }
    )


def _add_mode_badge(fig: plt.Figure, mode: str, scan_id: str) -> None:
    fg, bg = MODE_BADGE_COLORS.get(mode, ("#333333", "#EEEEEE"))
    fig.text(
        0.99,
        0.985,
        f"MODE: {mode.upper()}  |  {scan_id}",
        ha="right",
        va="top",
        fontsize=8.5,
        fontweight="bold",
        color=fg,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": bg, "edgecolor": fg, "linewidth": 0.9},
    )


def _display_window_mask(distance_cm: np.ndarray, geometry: PipeGeometry) -> np.ndarray:
    lo = min(-10.0, -geometry.standoff_cm - 5.0)
    hi = geometry.length_cm + 20.0
    return (distance_cm >= lo) & (distance_cm <= hi)


def _draw_signed_reflectogram(
    ax: plt.Axes, result: ScanAnalysisResult, geometry: PipeGeometry
) -> None:
    use_distance = result.calibration_valid
    x_vals = result.distance_cm if use_distance else (result.time_s * 1000.0)
    mask = (
        _display_window_mask(result.distance_cm, geometry)
        if use_distance
        else ((result.time_s >= -0.002) & (result.time_s <= 0.04))
    )

    norm = max(float(np.max(np.abs(result.h_base[mask]))), float(np.max(np.abs(result.h_scan[mask]))), 1e-9)
    ax.plot(x_vals[mask], result.h_base[mask] / norm, color="#6B7280", lw=1.0, alpha=0.8, label="Empty-pipe baseline")
    ax.plot(x_vals[mask], result.h_scan[mask] / norm, color="#1D4ED8", lw=1.1, alpha=0.9, label="Current scan")

    if use_distance:
        ax.axvspan(0.0, result.near_end_exclusion_cm, color="#FDE68A", alpha=0.35, label="Near-end exclusion")
        ax.axvline(0.0, color="#111827", ls=":", lw=1.0, label="Pipe entrance (0 cm)")
        ax.axvline(geometry.length_cm, color="#DC2626", ls="--", lw=1.1, label=f"Pipe end ({geometry.length_cm:.1f} cm)")
        for cand in result.candidate_peaks:
            if cand.label == "primary_internal_candidate":
                ax.axvline(cand.distance_cm, color="#059669", ls="-", lw=1.4, label=f"Candidate ({cand.distance_cm:.1f} cm)")
            elif cand.label == "possible_reverberation_multiple":
                ax.axvline(cand.distance_cm, color="#7C3AED", ls="-.", lw=1.0, label=f"Possible multiple ({cand.distance_cm:.1f} cm)")
        ax.set_xlabel("Estimated distance from pipe entrance (cm)")
    else:
        ax.set_xlabel("Aligned delay time (ms) [uncalibrated]")

    ax.set_ylabel("Signed normalized response")
    ax.set_title("1. Signed Reflectogram (Baseline vs. Current Scan)")
    ax.set_ylim(-1.15, 1.15)
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9, ncol=2)


def _draw_differential_reflectogram(
    ax: plt.Axes, result: ScanAnalysisResult, geometry: PipeGeometry
) -> None:
    use_distance = result.calibration_valid
    x_vals = result.distance_cm if use_distance else (result.time_s * 1000.0)
    mask = (
        _display_window_mask(result.distance_cm, geometry)
        if use_distance
        else ((result.time_s >= -0.002) & (result.time_s <= 0.04))
    )

    h_d = result.h_delta[mask]
    env = result.h_delta_envelope[mask]
    # Scale consistently relative to direct peak or max differential so small echoes are legible
    peak_scale = max(float(np.max(env)), result.detection_threshold * 1.5, 1e-6)

    ax.plot(x_vals[mask], h_d, color="#2563EB", lw=0.95, alpha=0.85, label="Signed differential (h_scan - h_base)")
    ax.plot(x_vals[mask], env, color="#DC2626", lw=1.35, label="Differential envelope")
    ax.axhline(result.detection_threshold, color="#D97706", ls="--", lw=1.1, label=f"Threshold ({result.detection_threshold:.4g})")
    ax.axhline(0.0, color="#9CA3AF", lw=0.7)

    if use_distance:
        ax.axvspan(0.0, result.near_end_exclusion_cm, color="#FDE68A", alpha=0.30)
        ax.axvline(geometry.length_cm, color="#DC2626", ls="--", lw=1.0)
        if result.dsp_status == "anomaly_detected" and result.estimated_location_cm is not None:
            ax.axvline(
                result.estimated_location_cm,
                color="#059669",
                ls="-",
                lw=1.5,
                label=f"Estimated anomaly: {result.estimated_location_cm:.1f} cm",
            )
        for cand in result.candidate_peaks:
            if cand.label == "possible_reverberation_multiple":
                ax.plot(cand.distance_cm, cand.envelope_amplitude, "v", color="#7C3AED", ms=6)
                ax.annotate(
                    f"mult? {cand.distance_cm:.0f} cm",
                    xy=(cand.distance_cm, cand.envelope_amplitude),
                    xytext=(4, 5),
                    textcoords="offset points",
                    fontsize=7.5,
                    color="#7C3AED",
                )
        ax.set_xlabel("Estimated distance from pipe entrance (cm)")
    else:
        ax.set_xlabel("Aligned delay time (ms) [uncalibrated]")

    ax.set_ylabel("Differential amplitude (signed)")
    ax.set_title("2. Differential Reflectogram & Detection Envelope (Polarity shown; defect type unverified)")
    ax.set_ylim(-peak_scale * 1.2, peak_scale * 1.25)
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9, ncol=2)


def _draw_spectral_reflectogram(
    ax: plt.Axes,
    result: ScanAnalysisResult,
    geometry: PipeGeometry,
    excitation: ExcitationConfig,
    fig: plt.Figure,
) -> None:
    smap = result.spectral_map
    dist = smap.distance_cm
    freqs_khz = smap.freqs_hz / 1000.0
    f_lo_khz = excitation.f_start_hz / 1000.0
    f_hi_khz = excitation.f_end_hz / 1000.0
    f_cut_khz = geometry.first_mode_cutoff_hz / 1000.0

    # Restrict visual frequency display strictly to excitation band (+ small margin)
    f_disp_lo = max(0.0, f_lo_khz * 0.85)
    f_disp_hi = min(excitation.sample_rate_hz / 2000.0, f_hi_khz * 1.15)
    f_mask = (freqs_khz >= f_disp_lo) & (freqs_khz <= f_disp_hi)
    d_mask = (dist >= -5.0) & (dist <= geometry.length_cm + 15.0)

    if not np.any(f_mask) or not np.any(d_mask):
        ax.text(0.5, 0.5, "Insufficient STFT window coverage", ha="center", va="center", transform=ax.transAxes)
        return

    z_sub = smap.power_db[np.ix_(f_mask, d_mask)]
    mesh = ax.pcolormesh(
        dist[d_mask],
        freqs_khz[f_mask],
        z_sub,
        shading="auto",
        cmap="magma",
        vmin=-45.0,
        vmax=0.0,
    )
    cbar = fig.colorbar(mesh, ax=ax, pad=0.015)
    cbar.set_label("Relative magnitude (dB)", fontsize=8.5)

    # Mark excitation band edges & duct cutoff
    ax.axhline(f_lo_khz, color="#38BDF8", ls="--", lw=0.9, label=f"Excitation band ({f_lo_khz:.1f}-{f_hi_khz:.1f} kHz)")
    ax.axhline(f_hi_khz, color="#38BDF8", ls="--", lw=0.9)
    if f_disp_lo <= f_cut_khz <= f_disp_hi:
        ax.axhline(f_cut_khz, color="#FACC15", ls=":", lw=1.1, label=f"1st mode cutoff ({f_cut_khz:.1f} kHz)")

    ax.axvline(result.near_end_exclusion_cm, color="#FDE68A", ls="--", lw=1.0)
    ax.axvline(geometry.length_cm, color="#F87171", ls="--", lw=1.0)
    if result.dsp_status == "anomaly_detected" and result.estimated_location_cm is not None:
        ax.axvline(result.estimated_location_cm, color="#34D399", ls="-", lw=1.3)

    ax.set_xlabel("Estimated distance from pipe entrance (cm)")
    ax.set_ylabel("Frequency (kHz)")
    ax.set_title(
        f"3. Distance-Frequency Spectral Reflectogram (Hann n={smap.nperseg}, "
        f"~{smap.window_footprint_cm:.1f} cm window, unpadded df={smap.unpadded_df_hz:.0f} Hz; magnitude only)"
    )
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.85)


def plot_signed_reflectogram(
    result: ScanAnalysisResult, geometry: PipeGeometry, out_path: Path
) -> Path:
    _apply_style()
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=160)
    _draw_signed_reflectogram(ax, result, geometry)
    _add_mode_badge(fig, result.mode, result.scan_id)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_differential_reflectogram(
    result: ScanAnalysisResult, geometry: PipeGeometry, out_path: Path
) -> Path:
    _apply_style()
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=160)
    _draw_differential_reflectogram(ax, result, geometry)
    _add_mode_badge(fig, result.mode, result.scan_id)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_spectral_reflectogram(
    result: ScanAnalysisResult,
    geometry: PipeGeometry,
    excitation: ExcitationConfig,
    out_path: Path,
) -> Path:
    _apply_style()
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=160)
    _draw_spectral_reflectogram(ax, result, geometry, excitation, fig)
    _add_mode_badge(fig, result.mode, result.scan_id)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_pipe_schematic(
    result: ScanAnalysisResult, geometry: PipeGeometry, out_path: Path
) -> Path:
    """Draw a scaled horizontal pipe schematic; never displays a defect marker for inconclusive scans."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(10, 2.4), dpi=160)
    length = geometry.length_cm
    standoff = geometry.standoff_cm
    pipe_h = 0.42
    y0 = 0.28

    # Optional standoff section upstream of x=0
    if standoff > 0.0:
        ax.add_patch(
            patches.Rectangle(
                (-standoff, y0),
                standoff,
                pipe_h,
                facecolor="#E5E7EB",
                edgecolor="#6B7280",
                linestyle="--",
                linewidth=1.2,
            )
        )
        ax.text(
            -standoff / 2.0,
            y0 + pipe_h / 2.0,
            f"Standoff\n{standoff:.1f} cm",
            ha="center",
            va="center",
            fontsize=8,
            color="#374151",
        )

    # Main test pipe body [0, L]
    ax.add_patch(
        patches.Rectangle(
            (0.0, y0),
            length,
            pipe_h,
            facecolor="#F8FAFC",
            edgecolor="#111827",
            linewidth=2.0,
        )
    )

    # Near-end excluded zone
    excl_w = min(result.near_end_exclusion_cm, length)
    ax.add_patch(
        patches.Rectangle(
            (0.0, y0),
            excl_w,
            pipe_h,
            facecolor="#FDE68A",
            edgecolor="none",
            alpha=0.55,
            hatch="///",
        )
    )
    ax.text(
        excl_w / 2.0,
        y0 - 0.08,
        f"Dead zone\n(0-{excl_w:.0f} cm)",
        ha="center",
        va="top",
        fontsize=7.5,
        color="#92400E",
    )

    # Sensor icon at entrance (or standoff mouth)
    sensor_x = -standoff if standoff > 0.0 else 0.0
    ax.plot(sensor_x, y0 + pipe_h / 2.0, marker=">", color="#111827", markersize=11)
    ax.text(sensor_x, y0 + pipe_h + 0.07, "Speaker/Mic", ha="center", va="bottom", fontsize=8, fontweight="bold")

    if result.dsp_status == "anomaly_detected" and result.estimated_location_cm is not None:
        loc = result.estimated_location_cm
        spread = result.repeatability_spread_cm or 0.0
        half_band = max(spread / 2.0, 0.5)
        ax.add_patch(
            patches.Rectangle(
                (max(0.0, loc - half_band), y0),
                min(length, loc + half_band) - max(0.0, loc - half_band),
                pipe_h,
                facecolor="#FCA5A5",
                edgecolor="none",
                alpha=0.65,
            )
        )
        ax.axvline(loc, ymin=0.22, ymax=0.78, color="#B91C1C", lw=2.4)
        ax.text(
            loc,
            y0 + pipe_h + 0.07,
            f"Estimated anomaly: {loc:.1f} cm\n(spread: {spread:.1f} cm)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#B91C1C",
        )
    elif result.dsp_status == "no_detectable_anomaly":
        ax.text(
            length * 0.55,
            y0 + pipe_h / 2.0,
            "No detectable internal anomaly above threshold",
            ha="center",
            va="center",
            fontsize=9,
            color="#065F46",
            fontweight="bold",
        )
    else:
        ax.text(
            length * 0.55,
            y0 + pipe_h / 2.0,
            "INCONCLUSIVE SCAN — No location reported",
            ha="center",
            va="center",
            fontsize=9.5,
            color="#92400E",
            fontweight="bold",
        )

    ax.set_xlim(-standoff - 6.0, length + 8.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_yticks([])
    ax.set_xlabel("Distance along test pipe (cm)")
    ax.set_title(
        f"Pipe Schematic — L={length:.1f} cm, ID={geometry.inner_diameter_mm:.1f} mm "
        f"(Nominal res ~{result.nominal_resolution_cm:.1f} cm)"
    )
    ax.grid(axis="x", linestyle=":", alpha=0.6)
    ax.grid(axis="y", visible=False)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)

    _add_mode_badge(fig, result.mode, result.scan_id)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_diagnostic_sheet(
    result: ScanAnalysisResult,
    geometry: PipeGeometry,
    excitation: ExcitationConfig,
    out_path: Path,
) -> Path:
    """Assemble the three core acoustic plots into one high-resolution multimodal input sheet."""
    _apply_style()
    fig, axes = plt.subplots(3, 1, figsize=(11, 10.5), dpi=170)
    _draw_signed_reflectogram(axes[0], result, geometry)
    _draw_differential_reflectogram(axes[1], result, geometry)
    _draw_spectral_reflectogram(axes[2], result, geometry, excitation, fig)
    fig.suptitle(
        f"ANTRAPHON Diagnostic Sheet — {result.dsp_status} ({result.range_origin_mode})",
        fontsize=11.5,
        fontweight="bold",
        x=0.015,
        ha="left",
        y=0.985,
    )
    _add_mode_badge(fig, result.mode, result.scan_id)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    return out_path


def generate_all_scan_plots(
    result: ScanAnalysisResult,
    geometry: PipeGeometry,
    excitation: ExcitationConfig,
    out_dir: Path,
) -> dict[str, Path]:
    """Generate all four required plots plus the composite diagnostic sheet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    return {
        "signed_reflectogram": plot_signed_reflectogram(
            result, geometry, out_dir / "signed_reflectogram.png"
        ),
        "differential_reflectogram": plot_differential_reflectogram(
            result, geometry, out_dir / "differential_reflectogram.png"
        ),
        "spectral_reflectogram": plot_spectral_reflectogram(
            result, geometry, excitation, out_dir / "spectral_reflectogram.png"
        ),
        "pipe_schematic": plot_pipe_schematic(result, geometry, out_dir / "pipe_schematic.png"),
        "diagnostic_sheet": plot_diagnostic_sheet(
            result, geometry, excitation, out_dir / "diagnostic_sheet.png"
        ),
    }
