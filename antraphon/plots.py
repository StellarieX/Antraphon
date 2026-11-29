"""Exportable Matplotlib acoustic visualizations and composite multimodal diagnostic sheet."""

from __future__ import annotations

from pathlib import Path
from typing import Any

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
    if not np.any(mask) or len(result.h_base) == 0 or len(result.h_scan) == 0:
        ax.text(0.5, 0.5, "No reflectogram samples in display window", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("1. Signed Reflectogram (Baseline vs. Current Scan)")
        return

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
    if not np.any(mask) or len(result.h_delta_envelope) == 0:
        ax.text(0.5, 0.5, "No differential samples in display window", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("2. Differential Reflectogram & Detection Envelope (Polarity shown; defect type unverified)")
        return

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
    panel_prefix: str = "3. ",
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
        f"{panel_prefix}Distance-Frequency Spectral Reflectogram (Hann n={smap.nperseg}, "
        f"~{smap.window_footprint_cm:.1f} cm window, df={smap.unpadded_df_hz:.0f} Hz; magnitude only)",
        fontsize=9.5,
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
    _draw_spectral_reflectogram(ax, result, geometry, excitation, fig, panel_prefix="")
    _add_mode_badge(fig, result.mode, result.scan_id)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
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
            (
                "POSSIBLE BOUNDARY CHANGE — Check pipe ends"
                if result.dsp_status == "anomaly_suspected"
                else "INCONCLUSIVE SCAN — No location reported"
            ),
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


def build_interactive_xray_pipe(
    distance_cm: np.ndarray,
    h_delta_envelope: np.ndarray,
    length_cm: float,
    near_end_exclusion_cm: float,
    dsp_status: str,
    estimated_location_cm: float | None,
    repeatability_spread_cm: float | None = None,
    occlusion_severity: str | None = None,
    detection_threshold: float | None = None,
    far_end_start_cm: float | None = None,
) -> Any:
    """Build an interactive Plotly longitudinal Acoustic X-Ray view of the pipe.

    Masks the near-end dead zone and far-end margin out of internal color normalization
    and scales intensity against the detection threshold so empty or inconclusive pipes
    never show misleading red hotspots.
    """
    import plotly.graph_objects as go

    excl = min(max(0.0, near_end_exclusion_cm), length_cm)
    far_start = min(max(excl, float(far_end_start_cm)), length_cm) if far_end_start_cm is not None else length_cm
    mask = (distance_cm >= 0.0) & (distance_cm <= length_cm)
    x_grid = distance_cm[mask] if np.any(mask) else np.linspace(0.0, length_cm, 60)
    env_vals = h_delta_envelope[mask].astype(np.float64) if np.any(mask) else np.zeros_like(x_grid)

    valid_mask = (x_grid >= excl) & (x_grid <= far_start)
    norm_env = np.full_like(env_vals, np.nan, dtype=np.float64)
    if dsp_status == "inconclusive":
        # Do not paint unvalidated energy hotspots when capture gates failed
        norm_env[valid_mask] = 0.0
    elif np.any(valid_mask):
        valid_vals = env_vals[valid_mask]
        valid_peak = float(np.max(valid_vals))
        thresh_floor = (1.5 * float(detection_threshold)) if (detection_threshold and detection_threshold > 0) else 0.0
        scale = max(valid_peak, thresh_floor, 1e-9)
        norm_env[valid_mask] = np.clip(valid_vals / scale, 0.0, 1.0)

    # 2-row heatmap strip representing longitudinal internal reflection energy
    z_strip = np.vstack([norm_env, norm_env])
    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            x=x_grid,
            y=[0.2, 0.8],
            z=z_strip,
            colorscale=[
                [0.0, "#F8FAFC"],
                [0.35, "#E2E8F0"],
                [0.65, "#F59E0B"],
                [0.85, "#DC2626"],
                [1.0, "#7F1D1D"],
            ],
            zmin=0.0,
            zmax=1.0,
            showscale=True,
            colorbar={
                "title": "Echo Energy",
                "thickness": 10,
                "len": 0.85,
                "tickvals": [0.0, 0.65, 1.0],
                "ticktext": ["Quiet", "Threshold", "Strong"],
            },
            hovertemplate="Distance: %{x:.1f} cm<br>Relative echo intensity: %{z:.2f}<extra></extra>",
        )
    )

    # Near-end dead zone mask (solid neutral band so direct blast never looks like a blockage)
    if excl > 0.0:
        fig.add_shape(
            type="rect",
            x0=0.0,
            x1=excl,
            y0=0.0,
            y1=1.0,
            fillcolor="#ECECE8",
            line={"color": "#D4D4CE", "width": 1},
        )
        fig.add_annotation(
            x=excl / 2.0,
            y=0.5,
            text="Dead zone",
            showarrow=False,
            font={"size": 10, "color": "#57534E"},
        )

    # Far-end margin mask (clarifies active internal inspection window)
    if far_start < length_cm - 0.5:
        fig.add_shape(
            type="rect",
            x0=far_start,
            x1=length_cm,
            y0=0.0,
            y1=1.0,
            fillcolor="#F2F2EE",
            line={"color": "#D4D4CE", "width": 1},
        )
        fig.add_annotation(
            x=(far_start + length_cm) / 2.0,
            y=0.5,
            text="Far-end",
            showarrow=False,
            font={"size": 9.5, "color": "#57534E"},
        )

    # Pipe walls (drawn on top of heatmap & exclusion zones)
    fig.add_shape(
        type="rect",
        x0=0,
        x1=length_cm,
        y0=0.0,
        y1=1.0,
        line={"color": "#111111", "width": 2.5},
        fillcolor="rgba(0,0,0,0)",
    )

    mid_valid = (excl + far_start) / 2.0
    if dsp_status == "inconclusive":
        fig.add_annotation(
            x=mid_valid,
            y=0.5,
            text="Inconclusive capture — retry scan",
            showarrow=False,
            font={"size": 11, "color": "#B45309"},
        )
    elif dsp_status in ("no_detectable_anomaly", "anomaly_suspected"):
        is_far_advisory = dsp_status == "anomaly_suspected" or bool(occlusion_severity and occlusion_severity != "Clear")
        occ_label = occlusion_severity or "Possible boundary change"
        fig.add_annotation(
            x=mid_valid,
            y=0.5,
            text=f"{occ_label} — scan opposite end" if is_far_advisory else "Clear inspection zone",
            showarrow=False,
            font={"size": 10.5, "color": "#B45309" if is_far_advisory else "#0F766E"},
        )
    elif dsp_status == "anomaly_detected" and estimated_location_cm is not None:
        spread = repeatability_spread_cm or 0.0
        if spread > 0.2:
            fig.add_vrect(
                x0=max(excl, estimated_location_cm - spread / 2.0),
                x1=min(length_cm, estimated_location_cm + spread / 2.0),
                fillcolor="rgba(185, 28, 28, 0.16)",
                line_width=0,
            )
        fig.add_vline(
            x=estimated_location_cm,
            line_color="#B91C1C",
            line_width=2.5,
            annotation_text=f" {estimated_location_cm:.1f} cm" + (f" · {occlusion_severity}" if occlusion_severity else ""),
            annotation_position="top right",
            annotation_font={"size": 11, "color": "#B91C1C"},
        )

    fig.update_layout(
        title={
            "text": f"Acoustic X-Ray Pipe Profile (0 – {length_cm:.0f} cm)",
            "font": {"size": 13, "color": "#111111"},
            "x": 0.01,
        },
        height=195,
        margin={"l": 20, "r": 20, "t": 38, "b": 38},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        xaxis={"title": "Distance from pipe entrance (cm)", "range": [-1.0, length_cm + 1.5], "showgrid": True, "gridcolor": "#F1F1EE"},
        yaxis={"visible": False, "range": [-0.08, 1.08]},
    )
    return fig


def build_interactive_reflectogram(
    distance_cm: np.ndarray,
    h_delta: np.ndarray,
    h_delta_envelope: np.ndarray,
    detection_threshold: float,
    length_cm: float,
    near_end_exclusion_cm: float,
    estimated_location_cm: float | None = None,
) -> Any:
    """Build an interactive hoverable Plotly differential reflectogram framed to the pipe."""
    import plotly.graph_objects as go

    x_max = length_cm + 5.0
    mask = (distance_cm >= 0.0) & (distance_cm <= x_max)
    x = distance_cm[mask]
    y_signed = h_delta[mask]
    y_env = h_delta_envelope[mask]

    # Auto-scale Y to valid interior region so dead-zone leakage does not squash internal echoes
    interior_mask = (x >= max(0.0, near_end_exclusion_cm)) & (x <= length_cm + 2.0)
    interior_peak = float(np.max(y_env[interior_mask])) if np.any(interior_mask) else 0.0
    y_lim = max(interior_peak * 1.25, detection_threshold * 1.45, 1e-4)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y_signed,
            mode="lines",
            name="Signed differential",
            line={"color": "#2563EB", "width": 1.1},
            opacity=0.65,
            hovertemplate="x=%{x:.1f} cm<br>signed=%{y:.5f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y_env,
            mode="lines",
            name="Envelope",
            line={"color": "#B91C1C", "width": 1.9},
            hovertemplate="x=%{x:.1f} cm<br>envelope=%{y:.5f}<extra></extra>",
        )
    )
    fig.add_hline(
        y=detection_threshold,
        line_dash="dash",
        line_color="#B45309",
        line_width=1.2,
        annotation_text="Detection threshold",
        annotation_position="top right",
        annotation_font={"size": 10, "color": "#B45309"},
    )
    if near_end_exclusion_cm > 0:
        fig.add_vrect(
            x0=0.0,
            x1=near_end_exclusion_cm,
            fillcolor="rgba(161, 161, 170, 0.18)",
            line_width=0,
            annotation_text="Dead zone",
            annotation_position="top left",
            annotation_font={"size": 9, "color": "#57534E"},
        )
    fig.add_vline(
        x=length_cm,
        line_dash="dot",
        line_color="#71717A",
        line_width=1.2,
        annotation_text="Pipe end",
        annotation_position="top left",
        annotation_font={"size": 9, "color": "#71717A"},
    )
    if estimated_location_cm is not None:
        fig.add_vline(
            x=estimated_location_cm,
            line_color="#0F766E",
            line_width=1.8,
            annotation_text=f" {estimated_location_cm:.1f} cm",
            annotation_position="top right",
            annotation_font={"size": 10, "color": "#0F766E"},
        )

    fig.update_layout(
        title={"text": "Differential Reflectogram (Interactive)", "font": {"size": 13, "color": "#111111"}, "x": 0.01},
        height=310,
        margin={"l": 48, "r": 20, "t": 38, "b": 40},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAFAFA",
        xaxis={"title": "Distance from pipe entrance (cm)", "range": [0.0, x_max], "gridcolor": "#ECECE8"},
        yaxis={"title": "Differential amplitude", "range": [-y_lim, y_lim], "gridcolor": "#ECECE8"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "xanchor": "right", "x": 1.0},
    )
    return fig


def build_multi_scan_comparison(
    scans: list[dict[str, Any]],
    length_cm: float,
    near_end_exclusion_cm: float = 0.0,
) -> Any:
    """Overlay differential envelopes of two or more scans, scaled to the valid pipe interior."""
    import plotly.graph_objects as go

    palette = ["#111111", "#B91C1C", "#0F766E", "#2563EB"]
    x_max = length_cm + 5.0
    interior_peaks: list[float] = []
    fig = go.Figure()
    for idx, item in enumerate(scans):
        dist = np.asarray(item["distance_cm"], dtype=np.float64)
        env = np.asarray(item["h_delta_envelope"], dtype=np.float64)
        mask = (dist >= 0.0) & (dist <= x_max)
        interior = (dist >= max(0.0, near_end_exclusion_cm)) & (dist <= length_cm + 2.0)
        if np.any(interior):
            interior_peaks.append(float(np.max(env[interior])))
        color = palette[idx % len(palette)]
        fig.add_trace(
            go.Scatter(
                x=dist[mask],
                y=env[mask],
                mode="lines",
                name=str(item["label"]),
                line={"color": color, "width": 2.0 if idx == 0 else 1.7},
                hovertemplate="%{fullData.name}<br>x=%{x:.1f} cm<br>env=%{y:.5f}<extra></extra>",
            )
        )
    if near_end_exclusion_cm > 0.0:
        fig.add_vrect(
            x0=0.0,
            x1=near_end_exclusion_cm,
            fillcolor="rgba(161, 161, 170, 0.18)",
            line_width=0,
            annotation_text="Dead zone",
            annotation_position="top left",
            annotation_font={"size": 9, "color": "#57534E"},
        )
    fig.add_vline(
        x=length_cm,
        line_dash="dot",
        line_color="#71717A",
        line_width=1.1,
        annotation_text="Pipe end",
        annotation_position="top left",
        annotation_font={"size": 9, "color": "#71717A"},
    )
    y_top = max(max(interior_peaks, default=0.0) * 1.25, 1e-4)
    fig.update_layout(
        title={"text": "Multi-Scan Differential Comparison", "font": {"size": 13, "color": "#111111"}, "x": 0.01},
        height=310,
        margin={"l": 48, "r": 20, "t": 38, "b": 40},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAFAFA",
        xaxis={"title": "Distance from pipe entrance (cm)", "range": [0.0, x_max], "gridcolor": "#ECECE8"},
        yaxis={"title": "Differential envelope", "range": [0.0, y_top], "gridcolor": "#ECECE8"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "xanchor": "right", "x": 1.0},
    )
    return fig


def build_bidirectional_fusion_plot(
    fusion: Any,
    label_a: str = "End A (0 → L)",
    label_b: str = "End B flipped (L − x)",
) -> Any:
    """Plot threshold-normalized End-A, flipped End-B, and fused Dual-End acoustic profiles."""
    import plotly.graph_objects as go

    x = np.asarray(fusion.x_grid_cm, dtype=np.float64)
    va = np.asarray(fusion.valid_a_mask, dtype=bool)
    vb = np.asarray(fusion.valid_b_mask, dtype=bool)
    ya = np.where(va, fusion.norm_a, np.nan)
    yb = np.where(vb, fusion.norm_b_flipped, np.nan)
    yf = np.asarray(fusion.fused_norm, dtype=np.float64)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=ya,
            mode="lines",
            name=label_a,
            line={"color": "#2563EB", "width": 1.6, "dash": "dot"},
            hovertemplate="End A<br>x=%{x:.1f} cm<br>%{y:.2f}× threshold<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=yb,
            mode="lines",
            name=label_b,
            line={"color": "#0F766E", "width": 1.6, "dash": "dash"},
            hovertemplate="End B (flipped)<br>x=%{x:.1f} cm<br>%{y:.2f}× threshold<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=yf,
            mode="lines",
            name="Fused dual-end max",
            line={"color": "#B91C1C", "width": 2.4},
            hovertemplate="Fused<br>x=%{x:.1f} cm<br>%{y:.2f}× threshold<extra></extra>",
        )
    )
    fig.add_hline(
        y=1.0,
        line_dash="dash",
        line_color="#B45309",
        line_width=1.2,
        annotation_text="Detection threshold (1.0×)",
        annotation_position="top right",
        annotation_font={"size": 10, "color": "#B45309"},
    )
    for loc_cm in fusion.fused_locations_cm:
        fig.add_vline(
            x=loc_cm,
            line_color="#B91C1C",
            line_width=1.8,
            annotation_text=f" {loc_cm:.1f} cm",
            annotation_position="top left",
            annotation_font={"size": 10.5, "color": "#B91C1C"},
        )

    finite_vals = yf[np.isfinite(yf)]
    y_top = max(float(np.max(finite_vals)) * 1.22 if len(finite_vals) else 1.5, 1.5)
    fig.update_layout(
        title={
            "text": f"Dual-End Acoustic Fusion Profile (End-A frame: 0 – {fusion.length_cm:.0f} cm)",
            "font": {"size": 13, "color": "#111111"},
            "x": 0.01,
        },
        height=320,
        margin={"l": 48, "r": 20, "t": 38, "b": 40},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAFAFA",
        xaxis={"title": "Distance from End A (cm)", "range": [0.0, fusion.length_cm], "gridcolor": "#ECECE8"},
        yaxis={"title": "Normalized echo (× threshold)", "range": [0.0, y_top], "gridcolor": "#ECECE8"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "xanchor": "right", "x": 1.0},
    )
    return fig
