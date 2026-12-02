"""ANTRAPHON Streamlit Instrument — Precision Live Acoustic Pipe Reflectometry."""

from __future__ import annotations

import base64
import html
import io
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import segno
import streamlit as st
from dotenv import load_dotenv

from antraphon.audio import (
    list_audio_devices,
    negotiate_audio_config,
    play_and_record,
    recommend_default_devices,
    run_two_level_selftest,
    select_calibration_channel,
)
from antraphon.calibration import (
    CalibrationSession,
    attach_cap_calibration,
    build_open_calibration,
    load_active_calibration,
    validate_calibration_compatibility,
)
from antraphon.config import DetectionConfig, ExcitationConfig, InspectionPosition, PipeGeometry
from antraphon.detection import ScanAnalysisResult, analyze_scan, fuse_bidirectional_scans
from antraphon.diagnostics import (
    build_ai_measurement_packet,
    run_multimodal_diagnostics,
)
from antraphon.dsp import process_sweep_segments
from antraphon.excitation import (
    band_advisory,
    build_playback_schedule,
    generate_excitation,
    segment_continuous_recording,
)
from antraphon.plots import (
    build_bidirectional_fusion_plot,
    build_interactive_reflectogram,
    build_interactive_xray_pipe,
    build_multi_scan_comparison,
    generate_all_scan_plots,
)
from antraphon.report import generate_inspection_report_html
from antraphon.storage import (
    FRONTIER_AI_PROMPT,
    append_verification_trial,
    create_scan_id,
    export_scan_bundle_zip,
    load_scan_capture,
    load_scan_curves,
    load_verification_log,
    replay_saved_scan,
    save_scan_artifacts,
)

load_dotenv()

APP_ROOT = Path(__file__).resolve().parent
ASSETS_LOGO = APP_ROOT / "assets" / "ANTRAPHON_Logo.png"
RUNS_DIR = APP_ROOT / "runs"


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "scan_in_progress": False,
        "last_result": None,
        "last_session": None,
        "last_plots": None,
        "last_scan_dir": None,
        "last_selftest": None,
        "ai_reports": {},
        "ai_opt_in": False,
        "iphone_mirror_enabled": True,
        "last_synced_scan_id": None,
        "flash_notice": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _qr_svg_data_uri(url: str) -> str:
    qr = segno.make(url, error="m")
    buf = io.BytesIO()
    qr.save(buf, kind="svg", scale=5, border=2, dark="#111111", light="#FFFFFF")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


def _load_archived_scan_into_state(scan_dir: Path) -> bool:
    """Load an already-computed scan (e.g. from iPhone bridge) into UI state without re-running DSP."""
    meta_path = scan_dir / "scan_metadata.json"
    if not meta_path.is_file():
        return False
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    summary = raw["summary"]
    session = CalibrationSession.from_manifest_dict(raw["calibration_manifest"])

    from antraphon.detection import CandidatePeak

    candidates = [
        CandidatePeak(
            sample_index=int(c.get("sample_index", 0)),
            time_s=float(c.get("time_s", 0.0)),
            distance_cm=float(c["distance_cm"]),
            envelope_amplitude=float(c.get("envelope_amplitude", 0.0)),
            signed_amplitude=float(c.get("signed_amplitude", 0.0)),
            prominence=float(c.get("prominence", 0.0)),
            snr_sigma=float(c.get("snr_sigma", 0.0)),
            region=c.get("region", "internal"),
            label=str(c.get("label", "")),
            sweep_agreement_fraction=c.get("sweep_agreement_fraction"),
            sweep_spread_cm=c.get("sweep_spread_cm"),
            reverberation_note=c.get("reverberation_note"),
            cap_normalized_amplitude_index=c.get("cap_normalized_amplitude_index"),
        )
        for c in summary.get("candidate_peaks", [])
    ]

    qm = dict(summary.get("quality_metrics", {}))
    curves = load_scan_curves(scan_dir)
    nom_res = float(summary.get("nominal_resolution_cm", 4.5))
    far_start_fallback = max(
        float(curves["near_end_exclusion_cm"]) + 1.0 if curves else 10.0,
        session.geometry.length_cm - max(6.0, 1.5 * nom_res),
    )
    far_start_val = (
        float(curves["far_end_start_cm"])
        if (curves and curves.get("far_end_start_cm") is not None and float(curves["far_end_start_cm"]) > 0.0)
        else far_start_fallback
    )
    result = ScanAnalysisResult(
        scan_id=str(summary["scan_id"]),
        mode=summary.get("mode", "live"),
        dsp_status=summary.get("dsp_status", "inconclusive"),
        estimated_location_cm=summary.get("estimated_location_cm"),
        nominal_resolution_cm=nom_res,
        sample_spacing_cm=0.0,
        repeatability_spread_cm=summary.get("repeatability_spread_cm"),
        calibration_valid=bool(summary.get("calibration_valid", True)),
        cap_reference_valid=bool(summary.get("cap_reference_valid", False)),
        range_origin_mode=qm.get("range_origin_mode", "direct_approximate"),
        near_end_exclusion_cm=float(curves["near_end_exclusion_cm"]) if curves else 9.0,
        far_end_start_cm=far_start_val,
        detection_threshold=float(qm.get("detection_threshold", 0.0)),
        noise_sigma=float(qm.get("noise_sigma", 0.0)),
        time_s=np.empty(0, dtype=np.float64),
        distance_cm=curves["distance_cm"] if curves else np.empty(0, dtype=np.float64),
        h_base=curves["h_base"] if curves else np.empty(0, dtype=np.float64),
        h_scan=curves["h_scan"] if curves else np.empty(0, dtype=np.float64),
        h_delta=curves["h_delta"] if curves else np.empty(0, dtype=np.float64),
        h_delta_envelope=curves["h_delta_envelope"] if curves else np.empty(0, dtype=np.float64),
        spectral_map=None,  # type: ignore[arg-type]
        candidate_peaks=candidates,
        quality_metrics=qm,
        warnings=list(summary.get("warnings", [])),
        validated_fault_classes=list(summary.get("validated_fault_classes", [])),
        occlusion_severity=summary.get("occlusion_severity") or qm.get("occlusion_severity"),
        far_end_shadowing_ratio=summary.get("far_end_shadowing_ratio"),
        capture=load_scan_capture(raw, session, scan_dir.name),
    )

    plot_names = {
        "pipe_schematic": "pipe_schematic.png",
        "diagnostic_sheet": "diagnostic_sheet.png",
        "signed_reflectogram": "signed_reflectogram.png",
        "differential_reflectogram": "differential_reflectogram.png",
        "spectral_reflectogram": "spectral_reflectogram.png",
    }
    plots = {k: scan_dir / fname for k, fname in plot_names.items() if (scan_dir / fname).is_file()}

    ai_report_path = scan_dir / "ai_report.json"
    if ai_report_path.is_file():
        st.session_state["ai_reports"][result.scan_id] = json.loads(
            ai_report_path.read_text(encoding="utf-8")
        )

    st.session_state["last_result"] = result
    st.session_state["last_session"] = session
    st.session_state["last_plots"] = plots
    st.session_state["last_scan_dir"] = scan_dir
    st.session_state["last_synced_scan_id"] = result.scan_id
    return True


def _check_and_sync_latest_scan() -> bool:
    """Check runs/latest_scan.json and load any newer scan (e.g. captured on iPhone)."""
    latest_path = RUNS_DIR / "latest_scan.json"
    if not latest_path.is_file():
        return False
    try:
        latest = json.loads(latest_path.read_text(encoding="utf-8"))
        scan_id = str(latest.get("scan_id", ""))
        if not scan_id or scan_id == st.session_state.get("last_synced_scan_id"):
            return False
        current = st.session_state.get("last_result")
        if current is not None and current.scan_id == scan_id:
            st.session_state["last_synced_scan_id"] = scan_id
            return False
        scan_dir = RUNS_DIR / latest["scan_dir"]
        return _load_archived_scan_into_state(scan_dir)
    except Exception:
        return False


def _render_iphone_companion_panel() -> None:
    has_result = st.session_state.get("last_result") is not None

    with st.expander("Use iPhone as Speaker + Mic (QR Code & Live Mirror)", expanded=not has_result):
        if st.get_option("server.address") not in ("127.0.0.1", "::1", "localhost"):
            st.info("Open the console on a loopback-only Streamlit server to view the pairing QR code.")
            return
        try:
            pairing = json.loads((RUNS_DIR / ".phone-pairing.json").read_text(encoding="utf-8"))
            phone_url = pairing["url"]
            qr_uri = _qr_svg_data_uri(f"{phone_url}/#token={pairing['token']}")
        except (OSError, ValueError, KeyError, TypeError):
            st.info("Start the phone bridge with --host set to the laptop's hotspot or Wi-Fi IPv4 address, then refresh.")
            return
        q_col, info_col = st.columns([1.0, 2.6], vertical_alignment="center")
        with q_col:
            st.markdown(
                f'<div style="background:#FFFFFF;border:1px solid #E4E4E0;border-radius:8px;padding:8px;display:inline-block;">'
                f'<img src="{qr_uri}" alt="iPhone Sensor QR" style="width:148px;height:148px;display:block;" />'
                f"</div>",
                unsafe_allow_html=True,
            )
        with info_col:
            st.markdown(f"**Scan with iPhone Camera** -> `{phone_url}`")
            st.caption(
                "1. Use the current QR code and a trusted HTTPS certificate in Safari.  \n"
                "2. Hold the iPhone speaker & mic next to the open 25 mm pipe end and tap **Calibrate** -> **Scan**.  \n"
                "3. Results mirror automatically into the desktop console."
            )
            c1, c2 = st.columns([1.4, 1.0], vertical_alignment="center")
            with c1:
                st.checkbox(
                    "Auto-mirror iPhone scans (every 2s)",
                    key="iphone_mirror_enabled",
                )
            with c2:
                if st.button("Sync Now", width="stretch"):
                    st.session_state["last_synced_scan_id"] = None
                    if _check_and_sync_latest_scan():
                        st.rerun()


@st.fragment(run_every=2)
def _live_mirror_poller() -> None:
    if not st.session_state.get("iphone_mirror_enabled", False):
        return
    if _check_and_sync_latest_scan():
        st.rerun()


def _try_load_active_calibration() -> tuple[CalibrationSession | None, str | None]:
    try:
        return load_active_calibration(RUNS_DIR), None
    except FileNotFoundError:
        return None, None
    except Exception as exc:
        return None, str(exc)


def _inject_instrument_css() -> None:
    st.markdown(
        """
        <style>
        /* Hide default Streamlit deploy chrome and top rainbow strip */
        [data-testid="stDecoration"],
        [data-testid="stToolbar"],
        #MainMenu,
        footer {
            display: none !important;
        }
        header[data-testid="stHeader"] {
            background: transparent !important;
            height: 0.5rem !important;
        }

        .block-container {
            max-width: 980px;
            padding-top: 1.75rem;
            padding-bottom: 3rem;
        }

        /* Masthead */
        .ap-masthead {
            background: #FFFFFF;
            border: 1px solid #E4E4E0;
            border-radius: 10px;
            padding: 18px 24px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 24px;
            margin-bottom: 18px;
        }
        .ap-brand {
            display: flex;
            align-items: center;
            gap: 18px;
        }
        .ap-brand img {
            height: 44px;
            width: auto;
            display: block;
        }
        .ap-divider {
            width: 1px;
            height: 30px;
            background: #E4E4E0;
        }
        .ap-tagline {
            font-size: 0.9rem;
            color: #57534E;
            letter-spacing: 0.01em;
            line-height: 1.3;
        }
        .ap-tagline strong {
            display: block;
            color: #111111;
            font-weight: 600;
            font-size: 0.92rem;
        }
        .ap-telemetry {
            text-align: right;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.76rem;
            color: #57534E;
            line-height: 1.55;
        }
        .ap-telemetry .ap-hw {
            color: #111111;
            font-weight: 600;
        }

        /* Status pill */
        .ap-status-bar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            padding: 10px 14px;
            border-radius: 8px;
            border: 1px solid #E4E4E0;
            background: #FAFAF8;
            margin-top: 8px;
            margin-bottom: 14px;
            font-size: 0.84rem;
            color: #3F3F46;
        }
        .ap-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            margin-right: 8px;
            vertical-align: middle;
        }
        .ap-dot-ready { background: #0F766E; }
        .ap-dot-idle  { background: #A1A1AA; }
        .ap-dot-warn  { background: #B45309; }
        .ap-mono {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.8rem;
            color: #52525B;
        }

        /* Result banner */
        .ap-result-banner {
            border-radius: 10px;
            padding: 16px 20px;
            border: 1px solid #E4E4E0;
            background: #FFFFFF;
            margin-top: 6px;
            margin-bottom: 16px;
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
        }
        .ap-result-banner.detected { border-left: 4px solid #B91C1C; }
        .ap-result-banner.clear    { border-left: 4px solid #0F766E; }
        .ap-result-banner.inconclusive { border-left: 4px solid #B45309; }

        .ap-result-kicker {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #71717A;
            margin-bottom: 3px;
        }
        .ap-result-title {
            font-size: 1.25rem;
            font-weight: 650;
            color: #111111;
            margin: 0;
        }
        .ap-result-value {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 1.65rem;
            font-weight: 700;
            color: #B91C1C;
        }
        .ap-result-banner.clear .ap-result-value { color: #0F766E; }
        .ap-result-banner.inconclusive .ap-result-value { color: #B45309; }

        /* Metric cards */
        .ap-metrics-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 10px;
            margin-bottom: 18px;
        }
        .ap-metric {
            background: #FFFFFF;
            border: 1px solid #E4E4E0;
            border-radius: 8px;
            padding: 12px 14px;
        }
        .ap-metric-label {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #71717A;
            margin-bottom: 4px;
        }
        .ap-metric-val {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 1.08rem;
            font-weight: 600;
            color: #111111;
        }

        /* Section labels */
        .ap-section-label {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.73rem;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: #71717A;
            margin: 18px 0 8px 0;
        }

        /* Clean button polish */
        .stButton > button {
            border-radius: 7px !important;
            font-weight: 550 !important;
            height: 42px !important;
            border: 1px solid #D4D4CE !important;
            transition: background-color 0.12s ease, border-color 0.12s ease !important;
        }
        .stButton > button[kind="secondary"] {
            background: #FFFFFF !important;
            color: #111111 !important;
        }
        .stButton > button[kind="secondary"]:hover:not(:disabled) {
            background: #F4F4F0 !important;
            border-color: #111111 !important;
        }
        .stButton > button[kind="primary"] {
            background: #111111 !important;
            color: #FFFFFF !important;
            border-color: #111111 !important;
        }
        .stButton > button[kind="primary"]:hover:not(:disabled) {
            background: #27272A !important;
            border-color: #27272A !important;
        }
        .stButton > button:disabled {
            opacity: 0.42 !important;
        }

        /* Container borders */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFFFF;
            border: 1px solid #E4E4E0 !important;
            border-radius: 10px !important;
        }

        /* Expander polish */
        div[data-testid="stExpander"] {
            background: #FFFFFF;
            border: 1px solid #E4E4E0 !important;
            border-radius: 8px !important;
        }
        div[data-testid="stExpander"] details summary p {
            font-size: 0.86rem;
            font-weight: 550;
            color: #27272A;
        }

        @media (max-width: 720px) {
            .ap-masthead { flex-direction: column; align-items: flex-start; }
            .ap-telemetry { text-align: left; }
            .ap-metrics-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _logo_data_uri() -> str | None:
    if not ASSETS_LOGO.is_file():
        return None
    b64 = base64.b64encode(ASSETS_LOGO.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _render_masthead(
    hw_line: str | None,
    spec_line: str | None,
) -> None:
    logo_uri = _logo_data_uri()
    logo_html = (
        f'<img src="{logo_uri}" alt="ANTRAPHON" />'
        if logo_uri
        else '<span style="font-weight:700;font-size:1.25rem;letter-spacing:0.12em;">ANTRAPHON</span>'
    )
    telemetry_html = ""
    if hw_line:
        safe_hw = html.escape(str(hw_line))
        safe_spec = html.escape(str(spec_line or ""))
        telemetry_html = (
            f'<div class="ap-telemetry">'
            f'<div class="ap-hw">{safe_hw}</div>'
            f"<div>{safe_spec}</div>"
            f"</div>"
        )
    st.markdown(
        f"""
        <div class="ap-masthead">
            <div class="ap-brand">
                {logo_html}
                <div class="ap-divider"></div>
                <div class="ap-tagline">
                    <strong>Listen beyond the visible.</strong>
                    Acoustic Pipe Reflectometry
                </div>
            </div>
            {telemetry_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_fusion() -> None:
    scans_root = RUNS_DIR / "scans"
    items: dict[Path, dict[str, Any]] = {}
    if scans_root.is_dir():
        for path in sorted(scans_root.iterdir(), reverse=True):
            if not (path / "curves.npz").is_file():
                continue
            try:
                packet = json.loads((path / "ai_packet.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if packet.get("source_mode") == "live" and packet.get("inspection_id") and packet.get("pipe_end") in ("A", "B"):
                items[path] = packet

    ends_a = [path for path, packet in items.items() if packet["pipe_end"] == "A"]
    if not ends_a:
        st.caption("Capture both ends with the same inspection ID to compute Dual-End Acoustic Fusion.")
        return
    col_a, col_b = st.columns(2)
    with col_a:
        dir_a = st.selectbox(
            "End A Scan", ends_a, index=None,
            format_func=lambda path: f"{items[path]['inspection_id']} · {path.name}", key="fusion_dir_a",
        )
    if dir_a is None:
        return
    inspection_id = items[dir_a]["inspection_id"]
    ends_b = [
        path for path, packet in items.items()
        if packet["pipe_end"] == "B" and packet["inspection_id"] == inspection_id
        and packet["capture_id"] != items[dir_a]["capture_id"]
    ]
    if not ends_b:
        st.caption("Capture End B with the same inspection ID.")
        return
    with col_b:
        dir_b = st.selectbox("End B Scan", ends_b, index=None, format_func=lambda path: path.name, key="fusion_dir_b")
    if dir_b is None:
        return

    def load_item(path: Path) -> dict[str, Any]:
        curves = load_scan_curves(path)
        if curves is None:
            raise ValueError(f"Missing curves for scan {path.name}.")
        packet = items[path]
        length = float(packet["pipe"]["length_cm"])
        resolution = float(packet["nominal_resolution_cm"])
        far_end_start = curves["far_end_start_cm"]
        return {
            **curves,
            **{key: packet.get(key) for key in (
                "capture_id", "source_mode", "inspection_id", "pipe_end", "estimated_location_cm",
                "dsp_status", "occlusion_severity", "far_end_shadowing_ratio",
            )},
            "length_cm": length,
            "inner_diameter_mm": packet["pipe"]["inner_diameter_mm"],
            "nominal_resolution_cm": resolution,
            "far_end_start_cm": far_end_start if far_end_start is not None else length - max(6.0, 1.5 * resolution),
        }

    try:
        fusion = fuse_bidirectional_scans(load_item(dir_a), load_item(dir_b))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Fused Location(s)", ", ".join(f"{x:.1f} cm" for x in fusion.fused_locations_cm) or "—")
        delta = fusion.agreement_delta_cm
        m2.metric("Cross-Check Δ", f"{delta:.1f} cm" if delta is not None else "—")
        m3.metric("Direct Coverage", f"{fusion.dual_end_direct_coverage_pct:.0f}%")
        m4.metric("Dual-Angle Overlap", f"{fusion.cross_verified_overlap_pct:.0f}%")
        st.info(fusion.summary)
        figure = build_bidirectional_fusion_plot(fusion, label_a=f"End A ({dir_a.name[-6:]})", label_b=f"End B ({dir_b.name[-6:]})")
        st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})
    except (OSError, KeyError, TypeError, ValueError) as exc:
        st.warning(f"Cannot fuse selected scans: {exc}")


def _render_results() -> None:
    result: ScanAnalysisResult | None = st.session_state.get("last_result")
    session: CalibrationSession | None = st.session_state.get("last_session")
    plots: dict[str, Path] | None = st.session_state.get("last_plots")
    scan_dir: Path | None = st.session_state.get("last_scan_dir")

    if result is None or session is None:
        return

    # Authoritative DSP Result Banner
    occ_txt = result.occlusion_severity or ""
    boundary_status = result.dsp_status in ("anomaly_suspected", "no_detectable_anomaly")
    near_advisory = boundary_status and occ_txt.startswith("Near-End")
    far_advisory = (
        boundary_status
        and not near_advisory
        and (
            (result.far_end_shadowing_ratio is not None and result.far_end_shadowing_ratio >= 0.20)
            or any(c.region == "far_end_region" for c in result.candidate_peaks)
        )
    )
    if result.dsp_status == "anomaly_detected" and result.estimated_location_cm is not None:
        banner_cls = "detected"
        title = "Possible Obstruction Detected"
        value_txt = f"{result.estimated_location_cm:.1f} cm"
    elif near_advisory:
        banner_cls = "inconclusive"
        title = "No Mid-Pipe Peak — Near-End Dead-Zone Activity"
        value_txt = "CHECK NEAR END"
    elif far_advisory:
        banner_cls = "inconclusive"
        title = "No Internal Peak — Far-End Attenuation Noted"
        value_txt = "CHECK FAR END"
    elif result.dsp_status == "anomaly_suspected":
        banner_cls = "inconclusive"
        title = "Possible Boundary Change"
        value_txt = "CHECK PIPE ENDS"
    elif result.dsp_status == "no_detectable_anomaly":
        banner_cls = "clear"
        title = "No Detectable Internal Anomaly"
        value_txt = "CLEAR"
    else:
        banner_cls = "inconclusive"
        title = "Inconclusive Measurement"
        value_txt = "RETRY"

    mode_label = "SYNTHETIC REPLAY" if result.mode == "replay" and result.capture and result.capture.source_mode == "synthetic" else result.mode.upper()
    safe_kicker = html.escape(
        f"{mode_label} · {result.scan_id} · {result.range_origin_mode.replace('_', ' ')}"
    )
    safe_title = html.escape(title)
    safe_val = html.escape(value_txt)
    st.markdown(
        f"""
        <div class="ap-result-banner {banner_cls}">
            <div>
                <div class="ap-result-kicker">{safe_kicker}</div>
                <div class="ap-result-title">{safe_title}</div>
            </div>
            <div class="ap-result-value">{safe_val}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    occ_str = result.occlusion_severity or ("Clear" if result.dsp_status == "no_detectable_anomaly" else "—")
    spread_str = (
        f"{result.repeatability_spread_cm:.1f} cm"
        if result.repeatability_spread_cm is not None
        else "—"
    )
    cancel_val = result.quality_metrics.get("direct_cancellation_db")
    cancel_str = f"{cancel_val:.1f} dB" if isinstance(cancel_val, (int, float)) else "—"
    kept = result.quality_metrics.get("kept_sweeps", "—")
    total = result.quality_metrics.get("total_sweeps", "—")
    safe_occ = html.escape(str(occ_str))
    safe_spread = html.escape(str(spread_str))
    safe_cancel = html.escape(str(cancel_str))
    safe_kept = html.escape(str(kept))
    safe_total = html.escape(str(total))

    st.markdown(
        f"""
        <div class="ap-metrics-grid">
            <div class="ap-metric">
                <div class="ap-metric-label">Occlusion Indicator</div>
                <div class="ap-metric-val" style="font-size:0.92rem;">{safe_occ}</div>
            </div>
            <div class="ap-metric">
                <div class="ap-metric-label">Sweep Spread</div>
                <div class="ap-metric-val">{safe_spread}</div>
            </div>
            <div class="ap-metric">
                <div class="ap-metric-label">Direct Cancellation</div>
                <div class="ap-metric-val">{safe_cancel}</div>
            </div>
            <div class="ap-metric">
                <div class="ap-metric-label">Sweeps Accepted</div>
                <div class="ap-metric-val">{safe_kept} / {safe_total}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Primary acoustic evidence inside a crisp white instrument panel
    with st.container(border=True):
        has_curves = len(result.distance_cm) > 10 and len(result.h_delta_envelope) == len(result.distance_cm)
        if has_curves:
            xray_fig = build_interactive_xray_pipe(
                distance_cm=result.distance_cm,
                h_delta_envelope=result.h_delta_envelope,
                length_cm=session.geometry.length_cm,
                near_end_exclusion_cm=result.near_end_exclusion_cm,
                dsp_status=result.dsp_status,
                estimated_location_cm=result.estimated_location_cm,
                repeatability_spread_cm=result.repeatability_spread_cm,
                occlusion_severity=result.occlusion_severity,
                detection_threshold=result.detection_threshold,
                far_end_start_cm=result.far_end_start_cm,
            )
            st.plotly_chart(xray_fig, width="stretch", config={"displayModeBar": False})
        elif plots and plots.get("pipe_schematic") and plots["pipe_schematic"].is_file():
            st.image(str(plots["pipe_schematic"]), width="stretch")

        v_tabs = st.tabs(
            [
                "Interactive Reflectogram",
                "3-Panel Diagnostic Sheet",
                "Dual-End Fusion",
                "Multi-Scan Comparison",
                "Peaks & Quality",
            ]
        )
        with v_tabs[0]:
            if has_curves:
                refl_fig = build_interactive_reflectogram(
                    distance_cm=result.distance_cm,
                    h_delta=result.h_delta,
                    h_delta_envelope=result.h_delta_envelope,
                    detection_threshold=result.detection_threshold,
                    length_cm=session.geometry.length_cm,
                    near_end_exclusion_cm=result.near_end_exclusion_cm,
                    estimated_location_cm=result.estimated_location_cm,
                )
                st.plotly_chart(refl_fig, width="stretch", config={"displayModeBar": False})
            elif plots and plots.get("differential_reflectogram") and plots["differential_reflectogram"].is_file():
                st.image(str(plots["differential_reflectogram"]), width="stretch")
        with v_tabs[1]:
            if plots and plots.get("diagnostic_sheet") and plots["diagnostic_sheet"].is_file():
                st.image(str(plots["diagnostic_sheet"]), width="stretch")
            else:
                st.caption("Composite diagnostic sheet unavailable for this scan.")
        with v_tabs[2]:
            _render_fusion()
        with v_tabs[3]:
            scans_root = RUNS_DIR / "scans"
            comparable = (
                sorted(
                    [p for p in scans_root.iterdir() if p.is_dir() and (p / "curves.npz").is_file()],
                    reverse=True,
                )
                if scans_root.is_dir()
                else []
            )
            if len(comparable) >= 2:
                picked_dirs = st.multiselect(
                    "Select scans to overlay (track obstruction movement or buildup)",
                    comparable,
                    default=comparable[:2],
                    format_func=lambda p: p.name,
                )
                if picked_dirs:
                    overlay_items: list[dict[str, Any]] = []
                    for d_path in picked_dirs:
                        cv = load_scan_curves(d_path)
                        if cv:
                            overlay_items.append(
                                {
                                    "label": d_path.name,
                                    "distance_cm": cv["distance_cm"],
                                    "h_delta_envelope": cv["h_delta_envelope"],
                                }
                            )
                    if overlay_items:
                        cmp_fig = build_multi_scan_comparison(
                            overlay_items,
                            session.geometry.length_cm,
                            near_end_exclusion_cm=result.near_end_exclusion_cm,
                        )
                        st.plotly_chart(cmp_fig, width="stretch", config={"displayModeBar": False})
            else:
                st.caption("Run at least two scans to overlay and compare acoustic signatures over time.")
        with v_tabs[4]:
            if result.candidate_peaks:
                st.dataframe(
                    [
                        {
                            "Distance (cm)": c.distance_cm,
                            "Region": c.region,
                            "Classification": c.label,
                            "Env Amp": c.envelope_amplitude,
                            "Signed Amp": c.signed_amplitude,
                            "SNR (σ)": c.snr_sigma,
                            "Agreement": c.sweep_agreement_fraction,
                            "Note": c.reverberation_note or "",
                        }
                        for c in result.candidate_peaks
                    ],
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.caption("No peaks exceeded the configured detection threshold.")
            if result.warnings:
                st.markdown("**Quality & Physics Notes**")
                for w in result.warnings:
                    st.write(f"- {w}")

    with st.expander("Field Verification Scorecard"):
        capture = result.capture
        if capture is not None and capture.source_mode == "live":
            st.caption("Record an independently measured front-face distance after the scan prediction is saved.")
            with st.form(f"verification_{capture.capture_id}"):
                is_empty = st.checkbox("Pipe was empty")
                actual_cm = st.number_input(
                    "Measured Distance (cm)", min_value=0.0,
                    max_value=float(session.geometry.length_cm), value=None, step=0.5,
                )
                note = st.text_input("Trial Note")
                submitted = st.form_submit_button("Record Trial", width="stretch")
            if submitted:
                if not is_empty and actual_cm is None:
                    st.error("Enter the measured distance or mark the pipe empty.")
                else:
                    append_verification_trial(
                        runs_dir=RUNS_DIR, scan_id=result.scan_id, dsp_status=result.dsp_status,
                        predicted_cm=result.estimated_location_cm, actual_cm=None if is_empty else actual_cm,
                        occlusion_severity=result.occlusion_severity, note=note, capture=capture,
                    )
                    st.success("Field trial recorded.")
        else:
            st.caption("Recording ground truth requires a physical capture.")

        log = load_verification_log(RUNS_DIR)
        trials = [trial for trial in log if trial.get("source_mode") == "live"]
        if trials:
            errors = [t["abs_error_cm"] for t in trials if t.get("abs_error_cm") is not None]
            empty = [t for t in trials if t["actual_cm"] is None]
            obstructed = [t for t in trials if t["actual_cm"] is not None]
            empty_decisive = [t for t in empty if t["dsp_status"] in ("anomaly_detected", "no_detectable_anomaly")]
            obstructed_decisive = [t for t in obstructed if t["dsp_status"] in ("anomaly_detected", "no_detectable_anomaly")]
            false_positives = sum(t["dsp_status"] == "anomaly_detected" for t in empty_decisive)
            misses = sum(t["dsp_status"] == "no_detectable_anomaly" for t in obstructed_decisive)
            inconclusive = sum(t["dsp_status"] == "inconclusive" for t in trials)
            suspected = sum(t["dsp_status"] == "anomaly_suspected" for t in trials)
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Physical Trials", str(len(trials)))
            s2.metric("Localization MAE", f"{np.mean(errors):.1f} cm" if errors else "—")
            s3.metric("False Positives", f"{false_positives}/{len(empty_decisive)}" if empty_decisive else "—")
            s4.metric("Misses", f"{misses}/{len(obstructed_decisive)}" if obstructed_decisive else "—")
            st.caption(
                f"Unresolved outcomes: {inconclusive} inconclusive, {suspected} boundary advisories. "
                f"Localization MAE uses {len(errors)} trials with a location and ground truth."
            )
            st.dataframe(trials, width="stretch", hide_index=True)
        if len(log) > len(trials):
            st.caption("Older entries without field provenance")
            st.dataframe([t for t in log if t.get("source_mode") != "live"], width="stretch", hide_index=True)

    # Diagnostic Summary & Out-of-Pipeline Export
    st.markdown('<div class="ap-section-label">Summary & Export</div>', unsafe_allow_html=True)
    with st.container(border=True):
        packet = build_ai_measurement_packet(result, session.geometry, session.excitation)
        cached_reports: dict[str, dict[str, Any]] = st.session_state["ai_reports"]

        cached = cached_reports.get(result.scan_id)
        if cached is None:
            rep = run_multimodal_diagnostics(
                packet=packet,
                image_paths=[],
                opt_in_external_upload=False,
            )
            cached = rep.to_dict()
            cached_reports[result.scan_id] = cached

        if scan_dir and scan_dir.is_dir():
            rep_html_path = scan_dir / "inspection_report.html"
            if not rep_html_path.is_file():
                generate_inspection_report_html(
                    packet=packet,
                    diagnostics=cached,
                    plot_paths=plots,
                    out_path=rep_html_path,
                    calibration_id=session.calibration_id,
                    audio_summary=f"{session.audio.input_name} -> {session.audio.output_name}",
                )

        c_sum, c_zip, c_rep = st.columns([2.2, 1.0, 0.9], vertical_alignment="center")
        with c_sum:
            st.write(cached["summary"])
        with c_zip:
            if scan_dir and scan_dir.is_dir():
                zip_path = export_scan_bundle_zip(scan_dir)
                st.download_button(
                    label="Export ZIP (For AI)",
                    data=zip_path.read_bytes(),
                    file_name=zip_path.name,
                    mime="application/zip",
                    type="primary",
                    width="stretch",
                    help="Includes diagnostic plots, ai_packet.json, raw WAV, HTML report, and FRONTIER_AI_PROMPT.txt.",
                )
        with c_rep:
            if scan_dir and scan_dir.is_dir():
                rep_html_path = scan_dir / "inspection_report.html"
                st.download_button(
                    label="Report (HTML)",
                    data=rep_html_path.read_bytes(),
                    file_name=f"{result.scan_id}_report.html",
                    mime="text/html",
                    width="stretch",
                )

        with st.expander("Detailed Findings & Frontier AI Prompt", expanded=False):
            d1, d2 = st.columns(2)
            with d1:
                st.markdown("**Key Observations**")
                for item in cached.get("observations", []):
                    st.write(f"- {item}")
                st.markdown("**Possible Explanations**")
                for item in cached.get("possible_explanations", []):
                    st.write(f"- {item}")
            with d2:
                st.markdown("**Limitations**")
                for item in cached.get("limitations", []):
                    st.write(f"- {item}")
                st.markdown("**Next Verification Step**")
                st.write(cached.get("recommended_next_test", ""))
            st.markdown("---")
            st.markdown(
                "**External Frontier AI Analysis** — Download the ZIP above and attach it to any multimodal frontier model with this prompt (also saved inside the ZIP as `FRONTIER_AI_PROMPT.txt`):"
            )
            st.code(FRONTIER_AI_PROMPT.strip(), language="text")


def _render_flash_notice() -> None:
    flash = st.session_state.pop("flash_notice", None)
    if flash:
        flash_level, flash_msg = flash
        if flash_level == "error":
            st.error(flash_msg)
        elif flash_level == "warning":
            st.warning(flash_msg)
        elif flash_level == "success":
            st.success(flash_msg)
        else:
            st.info(flash_msg)


def _render_replay_tools() -> None:
    scans_root = RUNS_DIR / "scans"
    saved_scans = (
        sorted(
            [p for p in scans_root.iterdir() if p.is_dir() and (p / "scan_metadata.json").is_file()],
            reverse=True,
        )
        if scans_root.is_dir()
        else []
    )
    if not saved_scans:
        return
    with st.expander("Recorded Scans"):
        r1, r2 = st.columns([3, 1], vertical_alignment="bottom")
        with r1:
            pick = st.selectbox("Replay Recorded Scan", saved_scans, format_func=lambda p: p.name)
        with r2:
            if st.button("Replay", width="stretch"):
                try:
                    result, session, raw_audio = replay_saved_scan(pick, runs_dir=RUNS_DIR)
                    assert result.capture is not None
                    out_dir = RUNS_DIR / "scans" / result.scan_id
                    plots = generate_all_scan_plots(result, session.geometry, result.capture.excitation, out_dir)
                    save_scan_artifacts(
                        RUNS_DIR,
                        result,
                        session,
                        raw_audio,
                        plot_paths=plots,
                        update_latest=False,
                    )
                    st.session_state["last_result"] = result
                    st.session_state["last_session"] = session
                    st.session_state["last_plots"] = plots
                    st.session_state["last_scan_dir"] = out_dir
                    st.session_state["flash_notice"] = ("success", f"Replayed {result.scan_id}.")
                except Exception as exc:
                    st.session_state["flash_notice"] = ("error", f"Replay failed: {exc}")
                st.rerun()


def _render_scan_workbench() -> None:
    _check_and_sync_latest_scan()
    _render_iphone_companion_panel()
    _live_mirror_poller()
    _render_results()
    _render_replay_tools()


def main() -> None:
    st.set_page_config(
        page_title="ANTRAPHON — Acoustic Pipe Reflectometry",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    _init_state()
    _inject_instrument_css()

    try:
        devices = list_audio_devices()
    except Exception as exc:
        _render_masthead(None, None)
        st.warning(f"Native audio unavailable: {exc}")
        _render_flash_notice()
        _render_scan_workbench()
        return

    inputs = [d for d in devices if d.max_input_channels > 0]
    outputs = [d for d in devices if d.max_output_channels > 0]
    if not inputs or not outputs:
        _render_masthead(None, None)
        st.warning("Native audio unavailable. Check desktop microphone and speaker permissions.")
        _render_flash_notice()
        _render_scan_workbench()
        return

    rec_in, rec_out = recommend_default_devices(devices)
    in_default_idx = next((i for i, d in enumerate(inputs) if rec_in and d.device_id == rec_in.device_id), 0)
    out_default_idx = next((i for i, d in enumerate(outputs) if rec_out and d.device_id == rec_out.device_id), 0)

    sel_in_dev = st.session_state.get("adv_in_dev", inputs[in_default_idx])
    sel_out_dev = st.session_state.get("adv_out_dev", outputs[out_default_idx])
    if sel_in_dev.device_id not in {d.device_id for d in inputs}:
        sel_in_dev = inputs[in_default_idx]
    if sel_out_dev.device_id not in {d.device_id for d in outputs}:
        sel_out_dev = outputs[out_default_idx]

    diameter_mm = float(st.session_state.get("adv_diameter_mm", 25.0))
    standoff_cm = float(st.session_state.get("adv_standoff_cm", 0.0))
    temp_c = float(st.session_state.get("adv_temp_c", 25.0))
    f_start = float(st.session_state.get("adv_f_start", 1000.0))
    f_end = float(st.session_state.get("adv_f_end", 8000.0))
    repetitions = int(st.session_state.get("adv_repetitions", 7))
    amp_dbfs = float(st.session_state.get("adv_amp_dbfs", -12.0))
    method = str(st.session_state.get("adv_method", "ess"))
    prefer_exclusive = bool(st.session_state.get("adv_exclusive", False))

    active_cal, cal_err = _try_load_active_calibration()
    calibrated_audio = active_cal.audio if active_cal is not None and active_cal.valid else None
    audio_options = {}
    if calibrated_audio and (
        (sel_in_dev.device_id, sel_in_dev.name, sel_out_dev.device_id, sel_out_dev.name)
        == (calibrated_audio.input_id, calibrated_audio.input_name, calibrated_audio.output_id, calibrated_audio.output_name)
    ):
        audio_options = {
            "preferred_input_channels": calibrated_audio.input_channels,
            "preferred_output_channels": calibrated_audio.output_channels,
            "selected_input_channel": calibrated_audio.selected_input_channel,
            "selected_output_channel": calibrated_audio.selected_output_channel,
        }
    audio_fallback_note: str | None = None
    try:
        audio_cfg, neg_warnings = negotiate_audio_config(
            input_id=sel_in_dev.device_id,
            output_id=sel_out_dev.device_id,
            prefer_exclusive=prefer_exclusive,
            **audio_options,
        )
    except Exception as exc:
        # Automatically fall back to recommended local built-in devices if a device (e.g. Continuity iPhone Mic)
        # fails Core Audio / PortAudio check (-9986), so the UI never locks the user out.
        fallback_in = inputs[in_default_idx]
        fallback_out = outputs[out_default_idx]
        try:
            audio_cfg, neg_warnings = negotiate_audio_config(
                input_id=fallback_in.device_id,
                output_id=fallback_out.device_id,
                prefer_exclusive=False,
            )
            sel_in_dev = fallback_in
            sel_out_dev = fallback_out
            st.session_state["adv_in_dev"] = fallback_in
            st.session_state["adv_out_dev"] = fallback_out
            audio_fallback_note = (
                f"Selected audio pair could not open ({exc}). "
                f"Automatically switched to {fallback_in.name} → {fallback_out.name}. "
                "For iPhone speaker + mic, open the iPhone Full-Duplex Sensor URL in Safari."
            )
        except Exception as fallback_exc:
            _render_masthead(None, None)
            st.warning(f"Native audio negotiation failed: {exc} (fallback also failed: {fallback_exc})")
            _render_flash_notice()
            _render_scan_workbench()
            return

    preview_geometry = PipeGeometry(
        length_cm=50.0,
        inner_diameter_mm=diameter_mm,
        standoff_cm=standoff_cm,
        temperature_c=temp_c,
        temperature_assumed=False,
        fixture_id="default",
    )
    preview_exc_cfg = ExcitationConfig.for_geometry(
        geometry=preview_geometry,
        sample_rate_hz=audio_cfg.sample_rate_hz,
        method=method,  # type: ignore[arg-type]
        f_start_hz=f_start,
        f_end_hz=f_end,
        repetitions=repetitions,
        amplitude_dbfs=amp_dbfs,
    )

    is_iphone_mirror = bool(
        active_cal is not None and active_cal.valid and active_cal.audio.host_api_name == "WebAudio-Safari"
    )
    if is_iphone_mirror and active_cal is not None:
        _render_masthead(
            hw_line="iPhone Full-Duplex Sensor (WebAudio) · Live Mirror",
            spec_line=(
                f"{active_cal.audio.sample_rate_hz / 1000:.1f} kHz · "
                f"{active_cal.geometry.inner_diameter_mm:.0f} mm ID · "
                f"{active_cal.excitation.f_start_hz / 1000:.1f}–{active_cal.excitation.f_end_hz / 1000:.1f} kHz "
                f"{active_cal.excitation.method.upper()} · {active_cal.geometry.temperature_c:.0f} °C"
            ),
        )
    else:
        _render_masthead(
            hw_line=f"{audio_cfg.input_name} → {audio_cfg.output_name}",
            spec_line=(
                f"{audio_cfg.sample_rate_hz / 1000:.1f} kHz · {diameter_mm:.0f} mm ID · "
                f"{preview_exc_cfg.f_start_hz / 1000:.1f}–{preview_exc_cfg.f_end_hz / 1000:.1f} kHz "
                f"{preview_exc_cfg.method.upper()} · {temp_c:.0f} °C"
            ),
        )
    if audio_fallback_note:
        st.warning(audio_fallback_note)

    # Primary Instrument Control Deck
    with st.container(border=True):
        col_len, col_cal, col_scan = st.columns([1.15, 1.4, 1.45], vertical_alignment="bottom")
        with col_len:
            default_len = float(active_cal.geometry.length_cm) if (is_iphone_mirror and active_cal is not None) else 50.0
            length_cm = st.number_input(
                "Pipe Length (cm)",
                min_value=15.0,
                max_value=1000.0,
                value=default_len,
                step=1.0,
            )

        geometry = PipeGeometry(
            length_cm=float(length_cm),
            inner_diameter_mm=diameter_mm,
            standoff_cm=standoff_cm,
            temperature_c=temp_c,
            temperature_assumed=False,
            fixture_id="default",
        )
        exc_cfg = ExcitationConfig.for_geometry(
            geometry=geometry,
            sample_rate_hz=audio_cfg.sample_rate_hz,
            method=method,  # type: ignore[arg-type]
            f_start_hz=f_start,
            f_end_hz=f_end,
            repetitions=repetitions,
            amplitude_dbfs=amp_dbfs,
        )
        det_cfg = DetectionConfig.for_geometry(geometry)

        cal_ready = False
        compat_reasons: list[str] = []
        if active_cal is not None and not is_iphone_mirror:
            compat_exc_cfg = exc_cfg
            if (
                abs(geometry.inner_diameter_mm - active_cal.geometry.inner_diameter_mm) <= 1e-3
                and f_end > geometry.plane_wave_limit_hz
                and active_cal.excitation.f_end_hz <= geometry.plane_wave_limit_hz
            ):
                compat_exc_cfg = ExcitationConfig.for_geometry(
                    geometry=geometry,
                    sample_rate_hz=audio_cfg.sample_rate_hz,
                    method=method,  # type: ignore[arg-type]
                    f_start_hz=f_start,
                    f_end_hz=active_cal.excitation.f_end_hz,
                    repetitions=repetitions,
                    amplitude_dbfs=amp_dbfs,
                )
            cal_ready, compat_reasons = validate_calibration_compatibility(
                active_cal,
                audio_cfg=audio_cfg,
                geometry=geometry,
                excitation=compat_exc_cfg,
                live_devices=devices,
            )

        busy = bool(st.session_state["scan_in_progress"])

        with col_cal:
            cal_clicked = st.button(
                "1. Calibrate Empty Pipe",
                disabled=busy,
                width="stretch",
            )
        with col_scan:
            scan_clicked = st.button(
                "2. Scan Pipe",
                type="primary",
                disabled=(busy or not cal_ready),
                width="stretch",
            )

        # Single crisp telemetry bar
        if is_iphone_mirror and active_cal is not None:
            cap_tag = " · CAP ANCHORED" if (active_cal.cap and active_cal.cap.cap_valid) else " · OPEN BASELINE"
            st.markdown(
                f'<div class="ap-status-bar">'
                f'<span><span class="ap-dot ap-dot-ready"></span>Connected via <strong>iPhone Sensor</strong> — trigger scans from Safari (results mirror here automatically).</span>'
                f'<span class="ap-mono">L={active_cal.geometry.length_cm:.0f} cm{cap_tag} · IPHONE LIVE</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
        elif cal_ready and active_cal is not None:
            cap_tag = " · CAP ANCHORED" if (active_cal.cap and active_cal.cap.cap_valid) else " · OPEN BASELINE"
            st.markdown(
                f'<div class="ap-status-bar">'
                f'<span><span class="ap-dot ap-dot-ready"></span>Baseline calibrated — place obstruction inside pipe and press <strong>2. Scan Pipe</strong>.</span>'
                f'<span class="ap-mono">L={active_cal.geometry.length_cm:.0f} cm{cap_tag}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
        elif active_cal is not None and compat_reasons:
            safe_reason = html.escape(str(compat_reasons[0]))
            st.markdown(
                f'<div class="ap-status-bar">'
                f'<span><span class="ap-dot ap-dot-warn"></span>Settings changed — recalibrate empty pipe ({safe_reason})</span>'
                f'<span class="ap-mono">RECALIBRATE</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
        elif cal_err:
            safe_cal_err = html.escape(str(cal_err))
            st.markdown(
                f'<div class="ap-status-bar">'
                f'<span><span class="ap-dot ap-dot-warn"></span>{safe_cal_err}</span>'
                f'<span class="ap-mono">CHECK BASELINE</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="ap-status-bar">'
                '<span><span class="ap-dot ap-dot-idle"></span>Keep both pipe ends open near the speaker and mic, then press <strong>1. Calibrate Empty Pipe</strong>.</span>'
                '<span class="ap-mono">UNCALIBRATED</span>'
                "</div>",
                unsafe_allow_html=True,
            )

    _render_flash_notice()

    with st.expander("Dual-End Scan Labels"):
        st.caption("Use the same inspection ID for one pipe in the same condition. Calibrate separately at each end.")
        inspection_id = st.text_input("Inspection ID", max_chars=80)
        pipe_end = st.selectbox("Pipe End", ["", "A", "B"], format_func=lambda end: end or "Unlabeled")

    # Step 1 handler: Calibrate Empty Pipe
    if cal_clicked:
        st.session_state["scan_in_progress"] = True
        try:
            exc_cfg.validate_for_geometry(geometry)
            with st.spinner("Capturing empty-pipe acoustic baseline..."):
                sweep = generate_excitation(exc_cfg)
                schedule = build_playback_schedule(
                    sweep,
                    repetitions=exc_cfg.repetitions,
                    output_channels=audio_cfg.output_channels,
                    selected_output_channel=audio_cfg.selected_output_channel,
                )
                capture = select_calibration_channel(play_and_record(schedule.playback_2d, audio_cfg))
                session, _ = build_open_calibration(
                    raw_audio=capture.raw_audio,
                    selected_mono=capture.selected_mono,
                    schedule=schedule,
                    sweep=sweep,
                    audio_cfg=capture.audio_config,
                    geometry=geometry,
                    det_cfg=det_cfg,
                    runs_dir=RUNS_DIR,
                    mode="live",
                    clip_fraction=capture.clipping_fraction,
                    is_silent=capture.is_silent,
                    stream_flags=capture.status_flags,
                    activate=True,
                )
            if not session.valid:
                st.session_state["flash_notice"] = (
                    "error",
                    "Baseline failed quality gates: " + "; ".join(session.warnings),
                )
            else:
                cancel_db = session.quality_metrics.get("median_cancellation_db", 0.0)
                st.session_state["flash_notice"] = (
                    "success",
                    f"Empty-pipe baseline calibrated ({cancel_db:.1f} dB cancellation).",
                )
        except Exception as exc:
            st.session_state["flash_notice"] = ("error", f"Calibration error: {exc}")
        finally:
            st.session_state["scan_in_progress"] = False
        st.rerun()

    # Step 2 handler: Scan Pipe
    if scan_clicked and active_cal is not None:
        st.session_state["scan_in_progress"] = True
        try:
            inspection = InspectionPosition.parse(inspection_id, pipe_end)
            with st.spinner("Playing sweep and measuring pipe reflections..."):
                scan_det_cfg = DetectionConfig.for_geometry(geometry)
                scan_exc = replace(active_cal.excitation, repetitions=repetitions, amplitude_dbfs=amp_dbfs)
                sweep = generate_excitation(scan_exc)
                schedule = build_playback_schedule(
                    sweep,
                    repetitions=scan_exc.repetitions,
                    output_channels=active_cal.audio.output_channels,
                    selected_output_channel=active_cal.audio.selected_output_channel,
                )
                capture = play_and_record(schedule.playback_2d, active_cal.audio, retry_fallback_on_duplex_error=False)
                segments = segment_continuous_recording(capture.selected_mono, schedule)
                clip_flags = [
                    bool(
                        np.mean(np.abs(s.samples) >= scan_det_cfg.clip_threshold)
                        > scan_det_cfg.max_clipping_fraction
                    )
                    for s in segments
                ]
                assert active_cal.h_base is not None and active_cal.baseline_mad is not None
                scan_agg, _ = process_sweep_segments(
                    segments=segments,
                    sweep=sweep,
                    det_cfg=scan_det_cfg,
                    ref_ir=active_cal.h_base,
                    window_post_s=active_cal.window_post_s,
                    window_pre_s=active_cal.window_pre_s,
                    clip_flags=clip_flags,
                )
                scan_id = create_scan_id("live")
                result = analyze_scan(
                    scan_id=scan_id,
                    mode="live",
                    scan_agg=scan_agg,
                    h_base=active_cal.h_base,
                    baseline_mad=active_cal.baseline_mad,
                    geometry=geometry,
                    excitation=scan_exc,
                    det_cfg=scan_det_cfg,
                    calibration_valid=active_cal.valid,
                    t_cap_s=(
                        active_cal.cap.t_cap_s
                        if (active_cal.cap and active_cal.cap.cap_valid)
                        else None
                    ),
                    cap_reference_valid=bool(active_cal.cap and active_cal.cap.cap_valid),
                    cap_peak_amplitude=(
                        active_cal.cap.cap_peak_amplitude
                        if (active_cal.cap and active_cal.cap.cap_valid)
                        else None
                    ),
                    raw_clipping_fraction=capture.clipping_fraction,
                    raw_is_silent=capture.is_silent,
                    stream_flags=capture.status_flags,
                    extra_warnings=neg_warnings + band_advisory(scan_exc, geometry),
                    baseline_temperature_c=active_cal.geometry.temperature_c,
                    inspection=inspection,
                )
                scan_session = replace(active_cal, geometry=geometry)
                scan_dir = RUNS_DIR / "scans" / scan_id
                plots = generate_all_scan_plots(result, geometry, scan_exc, scan_dir)
                save_scan_artifacts(
                    RUNS_DIR,
                    result,
                    scan_session,
                    capture.raw_audio,
                    plot_paths=plots,
                    baseline_temperature_c=active_cal.geometry.temperature_c,
                )
                st.session_state["last_result"] = result
                st.session_state["last_session"] = scan_session
                st.session_state["last_plots"] = plots
                st.session_state["last_scan_dir"] = scan_dir
        except Exception as exc:
            st.error(f"Scan error: {exc}")
        finally:
            st.session_state["scan_in_progress"] = False

    _render_scan_workbench()

    # Tucked-away Settings & Tools Drawer at the bottom
    with st.expander("Instrument Settings & Calibration Tools", expanded=False):
        st.caption("Optional overrides — defaults are pre-configured for a 50 cm × 25 mm pipe at 25 °C.")
        a1, a2 = st.columns(2)
        with a1:
            st.selectbox(
                "Input Device (Microphone)",
                inputs,
                index=next((i for i, d in enumerate(inputs) if d.device_id == sel_in_dev.device_id), in_default_idx),
                format_func=lambda d: f"[{d.device_id}] {d.name} ({d.host_api_name})",
                key="adv_in_dev",
            )
            st.number_input("Inner Diameter (mm)", 5.0, 300.0, diameter_mm, 1.0, key="adv_diameter_mm")
            st.number_input("Sweep Start (Hz)", 50.0, 6000.0, max(50.0, min(6000.0, f_start)), 50.0, key="adv_f_start")
            st.slider("Sweep Level (dBFS)", -24.0, -6.0, amp_dbfs, 1.0, key="adv_amp_dbfs")
        with a2:
            st.selectbox(
                "Output Device (Speaker)",
                outputs,
                index=next((i for i, d in enumerate(outputs) if d.device_id == sel_out_dev.device_id), out_default_idx),
                format_func=lambda d: f"[{d.device_id}] {d.name} ({d.host_api_name})",
                key="adv_out_dev",
            )
            st.number_input("Standoff Length S (cm)", 0.0, 200.0, standoff_cm, 1.0, key="adv_standoff_cm")
            st.number_input("Sweep End (Hz)", 300.0, 12000.0, max(300.0, min(12000.0, f_end)), 100.0, key="adv_f_end")
            st.slider("Sweep Repetitions", 3, 9, repetitions, key="adv_repetitions")

        t1, t2, t3 = st.columns(3)
        with t1:
            st.number_input("Room Temp (°C)", -10.0, 50.0, temp_c, 0.5, key="adv_temp_c")
        with t2:
            st.selectbox("Excitation", ["ess", "linear_chirp"], index=0 if method == "ess" else 1, key="adv_method")
        with t3:
            st.checkbox("WASAPI Exclusive (Windows)", value=prefer_exclusive, key="adv_exclusive")

        st.divider()
        tb1, tb2 = st.columns(2)
        with tb1:
            if st.button("Attach Far-End Rigid Cap Anchor", disabled=(busy or not cal_ready), width="stretch"):
                st.session_state["scan_in_progress"] = True
                try:
                    assert active_cal is not None
                    with st.spinner("Capturing far-end rigid cap reference..."):
                        sweep = generate_excitation(active_cal.excitation)
                        schedule = build_playback_schedule(
                            sweep,
                            repetitions=active_cal.excitation.repetitions,
                            output_channels=active_cal.audio.output_channels,
                            selected_output_channel=active_cal.audio.selected_output_channel,
                        )
                        capture = play_and_record(schedule.playback_2d, active_cal.audio, retry_fallback_on_duplex_error=False)
                        _, cap_data = attach_cap_calibration(
                            open_session=active_cal,
                            raw_audio=capture.raw_audio,
                            selected_mono=capture.selected_mono,
                            schedule=schedule,
                            sweep=sweep,
                            audio_cfg=active_cal.audio,
                            det_cfg=DetectionConfig.for_geometry(active_cal.geometry),
                            runs_dir=RUNS_DIR,
                            activate=True,
                        )
                    if cap_data.cap_valid:
                        st.session_state["flash_notice"] = (
                            "success",
                            f"Cap anchor locked at t_cap = {cap_data.t_cap_s * 1000:.2f} ms.",
                        )
                    else:
                        st.session_state["flash_notice"] = (
                            "warning",
                            "Cap response weak; retained open-pipe baseline without cap anchor.",
                        )
                except Exception as exc:
                    st.session_state["flash_notice"] = ("error", f"Cap calibration failed: {exc}")
                finally:
                    st.session_state["scan_in_progress"] = False
                st.rerun()

        with tb2:
            if st.button("Run Audio Self-Test (+6 dB)", disabled=busy, width="stretch"):
                st.session_state["scan_in_progress"] = True
                try:
                    with st.spinner("Testing speaker/mic linearity (-18 & -12 dBFS)..."):
                        st.session_state["last_selftest"] = run_two_level_selftest(audio_cfg, exc_cfg)
                except Exception as exc:
                    st.error(f"Self-test failed: {exc}")
                finally:
                    st.session_state["scan_in_progress"] = False

        if st.session_state.get("last_selftest") is not None:
            st.json(st.session_state["last_selftest"].to_dict())



if __name__ == "__main__":
    main()
