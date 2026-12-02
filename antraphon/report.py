"""Self-contained printable HTML Field Inspection Report generator for ANTRAPHON."""

from __future__ import annotations

import base64
import html
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ASSETS_LOGO = Path(__file__).resolve().parents[1] / "assets" / "ANTRAPHON_Logo.png"


def _file_to_data_uri(path: Path, mime: str = "image/png") -> str | None:
    if not path.is_file():
        return None
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value))


def generate_inspection_report_html(
    packet: dict[str, Any],
    diagnostics: dict[str, Any] | None,
    plot_paths: dict[str, Path] | None,
    out_path: Path,
    calibration_id: str | None = None,
    audio_summary: str | None = None,
) -> Path:
    """Render a self-contained, print-to-PDF-ready NDT Field Inspection Report."""
    logo_uri = _file_to_data_uri(ASSETS_LOGO)
    schematic_uri = (
        _file_to_data_uri(plot_paths["pipe_schematic"])
        if (plot_paths and "pipe_schematic" in plot_paths)
        else None
    )
    sheet_uri = (
        _file_to_data_uri(plot_paths["diagnostic_sheet"])
        if (plot_paths and "diagnostic_sheet" in plot_paths)
        else None
    )

    status = str(packet.get("dsp_status", "inconclusive"))
    loc_cm = packet.get("estimated_location_cm")
    spread_cm = packet.get("repeatability_spread_cm")
    nom_res_cm = packet.get("nominal_resolution_cm")
    occlusion = packet.get("occlusion_severity") or (
        "Clear" if status == "no_detectable_anomaly" else "Unavailable"
    )
    shadowing = packet.get("far_end_shadowing_ratio")
    pipe = packet.get("pipe", {})
    qm = packet.get("quality_metrics", {})
    band = packet.get("chirp_band_hz", [None, None])
    warnings = list(packet.get("warnings", []))
    candidates = list(packet.get("candidate_peaks", []))

    if status == "anomaly_detected" and loc_cm is not None:
        verdict_cls = "detected"
        verdict_title = "Obstruction / Discontinuity Detected"
        verdict_val = f"{float(loc_cm):.1f} cm"
    elif status == "anomaly_suspected":
        verdict_cls = "inconclusive"
        verdict_title = "Possible Obstruction or Boundary Change"
        verdict_val = "CHECK PIPE ENDS"
    elif status == "no_detectable_anomaly":
        verdict_cls = "clear"
        verdict_title = "No Detectable Internal Anomaly"
        verdict_val = "CLEAR"
    else:
        verdict_cls = "inconclusive"
        verdict_title = "Inconclusive Inspection"
        verdict_val = "RETRY REQUIRED"

    logo_html = (
        f'<img src="{logo_uri}" alt="ANTRAPHON" class="logo" />'
        if logo_uri
        else '<span class="logo-text">ANTRAPHON</span>'
    )

    cand_rows = ""
    for c in candidates:
        cand_rows += (
            "<tr>"
            f"<td>{_esc(c.get('distance_cm'))} cm</td>"
            f"<td>{_esc(c.get('region'))}</td>"
            f"<td>{_esc(c.get('label'))}</td>"
            f"<td>{_esc(c.get('snr_sigma'))} &sigma;</td>"
            f"<td>{_esc(c.get('sweep_agreement_fraction') or '—')}</td>"
            f"<td>{_esc(c.get('reverberation_note') or '—')}</td>"
            "</tr>"
        )
    if not cand_rows:
        cand_rows = '<tr><td colspan="6" class="muted">No candidate reflections exceeded the detection threshold.</td></tr>'

    diag = diagnostics or {}
    obs_html = "".join(f"<li>{_esc(x)}</li>" for x in diag.get("observations", []))
    exp_html = "".join(f"<li>{_esc(x)}</li>" for x in diag.get("possible_explanations", []))
    lim_html = "".join(f"<li>{_esc(x)}</li>" for x in diag.get("limitations", []))
    warn_html = "".join(f"<li>{_esc(w)}</li>" for w in warnings)
    diag_source = (
        f"Vision Model ({_esc(diag.get('provider'))} / {_esc(diag.get('model'))})"
        if diag.get("source") == "multimodal_api"
        else "Local Deterministic Analysis (Offline)"
    )

    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    shadow_str = f"{shadowing * 100:.0f}%" if isinstance(shadowing, (int, float)) else "—"
    spread_str = f"{spread_cm:.1f} cm" if isinstance(spread_cm, (int, float)) else "—"
    band_str = (
        f"{band[0] / 1000:.1f}&ndash;{band[1] / 1000:.1f} kHz"
        if (isinstance(band, (list, tuple)) and len(band) >= 2 and band[0] is not None and band[1] is not None)
        else "—"
    )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>ANTRAPHON Inspection Report — {_esc(packet.get('scan_id'))}</title>
<style>
  @page {{ size: A4; margin: 14mm; }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    color: #111111;
    background: #F7F7F5;
    margin: 0;
    padding: 24px;
  }}
  .page {{
    max-width: 900px;
    margin: 0 auto;
    background: #FFFFFF;
    border: 1px solid #E4E4E0;
    border-radius: 10px;
    padding: 28px 32px;
  }}
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid #E4E4E0;
    padding-bottom: 16px;
    margin-bottom: 20px;
  }}
  .logo {{ height: 40px; width: auto; }}
  .logo-text {{ font-weight: 700; letter-spacing: 0.14em; font-size: 1.2rem; }}
  .meta {{
    text-align: right;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.78rem;
    color: #57534E;
    line-height: 1.5;
  }}
  .verdict {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    border: 1px solid #E4E4E0;
    border-left: 5px solid #111111;
    border-radius: 8px;
    padding: 16px 20px;
    margin-bottom: 18px;
    background: #FAFAF8;
  }}
  .verdict.detected {{ border-left-color: #B91C1C; }}
  .verdict.clear {{ border-left-color: #0F766E; }}
  .verdict.inconclusive {{ border-left-color: #B45309; }}
  .verdict-val {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 1.75rem;
    font-weight: 700;
  }}
  .verdict.detected .verdict-val {{ color: #B91C1C; }}
  .verdict.clear .verdict-val {{ color: #0F766E; }}
  .verdict.inconclusive .verdict-val {{ color: #B45309; }}
  .kicker {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #71717A;
  }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin-bottom: 20px;
  }}
  .metric {{
    border: 1px solid #E4E4E0;
    border-radius: 7px;
    padding: 10px 12px;
  }}
  .metric .m-val {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 1.02rem;
    font-weight: 650;
    margin-top: 3px;
  }}
  h2 {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #57534E;
    border-bottom: 1px solid #ECECE8;
    padding-bottom: 6px;
    margin: 22px 0 12px 0;
  }}
  img.figure {{
    width: 100%;
    border: 1px solid #E4E4E0;
    border-radius: 6px;
    margin-bottom: 12px;
    display: block;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.84rem;
    margin-bottom: 14px;
  }}
  th, td {{
    border: 1px solid #E4E4E0;
    padding: 7px 9px;
    text-align: left;
  }}
  th {{
    background: #FAFAF8;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.74rem;
    text-transform: uppercase;
    color: #57534E;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    font-size: 0.88rem;
    line-height: 1.5;
  }}
  .muted {{ color: #71717A; }}
  ul {{ margin: 6px 0 12px 18px; padding: 0; }}
  .footer {{
    margin-top: 24px;
    padding-top: 12px;
    border-top: 1px solid #E4E4E0;
    font-size: 0.76rem;
    color: #71717A;
    display: flex;
    justify-content: space-between;
  }}
  @media print {{
    body {{ background: #FFFFFF; padding: 0; }}
    .page {{ border: none; padding: 0; }}
  }}
</style>
</head>
<body>
<div class="page">
  <div class="header">
    <div>
      {logo_html}
      <div style="font-size:0.84rem;color:#57534E;margin-top:4px;"><strong>Listen beyond the visible.</strong> &middot; Acoustic Pipe Inspection Report</div>
    </div>
    <div class="meta">
      <div><strong>Scan ID:</strong> {_esc(packet.get('scan_id'))}</div>
      <div><strong>Generated:</strong> {generated_utc}</div>
      <div><strong>Calibration:</strong> {_esc(calibration_id or 'Archived')}</div>
      <div><strong>Mode:</strong> {_esc(str(packet.get('mode', '')).upper())}</div>
      <div><strong>Capture source:</strong> {_esc(str(packet.get('source_mode') or packet.get('mode', '')).upper())}</div>
      <div><strong>Capture ID:</strong> {_esc(packet.get('capture_id') or packet.get('scan_id'))}</div>
    </div>
  </div>

  <div class="verdict {verdict_cls}">
    <div>
      <div class="kicker">Authoritative DSP Verdict &middot; {_esc(str(qm.get('range_origin_mode', '')).replace('_', ' '))}</div>
      <div style="font-size:1.25rem;font-weight:650;margin-top:3px;">{verdict_title}</div>
    </div>
    <div class="verdict-val">{verdict_val}</div>
  </div>

  <div class="grid">
    <div class="metric"><div class="kicker">Occlusion Indicator</div><div class="m-val">{_esc(occlusion)}</div></div>
    <div class="metric"><div class="kicker">Far-End Shadowing</div><div class="m-val">{shadow_str}</div></div>
    <div class="metric"><div class="kicker">Sweep Spread</div><div class="m-val">{spread_str}</div></div>
    <div class="metric"><div class="kicker">Direct Cancellation</div><div class="m-val">{_esc(qm.get('direct_cancellation_db', '—'))} dB</div></div>
  </div>

  <h2>1. Pipe &amp; Acquisition Parameters</h2>
  <table>
    <tr>
      <th>Pipe Length</th><td>{_esc(pipe.get('length_cm'))} cm</td>
      <th>Inner Diameter</th><td>{_esc(pipe.get('inner_diameter_mm'))} mm</td>
    </tr>
    <tr>
      <th>Standoff Length</th><td>{_esc(packet.get('standoff_cm'))} cm</td>
      <th>Temperature</th><td>{_esc(packet.get('temperature_c'))} &deg;C</td>
    </tr>
    <tr>
      <th>Excitation Band</th><td>{band_str} ({_esc(packet.get('sample_rate_hz'))} Hz)</td>
      <th>Nominal Resolution</th><td>~{_esc(nom_res_cm)} cm</td>
    </tr>
    <tr>
      <th>Sweeps Accepted</th><td>{_esc(qm.get('kept_sweeps', '—'))} / {_esc(qm.get('total_sweeps', '—'))} (SNR {_esc(qm.get('direct_snr_db', '—'))} dB)</td>
      <th>Audio Hardware</th><td>{_esc(audio_summary or 'Recorded acquisition metadata')}</td>
    </tr>
  </table>

  <h2>2. Acoustic Evidence</h2>
  {f'<img src="{schematic_uri}" alt="Pipe Schematic" class="figure" />' if schematic_uri else ''}
  {f'<img src="{sheet_uri}" alt="3-Panel Acoustic Diagnostic Sheet" class="figure" />' if sheet_uri else ''}

  <h2>3. Candidate Reflections</h2>
  <table>
    <thead>
      <tr><th>Distance</th><th>Region</th><th>Classification</th><th>SNR</th><th>Agreement</th><th>Reverberation Note</th></tr>
    </thead>
    <tbody>{cand_rows}</tbody>
  </table>

  <h2>4. Diagnostic Interpretation ({diag_source})</h2>
  <p style="font-size:0.92rem;line-height:1.55;"><strong>Summary:</strong> {_esc(diag.get('summary', 'No interpretation generated.'))}</p>
  <div class="two-col">
    <div>
      <strong>Observations</strong>
      <ul>{obs_html or '<li>None recorded.</li>'}</ul>
      <strong>Possible Explanations (Hypotheses)</strong>
      <ul>{exp_html or '<li>None recorded.</li>'}</ul>
    </div>
    <div>
      <strong>Limitations &amp; Uncertainties</strong>
      <ul>{lim_html or '<li>None recorded.</li>'}</ul>
      <strong>Recommended Next Verification Step</strong>
      <p>{_esc(diag.get('recommended_next_test', 'Repeat scan to confirm repeatability.'))}</p>
    </div>
  </div>

  {f'<h2>5. Signal Quality Notes</h2><ul style="font-size:0.84rem;color:#57534E;">{warn_html}</ul>' if warn_html else ''}

  <div class="footer">
    <span>ANTRAPHON Acoustic Reflectometry System</span>
    <span>Occlusion severity is an empirical acoustic indicator, not certified geometric bore sizing.</span>
  </div>
</div>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
    return out_path
