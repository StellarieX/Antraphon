"""Optional multimodal frontier-model diagnostic adapter and deterministic offline fallback."""

from __future__ import annotations

import base64
import json
import os
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from antraphon.config import ExcitationConfig, PipeGeometry
from antraphon.detection import ScanAnalysisResult

HYPOTHESES = {
    "impedance_change": "A local impedance change could contribute to a repeatable reflection.",
    "boundary_change": "A changed termination or near-end coupling could contribute to a boundary reflection.",
    "reverberation": "Secondary echoes could come from reverberation.",
    "unstable_coupling": "Fixture motion or unstable acoustic coupling could affect the measurement.",
    "capture_quality": "Clipping, weak signal, or audio processing could obscure evidence.",
}
VERIFICATION_STEPS = {
    "repeat_scan": "Repeat the scan with the fixture held fixed.",
    "check_coupling": "Check coupling and audio levels, then recalibrate and repeat the scan.",
    "inspect_pipe_ends": "Inspect the pipe ends and repeat from the opposite end if accessible.",
    "known_reference": "Check sensitivity with a known reference at a measured position.",
}
MULTIMODAL_DIAGNOSTIC_PROMPT = (
    "Inspect the acoustic plots and DSP packet to choose plausible hypotheses and a verification step. "
    "Return only a JSON object with keys hypotheses (an array of codes) and next_test (one code). "
    f"Hypothesis choices: {json.dumps(HYPOTHESES)}. "
    f"Verification choices: {json.dumps(VERIFICATION_STEPS)}. "
    "Use an empty hypotheses array if the evidence does not support any of the choices."
)


@dataclass
class DiagnosticReport:
    """Validated structured diagnostic report (either multimodal API or deterministic offline)."""

    source: str  # "multimodal_api" | "offline_deterministic_fallback"
    provider: str | None
    model: str | None
    authoritative_dsp_status: str
    authoritative_location_cm: float | None
    summary: str
    observations: list[str]
    possible_explanations: list[str]
    limitations: list[str]
    recommended_next_test: str
    api_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_ai_measurement_packet(
    result: ScanAnalysisResult,
    geometry: PipeGeometry,
    excitation: ExcitationConfig,
) -> dict[str, Any]:
    """Build the compact structured measurement JSON packet (never includes ground truth)."""
    return result.to_summary_dict(geometry, excitation)


def validate_model_json_response(raw_text: str) -> dict[str, Any]:
    """Validate model selections against the vocabulary used in field reports."""
    text = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.S)
    parsed = json.loads(fence_match[1] if fence_match else text)
    if not isinstance(parsed, dict) or set(parsed) != {"hypotheses", "next_test"}:
        raise ValueError("Expected model hypothesis and verification codes.")
    hypotheses = parsed["hypotheses"]
    if not isinstance(hypotheses, list) or not all(
        isinstance(code, str) and code in HYPOTHESES for code in hypotheses
    ):
        raise ValueError("Unknown model hypothesis code.")
    next_test = parsed["next_test"]
    if not isinstance(next_test, str) or next_test not in VERIFICATION_STEPS:
        raise ValueError("Unknown model verification code.")
    return {"hypotheses": list(dict.fromkeys(hypotheses)), "next_test": next_test}


def generate_offline_fallback_report(
    packet: dict[str, Any], api_error: str | None = None
) -> DiagnosticReport:
    """Deterministic offline report strictly grounded in numerical DSP outputs."""
    status = str(packet.get("dsp_status", "inconclusive"))
    loc_cm = packet.get("estimated_location_cm")
    nom_res = packet.get("nominal_resolution_cm")
    spread = packet.get("repeatability_spread_cm")
    qm = packet.get("quality_metrics", {})
    candidates = packet.get("candidate_peaks", [])
    warnings = list(packet.get("warnings", []))

    observations: list[str] = [
        f"Mode: {packet.get('mode', 'unknown')} | DSP status: {status} | "
        f"Range origin: {qm.get('range_origin_mode', 'unknown')}.",
        f"Sweeps kept: {qm.get('kept_sweeps', '?')}/{qm.get('total_sweeps', '?')}; "
        f"direct-window cancellation: {qm.get('direct_cancellation_db', '?')} dB; "
        f"direct SNR: {qm.get('direct_snr_db', '?')} dB.",
    ]

    reverb_cands = [c for c in candidates if c.get("label") == "possible_reverberation_multiple"]
    far_end_cands = [c for c in candidates if c.get("label") == "far_end_change"]

    if status == "anomaly_detected" and loc_cm is not None:
        summary = (
            f"DSP summary: repeatable differential reflection detected at an "
            f"estimated location of {loc_cm:.1f} cm from the pipe entrance "
            f"(possible obstruction or impedance discontinuity)."
        )
        observations.append(
            f"Primary internal candidate at {loc_cm:.1f} cm with sweep spread {spread} cm "
            f"and nominal bandwidth resolution ~{nom_res} cm."
        )
        if reverb_cands:
            locs = ", ".join(f"{c['distance_cm']:.1f} cm" for c in reverb_cands)
            observations.append(f"Secondary peak(s) flagged as possible reverberation multiples at {locs}.")
        if far_end_cands:
            observations.append("Differential change also observed in the far-end region.")
        possible_explanations = [
            "Possible obstruction or impedance discontinuity near the estimated distance.",
            "Secondary downstream peaks, if present, may represent round-trip reverberation multiples rather than separate defects.",
        ]
        recommended_next = (
            "Repeat the scan without moving the fixture to verify repeatability, then shift or remove "
            "the suspected obstruction (if accessible) to confirm the peak tracks physical movement."
        )
    elif status == "anomaly_suspected":
        summary = "Possible obstruction or boundary change. The scan cannot localize it inside the inspection window."
        possible_explanations = [
            "An obstruction near a pipe end or a changed termination may produce the observed reflection.",
        ]
        recommended_next = "Check the pipe ends or repeat the scan from the opposite end if accessible."
    elif status == "no_detectable_anomaly":
        summary = (
            "DSP summary: valid scan completed with no repeatable internal "
            "differential peak above the configured threshold; this is not proof that the pipe is defect-free."
        )
        if far_end_cands:
            observations.append(
                "Far-end-only differential change observed and rejected as an internal obstruction."
            )
        possible_explanations = [
            "Pipe interior may match the calibrated baseline within current sensitivity and resolution.",
            "A small, acoustically absorptive, or dead-zone-located discontinuity could remain below threshold.",
        ]
        recommended_next = (
            "Verify sensitivity with a known rigid stopper placed inside the resolvable region "
            "or inspect the far end if a far-end-only change was flagged."
        )
    else:
        summary = (
            "DSP summary: scan is inconclusive due to calibration, coupling, "
            "noise, clipping, or repeatability gate failure; no location estimate is reported."
        )
        possible_explanations = [
            "Fixture movement, poor acoustic coupling, clipping, low SNR, or unstable audio processing.",
            "Pipe length or usable bandwidth may leave an inadequate resolvable internal window.",
        ]
        recommended_next = (
            "Inspect raw audio levels and warnings, stabilize the speaker/microphone coupling, "
            "run the two-level self-test, and recalibrate the empty pipe."
        )

    occlusion = packet.get("occlusion_severity")
    shadowing = packet.get("far_end_shadowing_ratio")
    if occlusion and status in ("anomaly_detected", "anomaly_suspected"):
        shadow_txt = f" (far-end shadowing {shadowing * 100:.0f}%)" if isinstance(shadowing, (int, float)) else ""
        observations.append(f"Empirical acoustic occlusion indicator: {occlusion}{shadow_txt}.")

    limitations = [
        "Generated by local deterministic analysis (no external vision model inspected the plots).",
        "Air-filled PVC reflectometry provides empirical acoustic indicators and cannot uniquely classify defect material, exact geometry, or leaks without dedicated calibration.",
    ]
    if not packet.get("cap_reference_valid", False):
        limitations.append(
            "No validated far-end rigid-cap anchor; absolute distance origin is approximate."
        )
    for w in warnings[:4]:
        limitations.append(f"DSP warning: {w}")

    return DiagnosticReport(
        source="offline_deterministic_fallback",
        provider=None,
        model=None,
        authoritative_dsp_status=status,
        authoritative_location_cm=loc_cm,
        summary=summary,
        observations=observations,
        possible_explanations=possible_explanations,
        limitations=limitations,
        recommended_next_test=recommended_next,
        api_error=api_error,
    )


def get_ai_runtime_status() -> dict[str, Any]:
    """Inspect environment variables to report whether an external multimodal provider is configured."""
    provider = os.getenv("ANTRAPHON_AI_PROVIDER", "").strip().lower()
    model = os.getenv("ANTRAPHON_AI_MODEL", "").strip()
    timeout_s = float(os.getenv("ANTRAPHON_AI_TIMEOUT_S", "45") or "45")
    has_gemini_key = bool(os.getenv("GEMINI_API_KEY", "").strip())
    has_openai_key = bool(os.getenv("OPENAI_API_KEY", "").strip())

    if not provider:
        if has_gemini_key and not has_openai_key:
            provider = "gemini"
        elif has_openai_key and not has_gemini_key:
            provider = "openai"

    key_present = (
        (provider == "gemini" and has_gemini_key) or (provider == "openai" and has_openai_key)
    )
    ready = bool(provider in ("gemini", "openai") and model and key_present)

    reason = None
    if not provider:
        reason = "ANTRAPHON_AI_PROVIDER not set."
    elif provider not in ("gemini", "openai"):
        reason = f"Unsupported ANTRAPHON_AI_PROVIDER '{provider}' (use 'gemini' or 'openai')."
    elif not model:
        reason = "ANTRAPHON_AI_MODEL not set (no guessed default model ID is used)."
    elif not key_present:
        needed = "GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY"
        reason = f"{needed} not set in environment."

    return {
        "ready": ready,
        "provider": provider or None,
        "model": model or None,
        "timeout_s": timeout_s,
        "reason": reason,
    }


def _call_openai_vision(
    model: str,
    api_key: str,
    prompt_text: str,
    image_paths: list[Path],
    timeout_s: float,
) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=api_key, timeout=timeout_s)
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    for img_path in image_paths:
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"},
            }
        )

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": MULTIMODAL_DIAGNOSTIC_PROMPT},
            {"role": "user", "content": content},
        ],
        response_format={"type": "json_object"},
        temperature=0.2,
    )
    msg = response.choices[0].message.content
    if not msg:
        raise ValueError("OpenAI returned empty message content.")
    return str(msg)


def _call_gemini_vision(
    model: str,
    api_key: str,
    prompt_text: str,
    image_paths: list[Path],
    timeout_s: float,
) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=int(timeout_s * 1000)),
    )
    parts: list[Any] = [prompt_text]
    for img_path in image_paths:
        parts.append(
            types.Part.from_bytes(data=img_path.read_bytes(), mime_type="image/png")
        )
    response = client.models.generate_content(
        model=model,
        contents=parts,
        config=types.GenerateContentConfig(
            system_instruction=MULTIMODAL_DIAGNOSTIC_PROMPT,
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )
    text = getattr(response, "text", None)
    if not text:
        raise ValueError("Gemini returned empty text response.")
    return str(text)


def run_multimodal_diagnostics(
    packet: dict[str, Any],
    image_paths: list[Path],
    opt_in_external_upload: bool = False,
    provider_caller: Any = None,
) -> DiagnosticReport:
    """Invoke configured multimodal API when explicitly opted in, else return offline fallback.

    Never allows the external model to override ``authoritative_dsp_status`` or
    ``authoritative_location_cm``. Never breaks callers on network, SDK, or malformed JSON errors.
    """
    if not opt_in_external_upload:
        return generate_offline_fallback_report(
            packet, api_error="External multimodal image upload disabled (opt-in required)."
        )

    existing_images = [p for p in image_paths if p.is_file()]
    if not existing_images:
        return generate_offline_fallback_report(
            packet, api_error="No acoustic PNG plots available for multimodal analysis."
        )

    cfg = get_ai_runtime_status()
    if provider_caller is None and not cfg["ready"]:
        return generate_offline_fallback_report(packet, api_error=cfg["reason"])

    user_prompt = (
        "Analyze the attached ANTRAPHON acoustic reflectometry PNG(s) together with this "
        "authoritative structured DSP measurement packet:\n\n"
        + json.dumps(packet, indent=2)
    )

    try:
        if provider_caller is not None:
            raw_text = provider_caller(user_prompt, existing_images)
            used_provider = cfg["provider"] or "custom_injected"
            used_model = cfg["model"] or "injected_model"
        elif cfg["provider"] == "openai":
            raw_text = _call_openai_vision(
                model=str(cfg["model"]),
                api_key=os.environ["OPENAI_API_KEY"].strip(),
                prompt_text=user_prompt,
                image_paths=existing_images,
                timeout_s=float(cfg["timeout_s"]),
            )
            used_provider = "openai"
            used_model = str(cfg["model"])
        elif cfg["provider"] == "gemini":
            raw_text = _call_gemini_vision(
                model=str(cfg["model"]),
                api_key=os.environ["GEMINI_API_KEY"].strip(),
                prompt_text=user_prompt,
                image_paths=existing_images,
                timeout_s=float(cfg["timeout_s"]),
            )
            used_provider = "gemini"
            used_model = str(cfg["model"])
        else:
            return generate_offline_fallback_report(packet, api_error="No configured AI provider.")

        validated = validate_model_json_response(raw_text)
        report = generate_offline_fallback_report(packet)
        return replace(
            report,
            source="multimodal_api",
            provider=used_provider,
            model=used_model,
            possible_explanations=[HYPOTHESES[code] for code in validated["hypotheses"]],
            limitations=report.limitations[1:],
            recommended_next_test=VERIFICATION_STEPS[validated["next_test"]],
        )
    except Exception as exc:
        return generate_offline_fallback_report(
            packet,
            api_error=f"External multimodal API failed or returned malformed JSON ({exc}); fell back to offline report.",
        )
