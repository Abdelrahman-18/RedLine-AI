"""Standalone Gemini Interactions API client for RedLine AI Path B verification & reporting."""

from __future__ import annotations

import asyncio
import base64
from concurrent.futures import TimeoutError as FuturesTimeoutError
import json
import logging
import os
from pathlib import Path
import re
import ssl
import threading
import time
from typing import Any, Optional, Sequence

from google import genai
from google.genai import types as genai_types
import numpy as np
from pydantic import BaseModel

from ai_services.contact_sheet import build_contact_sheet_jpeg
from ai_services.schemas import AlertVerificationResult, ShiftReportOutput

logger = logging.getLogger("redline.ai_services.gemini")

DEFAULT_REPORT_MODEL = "gemini-4-hydrogen"
DEFAULT_VERIFIER_MODEL = "gemini-4-hydrogen"
DEFAULT_FALLBACK_MODEL = "gemini-3.5-flash-lite"
_RUNTIME_METADATA_FIELDS = ("model_used", "latency_ms", "used_fallback")
_VALID_EVENT_TYPES = frozenset(
    {
        "TRACK_INTRUSION",
        "TRACK_FALL",
        "PLATFORM_FALL",
        "ABANDONED_LUGGAGE",
        "FALSE_ALARM",
        "UNCERTAIN",
    }
)
_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)

_VERIFIER_SYSTEM_INSTRUCTION = (
    "You are a rail and metro station CCTV safety triage assistant for RedLine AI. "
    "You receive a horizontal 1-to-3 frame contact sheet ('T-2s BEFORE', 'T=0 ALERT', "
    "'T+2s AFTER') from a fixed platform or concourse camera together with structured "
    "Path A detector metadata. Carefully distinguish genuine safety hazards — "
    "TRACK_INTRUSION, TRACK_FALL, PLATFORM_FALL, and ABANDONED_LUGGAGE — from common "
    "false alarms such as commuters tying shoelaces or crouching briefly, passengers "
    "sitting on benches, worn/carried backpacks, stationary station trash bins/fixtures, "
    "lighting shifts/shadows, or burned-in OSD timestamp/fps text. "
    "For ABANDONED_LUGGAGE, weight Path A temporal metadata (dwell_sec and owner_distance_m): "
    "if a real bag, backpack, or suitcase is visibly resting unattended on the floor or a desk "
    "with no person holding it or standing right beside it, classify is_real_hazard=true "
    "(ABANDONED_LUGGAGE) rather than assuming distant passersby walking through the scene are its "
    "owner; only dismiss if the flagged red box is NOT an unattended bag (e.g., carried/held "
    "luggage, trash bin, fixture, floor clutter, shadow, or burned-in OSD text). "
    "Only mark is_real_hazard=false and severity_assessment='DISMISS' when visual "
    "evidence clearly indicates a false alarm; if frames are ambiguous or low quality, "
    "choose verified_event_type='UNCERTAIN' and keep is_real_hazard=true so operators "
    "review it safely. Respond strictly with valid JSON matching the requested schema."
)

_REPORT_SYSTEM_INSTRUCTION = (
    "You are an operations analyst writing a concise executive Station Shift Handover "
    "Report for RedLine AI's rail control room. Ground EVERY number, incident count, "
    "camera ID, false-alarm rate, and latency figure strictly in the supplied JSON "
    "metrics and event records. Never invent counts, timestamps, or incidents that "
    "were not provided. Format summary_markdown cleanly with sections: "
    "'## KPI Overview', '## Critical & Warning Incidents', "
    "'## False-Alarm & Latency Health (500 ms SLA)', and '## Operational Recommendations'. "
    "Respond strictly with valid JSON matching the requested schema."
)


def _schema_for_llm(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Return Pydantic JSON schema with runtime-injected metadata fields stripped."""
    schema = dict(model_cls.model_json_schema())
    props = dict(schema.get("properties", {}))
    for field_name in _RUNTIME_METADATA_FIELDS:
        props.pop(field_name, None)
    schema["properties"] = props
    if "required" in schema and isinstance(schema["required"], list):
        schema["required"] = [
            f for f in schema["required"] if f not in _RUNTIME_METADATA_FIELDS
        ]
    return schema


def _thinking_level_for_model(model_name: str) -> str:
    """Use minimal thinking on lite models and low thinking on standard models."""
    return "minimal" if "lite" in model_name.lower() else "low"


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    match = _CODE_FENCE_RE.match(text)
    return match.group(1).strip() if match else text


def _extract_interaction_text(interaction: Any) -> str:
    """Extract JSON/text payload from a google-genai Interaction response object."""
    output_text = getattr(interaction, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return _strip_json_fences(output_text)

    outputs = getattr(interaction, "outputs", None)
    if outputs:
        text_parts: list[str] = []
        for item in outputs:
            item_type = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
            if item_type == "text":
                part = item.get("text") if isinstance(item, dict) else getattr(item, "text", None)
                if isinstance(part, str) and part.strip():
                    text_parts.append(part)
        if text_parts:
            return _strip_json_fences(text_parts[-1])

    raise ValueError("Gemini interaction response did not contain any text output.")


def _infer_is_critical(alert_payload: dict[str, Any]) -> bool:
    tier = alert_payload.get("tier")
    if tier in (1, "1", "TIER_1_CRITICAL"):
        return True
    return bool(alert_payload.get("trigger_interlock", False))


def _offline_alert_fallback(
    alert_payload: dict[str, Any],
    latency_ms: float,
    note: str = "Gemini verification unavailable; preserving Path A alert for operator review.",
) -> AlertVerificationResult:
    raw_type = str(alert_payload.get("event_type", "UNCERTAIN")).upper()
    event_type = raw_type if raw_type in _VALID_EVENT_TYPES else "UNCERTAIN"
    if event_type == "FALSE_ALARM":
        event_type = "UNCERTAIN"
    raw_conf = alert_payload.get("confidence", 0.5)
    try:
        conf = max(0.0, min(1.0, float(raw_conf)))
    except (TypeError, ValueError):
        conf = 0.5
    is_critical = _infer_is_critical(alert_payload)
    cam_id = str(alert_payload.get("camera_id", "unknown_camera"))
    action = (
        f"Verify track clearance on {cam_id} immediately and keep brake interlock engaged until cleared."
        if is_critical
        else f"Inspect {cam_id} live feed and acknowledge or dismiss alert from the triage queue."
    )
    return AlertVerificationResult(
        is_real_hazard=True,
        verified_event_type=event_type,  # type: ignore[arg-type]
        confidence=conf,
        severity_assessment="TIER_1_CRITICAL" if is_critical else "TIER_2_WARNING",
        scene_caption=f"[{cam_id}] {event_type} flagged by Path A. {note}",
        false_alarm_reason=None,
        recommended_action=action,
        model_used="offline-fallback",
        latency_ms=round(max(0.0, latency_ms), 2),
        used_fallback=True,
    )


def _offline_shift_report_fallback(
    shift_metrics: dict[str, Any],
    recent_events: Optional[list[dict[str, Any]]],
    shift_label: str,
    latency_ms: float,
) -> ShiftReportOutput:
    total = int(shift_metrics.get("total_events", shift_metrics.get("total_alerts", 0)) or 0)
    tier1 = int(shift_metrics.get("tier1_critical", shift_metrics.get("tier1_count", 0)) or 0)
    tier2 = int(shift_metrics.get("tier2_warning", shift_metrics.get("tier2_count", 0)) or 0)
    false_alarms = int(shift_metrics.get("false_alarms", 0) or 0)
    fa_rate = shift_metrics.get("false_alarm_rate_pct")
    if fa_rate is None:
        fa_rate = (100.0 * false_alarms / total) if total > 0 else 0.0
    mean_ms = float(shift_metrics.get("mean_path_a_ms", 0.0) or 0.0)
    p95_ms = float(shift_metrics.get("p95_path_a_ms", 0.0) or 0.0)
    sla_status = "PASS" if (p95_ms <= 500.0 and mean_ms < 500.0) else "CHECK"
    interlocks = int(shift_metrics.get("interlocks_engaged", tier1) or 0)
    cameras = shift_metrics.get("active_cameras", shift_metrics.get("cameras_monitored", "N/A"))
    by_type = shift_metrics.get("events_by_type") or {}

    type_lines = (
        "\n".join(f"- **{k}:** {v}" for k, v in by_type.items())
        if isinstance(by_type, dict) and by_type
        else "- No event-type breakdown supplied."
    )
    events_list = recent_events or []
    recent_lines = (
        "\n".join(
            f"- `{e.get('event_time', e.get('timestamp', 'N/A'))}` | "
            f"`{e.get('camera_id', 'N/A')}` | "
            f"**{e.get('event_type', 'N/A')}** ({e.get('tier', 'N/A')}) — "
            f"status `{e.get('status', 'OPEN')}`"
            for e in events_list[:10]
        )
        if events_list
        else "- No recent event rows recorded."
    )

    key_risks: list[str] = []
    if tier1 > 0:
        key_risks.append(f"{tier1} Tier-1 critical event(s) required immediate platform vigilance.")
    if float(fa_rate) >= 20.0:
        key_risks.append(f"Elevated false-alarm rate ({float(fa_rate):.1f}%) warrants threshold/ROI review.")
    if p95_ms > 500.0 or mean_ms >= 500.0:
        key_risks.append(f"Path A latency approached or exceeded the 500 ms SLA (mean {mean_ms:.1f} ms, P95 {p95_ms:.1f} ms).")
    if not key_risks:
        key_risks.append("No elevated SLA or critical safety risk trends detected in supplied metrics.")

    recommendations = [
        "Continue routine monitoring of Tier-1 interlock logs and confirm platform edge markings remain clear.",
        "Review any FALSE_ALARM events during handover to refine camera ROI exclusions and Dual-BG thresholds.",
        f"Maintain Path A latency headroom below 500 ms (current P95: {p95_ms:.1f} ms, status: {sla_status}).",
    ]

    exec_summary = (
        f"During '{shift_label}', RedLine AI recorded {total} total safety event(s) "
        f"({tier1} Tier-1 critical, {tier2} Tier-2 warning, {false_alarms} false alarms / "
        f"{float(fa_rate):.1f}%). Path A latency averaged {mean_ms:.1f} ms "
        f"(P95 {p95_ms:.1f} ms — {sla_status} vs 500 ms SLA)."
    )

    summary_md = "\n".join(
        [
            f"# RedLine AI — {shift_label}",
            "",
            "## KPI Overview",
            f"- **Active Cameras:** {cameras}",
            f"- **Total Safety Events:** {total}",
            f"- **Tier-1 Critical Events:** {tier1} (Interlocks engaged: {interlocks})",
            f"- **Tier-2 Warning Events:** {tier2}",
            f"- **False Alarms:** {false_alarms} ({float(fa_rate):.1f}%)",
            "",
            "## Critical & Warning Incidents",
            "### Breakdown by Event Type",
            type_lines,
            "",
            "### Recent Incidents",
            recent_lines,
            "",
            "## False-Alarm & Latency Health (500 ms SLA)",
            f"- **Mean Path A Latency:** {mean_ms:.1f} ms",
            f"- **P95 Path A Latency:** {p95_ms:.1f} ms",
            f"- **500 ms Hard SLA Status:** **{sla_status}**",
            f"- **False-Alarm Rate:** {float(fa_rate):.1f}%",
            "",
            "## Operational Recommendations",
            *[f"- {rec}" for rec in recommendations],
            "",
            "_Generated by deterministic offline fallback (GEMINI_API_KEY unavailable or request failed)._",
        ]
    )

    return ShiftReportOutput(
        title=f"RedLine AI — {shift_label}",
        executive_summary=exec_summary,
        summary_markdown=summary_md,
        key_risks=key_risks,
        recommendations=recommendations,
        model_used="offline-fallback",
        latency_ms=round(max(0.0, latency_ms), 2),
        used_fallback=True,
    )


def _is_transient_overload_error(exc: Exception) -> bool:
    """Return True when Gemini reports a transient 503/high-demand overload or timeout."""
    if isinstance(exc, FuturesTimeoutError):
        return True
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in ("503", "service_unavailable", "high demand", "overloaded", "temporarily unavailable")
    )


class RedLineGeminiClient:
    """Official google-genai Interactions API client with strict offline fallbacks."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        report_model: Optional[str] = None,
        verifier_model: Optional[str] = None,
        fallback_model: Optional[str] = None,
        client: Optional[Any] = None,
    ) -> None:
        self.api_key = (
            os.getenv("GEMINI_API_KEY", "").strip()
            if api_key is None
            else str(api_key).strip()
        )
        self.report_model = (
            (report_model or os.getenv("GEMINI_MODEL", "")).strip() or DEFAULT_REPORT_MODEL
        )
        self.verifier_model = (
            (
                verifier_model
                or os.getenv("GEMINI_VERIFIER_MODEL", "")
                or os.getenv("GEMINI_MODEL", "")
            ).strip()
            or DEFAULT_VERIFIER_MODEL
        )
        self.fallback_model = (
            os.getenv("GEMINI_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL).strip()
            if fallback_model is None
            else str(fallback_model).strip()
        )
        self._injected_client = client
        self._client: Optional[Any] = None

    def _build_http_options(self) -> Optional[Any]:
        """Build a clean stdlib SSLContext so pip-system-certs monkeypatches don't recurse."""
        try:
            real_ssl_cls = next(
                (
                    c
                    for c in ssl.SSLContext.__mro__
                    if c.__module__ == "ssl" and c.__name__ == "SSLContext"
                ),
                ssl.SSLContext,
            )
            ctx = real_ssl_cls(ssl.PROTOCOL_TLS_CLIENT)
            try:
                import certifi  # type: ignore[import-untyped]

                ctx.load_verify_locations(cafile=certifi.where())
            except Exception:
                pass
            ctx.load_default_certs(ssl.Purpose.SERVER_AUTH)
            attempts = 1 if self.fallback_model else 2
            return genai_types.HttpOptions(
                client_args={"verify": ctx},
                retry_options=genai_types.HttpRetryOptions(attempts=attempts),
            )
        except Exception:
            return None

    def _get_client(self) -> Optional[Any]:
        if self._injected_client is not None:
            return self._injected_client
        if not self.api_key:
            return None
        if self._client is None:
            http_options = self._build_http_options()
            if http_options is not None:
                self._client = genai.Client(api_key=self.api_key, http_options=http_options)
            else:
                self._client = genai.Client(api_key=self.api_key)
        return self._client

    @staticmethod
    def _call_with_timeout(fn: Any, timeout_s: float) -> Any:
        """Run fn() with a daemon-thread wall-clock guard so timeouts never block process exit."""
        if timeout_s <= 0:
            return fn()
        result_box: list[Any] = []
        error_box: list[BaseException] = []

        def _target() -> None:
            try:
                result_box.append(fn())
            except BaseException as exc:  # noqa: BLE001
                error_box.append(exc)

        worker = threading.Thread(target=_target, daemon=True)
        worker.start()
        worker.join(timeout=timeout_s)
        if worker.is_alive():
            raise FuturesTimeoutError(f"Gemini call exceeded {timeout_s:.1f}s wall-clock timeout")
        if error_box:
            raise error_box[0]
        return result_box[0]

    def _candidate_models(self, primary_model: str) -> list[str]:
        models = [primary_model]
        if self.fallback_model and self.fallback_model != primary_model:
            models.append(self.fallback_model)
        return models

    def verify_alert_frames(
        self,
        alert_payload: dict[str, Any],
        frames: Sequence[np.ndarray | str | Path],
        timeout_s: float = 15.0,
    ) -> AlertVerificationResult:
        """Verify 1-3 alert frames via Gemini Interactions API with safe offline fallback."""
        t0 = time.perf_counter()
        try:
            jpeg_bytes = build_contact_sheet_jpeg(frames)
        except Exception as exc:
            logger.warning("Contact sheet generation failed; returning offline fallback: %s", exc)
            return _offline_alert_fallback(
                alert_payload,
                (time.perf_counter() - t0) * 1000.0,
                note="Could not build alert contact sheet; preserving alert safely.",
            )

        client = self._get_client()
        if client is None:
            return _offline_alert_fallback(
                alert_payload,
                (time.perf_counter() - t0) * 1000.0,
                note="GEMINI_API_KEY not configured; preserving alert for operator review.",
            )

        b64_jpeg = base64.b64encode(jpeg_bytes).decode("ascii")
        compact_context = {
            "event_type": alert_payload.get("event_type"),
            "tier": alert_payload.get("tier"),
            "camera_id": alert_payload.get("camera_id"),
            "timestamp": alert_payload.get("event_time", alert_payload.get("timestamp")),
            "trigger_interlock": alert_payload.get("trigger_interlock"),
            "confidence": alert_payload.get("confidence"),
            "metadata": alert_payload.get("metadata_json", alert_payload.get("metadata", {})),
        }
        user_prompt = (
            "Inspect the attached CCTV alert contact sheet and classify whether this alert "
            "represents a genuine rail station hazard or a false alarm.\n\n"
            f"Alert Context JSON:\n{json.dumps(compact_context, indent=2, default=str)}"
        )
        schema = _schema_for_llm(AlertVerificationResult)
        candidates = self._candidate_models(self.verifier_model)
        last_exc: Optional[Exception] = None

        for idx, model_name in enumerate(candidates):
            thinking_level = _thinking_level_for_model(model_name)
            try:
                interaction = self._call_with_timeout(
                    lambda m=model_name, tl=thinking_level: client.interactions.create(
                        model=m,
                        system_instruction=_VERIFIER_SYSTEM_INSTRUCTION,
                        input=[
                            {"type": "text", "text": user_prompt},
                            {
                                "type": "image",
                                "data": b64_jpeg,
                                "mime_type": "image/jpeg",
                            },
                        ],
                        generation_config={
                            "temperature": 0.1,
                            "thinking_level": tl,
                        },
                        response_format={
                            "type": "text",
                            "mime_type": "application/json",
                            "schema": schema,
                        },
                    ),
                    timeout_s=timeout_s,
                )
                raw_json = _extract_interaction_text(interaction)
                parsed = json.loads(raw_json)
                if not isinstance(parsed, dict):
                    raise ValueError("Expected JSON object for AlertVerificationResult.")
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                parsed["model_used"] = model_name
                parsed["latency_ms"] = round(elapsed_ms, 2)
                parsed["used_fallback"] = False
                return AlertVerificationResult.model_validate(parsed)
            except Exception as exc:
                last_exc = exc
                if idx + 1 < len(candidates) and _is_transient_overload_error(exc):
                    logger.warning(
                        "Primary verifier model '%s' unavailable (%s); failing over to '%s'.",
                        model_name,
                        exc,
                        candidates[idx + 1],
                    )
                    continue
                break

        if isinstance(last_exc, FuturesTimeoutError):
            logger.warning("Gemini alert verification timed out after %.1fs; using fallback.", timeout_s)
            return _offline_alert_fallback(
                alert_payload,
                (time.perf_counter() - t0) * 1000.0,
                note=f"Gemini request timed out after {timeout_s:.1f}s.",
            )
        logger.warning("Gemini alert verification failed; using fallback: %s", last_exc)
        return _offline_alert_fallback(
            alert_payload,
            (time.perf_counter() - t0) * 1000.0,
            note=f"Gemini API error ({type(last_exc).__name__}); preserving alert safely.",
        )

    async def verify_alert_frames_async(
        self,
        alert_payload: dict[str, Any],
        frames: Sequence[np.ndarray | str | Path],
        timeout_s: float = 15.0,
    ) -> AlertVerificationResult:
        """Non-blocking async wrapper for Path B workers."""
        return await asyncio.to_thread(
            self.verify_alert_frames,
            alert_payload,
            frames,
            timeout_s,
        )

    def generate_shift_report(
        self,
        shift_metrics: dict[str, Any],
        recent_events: Optional[list[dict[str, Any]]] = None,
        shift_label: str = "Station Shift Handover",
        timeout_s: float = 20.0,
    ) -> ShiftReportOutput:
        """Generate a grounded executive Shift Handover Report via Gemini Interactions API."""
        t0 = time.perf_counter()
        client = self._get_client()
        if client is None:
            return _offline_shift_report_fallback(
                shift_metrics,
                recent_events,
                shift_label,
                (time.perf_counter() - t0) * 1000.0,
            )

        prompt_payload = {
            "shift_label": shift_label,
            "shift_metrics": shift_metrics,
            "recent_events": recent_events or [],
        }
        prompt_text = (
            f"Produce the executive Shift Handover Report for '{shift_label}' using ONLY "
            "the metrics and event rows below.\n\n"
            f"{json.dumps(prompt_payload, indent=2, default=str)}"
        )
        schema = _schema_for_llm(ShiftReportOutput)
        candidates = self._candidate_models(self.report_model)
        last_exc: Optional[Exception] = None

        for idx, model_name in enumerate(candidates):
            thinking_level = _thinking_level_for_model(model_name)
            try:
                interaction = self._call_with_timeout(
                    lambda m=model_name, tl=thinking_level: client.interactions.create(
                        model=m,
                        system_instruction=_REPORT_SYSTEM_INSTRUCTION,
                        input=prompt_text,
                        generation_config={
                            "temperature": 0.2,
                            "thinking_level": tl,
                        },
                        response_format={
                            "type": "text",
                            "mime_type": "application/json",
                            "schema": schema,
                        },
                    ),
                    timeout_s=timeout_s,
                )
                raw_json = _extract_interaction_text(interaction)
                parsed = json.loads(raw_json)
                if not isinstance(parsed, dict):
                    raise ValueError("Expected JSON object for ShiftReportOutput.")
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                parsed["model_used"] = model_name
                parsed["latency_ms"] = round(elapsed_ms, 2)
                parsed["used_fallback"] = False
                return ShiftReportOutput.model_validate(parsed)
            except Exception as exc:
                last_exc = exc
                if idx + 1 < len(candidates) and _is_transient_overload_error(exc):
                    logger.warning(
                        "Primary report model '%s' unavailable (%s); failing over to '%s'.",
                        model_name,
                        exc,
                        candidates[idx + 1],
                    )
                    continue
                break

        if isinstance(last_exc, FuturesTimeoutError):
            logger.warning("Gemini shift report timed out after %.1fs; using fallback.", timeout_s)
        else:
            logger.warning("Gemini shift report failed; using fallback: %s", last_exc)
        return _offline_shift_report_fallback(
            shift_metrics,
            recent_events,
            shift_label,
            (time.perf_counter() - t0) * 1000.0,
        )

    async def generate_shift_report_async(
        self,
        shift_metrics: dict[str, Any],
        recent_events: Optional[list[dict[str, Any]]] = None,
        shift_label: str = "Station Shift Handover",
        timeout_s: float = 20.0,
    ) -> ShiftReportOutput:
        """Non-blocking async wrapper for Path B shift report generation."""
        return await asyncio.to_thread(
            self.generate_shift_report,
            shift_metrics,
            recent_events,
            shift_label,
            timeout_s,
        )
