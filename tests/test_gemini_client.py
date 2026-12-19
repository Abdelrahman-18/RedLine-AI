"""Unit tests for standalone ai_services Gemini Interactions API layer (zero network)."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from ai_services import (
    AlertVerificationResult,
    RedLineGeminiClient,
    ShiftReportOutput,
    build_contact_sheet_base64,
    build_contact_sheet_jpeg,
)


def _make_frame(width: int = 320, height: int = 180, color: tuple[int, int, int] = (40, 80, 120)) -> np.ndarray:
    img = np.full((height, width, 3), color, dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (width - 20, height - 20), (220, 220, 220), 2)
    return img


def test_contact_sheet_single_and_three_frames(tmp_path: Path) -> None:
    """Verify JPEG stitching, max_width clamp, path loading, and base64 helper."""
    f1 = _make_frame(640, 360, (30, 60, 90))
    f2_path = tmp_path / "alert.jpg"
    cv2.imwrite(str(f2_path), _make_frame(640, 360, (30, 30, 180)))
    f3 = _make_frame(480, 360, (40, 140, 40))

    # 1 frame
    jpg1 = build_contact_sheet_jpeg([f1], max_width=800)
    dec1 = cv2.imdecode(np.frombuffer(jpg1, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert dec1 is not None
    assert dec1.shape[1] <= 800
    assert dec1.shape[0] > 360  # includes header label strip

    # 3 mixed frames (ndarray + Path + different aspect ratio ndarray)
    jpg3 = build_contact_sheet_jpeg([f1, f2_path, f3], max_width=1024, quality=82)
    dec3 = cv2.imdecode(np.frombuffer(jpg3, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert dec3 is not None
    assert dec3.shape[1] == 1024 or dec3.shape[1] <= 1024

    b64 = build_contact_sheet_base64([f1, f2_path, f3], max_width=960)
    assert isinstance(b64, str) and len(b64) > 100
    raw = base64.b64decode(b64)
    assert raw[:2] == b"\xff\xd8"  # JPEG SOI marker

    with pytest.raises(ValueError):
        build_contact_sheet_jpeg([])


def test_verify_alert_frames_mocked_interactions_api() -> None:
    """Verify exact Interactions API payload structure & Pydantic validation for alerts."""
    mock_client = MagicMock()
    mock_resp = SimpleNamespace(
        output_text=json.dumps(
            {
                "is_real_hazard": False,
                "verified_event_type": "FALSE_ALARM",
                "confidence": 0.93,
                "severity_assessment": "DISMISS",
                "scene_caption": "A passenger is briefly tying their shoelace on the concourse tile floor.",
                "false_alarm_reason": "commuter tying shoelace",
                "recommended_action": "Dismiss false alarm and keep camera under routine monitoring.",
            }
        )
    )
    mock_client.interactions.create.return_value = mock_resp

    gem = RedLineGeminiClient(
        api_key="unit-test-key",
        verifier_model="gemini-3.5-flash-lite",
        client=mock_client,
    )
    payload = {
        "camera_id": "cam_concourse_1",
        "event_type": "PLATFORM_FALL",
        "tier": 2,
        "confidence": 0.72,
        "metadata_json": {"torso_angle_deg": 56.0},
    }
    frames = [_make_frame(), _make_frame(), _make_frame()]
    result = gem.verify_alert_frames(payload, frames)

    assert isinstance(result, AlertVerificationResult)
    assert result.is_real_hazard is False
    assert result.verified_event_type == "FALSE_ALARM"
    assert result.severity_assessment == "DISMISS"
    assert result.false_alarm_reason == "commuter tying shoelace"
    assert result.used_fallback is False
    assert result.model_used == "gemini-3.5-flash-lite"
    assert result.latency_ms >= 0.0

    assert mock_client.interactions.create.call_count == 1
    kwargs = mock_client.interactions.create.call_args.kwargs
    assert kwargs["model"] == "gemini-3.5-flash-lite"
    assert "system_instruction" in kwargs and len(kwargs["system_instruction"]) > 20
    assert kwargs["generation_config"]["thinking_level"] == "minimal"
    assert kwargs["generation_config"]["temperature"] == pytest.approx(0.1)

    input_parts = kwargs["input"]
    assert isinstance(input_parts, list) and len(input_parts) == 2
    assert input_parts[0]["type"] == "text"
    assert input_parts[1]["type"] == "image"
    assert input_parts[1]["mime_type"] == "image/jpeg"
    assert base64.b64decode(input_parts[1]["data"])[:2] == b"\xff\xd8"

    rf = kwargs["response_format"]
    assert rf["type"] == "text"
    assert rf["mime_type"] == "application/json"
    schema_props = rf["schema"]["properties"]
    assert "is_real_hazard" in schema_props
    assert "model_used" not in schema_props
    assert "latency_ms" not in schema_props
    assert "used_fallback" not in schema_props

    # Verify async wrapper executes cleanly through asyncio.to_thread
    async_res = asyncio.run(gem.verify_alert_frames_async(payload, frames))
    assert async_res.used_fallback is False
    assert async_res.verified_event_type == "FALSE_ALARM"


def test_generate_shift_report_mocked_outputs_list() -> None:
    """Verify shift report generation parses interaction.outputs text blocks cleanly."""
    mock_client = MagicMock()
    json_body = json.dumps(
        {
            "title": "RedLine AI — Night Shift",
            "executive_summary": "Zero critical track incidents; Path A latency stayed well below 500 ms.",
            "summary_markdown": "# Night Shift\n\n## KPI Overview\n- Total events: 3",
            "key_risks": ["One unattended bag remained open at handover."],
            "recommendations": ["Inspect cam_concourse_1 south exit."],
        }
    )
    mock_client.interactions.create.return_value = SimpleNamespace(
        output_text=None,
        outputs=[SimpleNamespace(type="text", text=f"```json\n{json_body}\n```")],
    )

    gem = RedLineGeminiClient(
        api_key="unit-test-key",
        report_model="gemini-4-hydrogen",
        client=mock_client,
    )
    metrics = {"total_events": 3, "tier1_critical": 0, "mean_path_a_ms": 48.2, "p95_path_a_ms": 62.5}
    report = gem.generate_shift_report(metrics, recent_events=[], shift_label="Night Shift")

    assert isinstance(report, ShiftReportOutput)
    assert report.used_fallback is False
    assert report.model_used == "gemini-4-hydrogen"
    assert report.title == "RedLine AI — Night Shift"
    assert "KPI Overview" in report.summary_markdown
    kwargs = mock_client.interactions.create.call_args.kwargs
    assert kwargs["generation_config"]["thinking_level"] == "low"
    assert kwargs["response_format"]["mime_type"] == "application/json"


def test_offline_missing_key_and_exception_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing API key and API exceptions must return safe fallbacks without raising."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    offline_gem = RedLineGeminiClient()

    alert_fb = offline_gem.verify_alert_frames(
        {"camera_id": "cam_platform_1", "event_type": "TRACK_INTRUSION", "tier": 1, "confidence": 0.91},
        [_make_frame()],
    )
    assert alert_fb.used_fallback is True
    assert alert_fb.is_real_hazard is True
    assert alert_fb.severity_assessment == "TIER_1_CRITICAL"
    assert alert_fb.model_used == "offline-fallback"

    report_fb = offline_gem.generate_shift_report(
        {
            "total_events": 5,
            "tier1_critical": 1,
            "tier2_warning": 4,
            "false_alarms": 1,
            "mean_path_a_ms": 52.0,
            "p95_path_a_ms": 68.0,
        },
        shift_label="Test Offline Shift",
    )
    assert report_fb.used_fallback is True
    assert report_fb.model_used == "offline-fallback"
    assert "KPI Overview" in report_fb.summary_markdown
    assert "500 ms SLA" in report_fb.summary_markdown

    # Simulated API failure on live-configured client -> still returns safe fallbacks
    failing_client = MagicMock()
    failing_client.interactions.create.side_effect = RuntimeError("rate limit 429")
    gem_err = RedLineGeminiClient(api_key="fake-key", client=failing_client)

    err_alert = gem_err.verify_alert_frames(
        {"camera_id": "cam_concourse_1", "event_type": "ABANDONED_LUGGAGE", "tier": 2},
        [_make_frame()],
    )
    assert err_alert.used_fallback is True
    assert err_alert.is_real_hazard is True
    assert err_alert.severity_assessment == "TIER_2_WARNING"

    err_report = gem_err.generate_shift_report({"total_events": 2}, shift_label="Err Shift")
    assert err_report.used_fallback is True
    assert err_report.model_used == "offline-fallback"


def test_transient_503_failover_to_secondary_model() -> None:
    """When primary model returns HTTP 503 high-demand error, fail over cleanly to secondary model."""
    mock_client = MagicMock()
    ok_resp = SimpleNamespace(
        output_text=json.dumps(
            {
                "is_real_hazard": True,
                "verified_event_type": "ABANDONED_LUGGAGE",
                "confidence": 0.91,
                "severity_assessment": "TIER_2_WARNING",
                "scene_caption": "An unattended dark backpack rests alone on the concourse tile floor.",
                "false_alarm_reason": None,
                "recommended_action": "Dispatch station security to inspect the unattended backpack.",
            }
        )
    )
    mock_client.interactions.create.side_effect = [
        RuntimeError("Error code: 503 - {'error': {'code': 'service_unavailable', 'message': 'high demand'}}"),
        ok_resp,
    ]

    gem = RedLineGeminiClient(
        api_key="unit-test-key",
        verifier_model="gemini-4-hydrogen",
        fallback_model="gemini-3.5-flash-lite",
        client=mock_client,
    )
    res = gem.verify_alert_frames(
        {"camera_id": "cam_platform_1", "event_type": "ABANDONED_LUGGAGE", "tier": 2},
        [_make_frame()],
    )
    assert res.used_fallback is False
    assert res.model_used == "gemini-3.5-flash-lite"
    assert res.is_real_hazard is True
    assert mock_client.interactions.create.call_count == 2
    assert mock_client.interactions.create.call_args_list[0].kwargs["model"] == "gemini-4-hydrogen"
    assert mock_client.interactions.create.call_args_list[1].kwargs["model"] == "gemini-3.5-flash-lite"

