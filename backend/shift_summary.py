"""Path B On-Demand Shift Safety Summary generator (async Gemini or deterministic fallback)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
import logging
from typing import Any

import httpx

from backend.config import Settings
from backend.db import insert_shift_summary, query_analytics_summary, query_events

logger = logging.getLogger("transitguard.shift_summary")


def _build_deterministic_markdown(
    stats: dict[str, Any],
    recent_events: list[dict[str, Any]],
    shift_start: datetime,
    shift_end: datetime,
) -> str:
    by_type = stats.get("by_type", {})
    by_tier = stats.get("by_tier", {})
    interlocks = stats.get("interlocks_by_action", {})
    total = int(stats.get("total_events", 0))
    open_ev = int(stats.get("open_events", 0))
    false_rate_pct = float(stats.get("false_alarm_rate", 0.0)) * 100.0
    mean_lat = float(stats.get("mean_path_a_ms", 0.0))
    p95_lat = float(stats.get("p95_path_a_ms", 0.0))
    sla_status = "PASS (< 500 ms hard SLA)" if p95_lat < 500.0 else "ATTENTION (> 500 ms P95)"

    lines = [
        "# TransitGuard AI — Station Shift Safety Report",
        "",
        f"- **Reporting Window:** {shift_start.strftime('%Y-%m-%d %H:%M UTC')} to {shift_end.strftime('%Y-%m-%d %H:%M UTC')} ({stats.get('window_hours', 8)}h)",
        f"- **Path A Latency Health:** Mean `{mean_lat:.2f} ms` | P95 `{p95_lat:.2f} ms` — **{sla_status}**",
        "",
        "## 1. Executive Incident Summary",
        f"- **Total Safety Events:** {total} (Open: {open_ev}, Acknowledged: {stats.get('acknowledged_events', 0)}, False Alarm Rate: {false_rate_pct:.1f}%)",
        f"- **Tier Breakdown:** Critical Interlocks (`TIER_1_CRITICAL`): {by_tier.get('TIER_1_CRITICAL', 0)} | Warnings (`TIER_2_WARNING`): {by_tier.get('TIER_2_WARNING', 0)}",
        f"- **Brake Interlock Audit:** Engaged `{interlocks.get('ENGAGED', 0)}` time(s) | Reset `{interlocks.get('RESET', 0)}` time(s)",
        "",
        "## 2. Events by Category",
    ]
    for k in ("TRACK_INTRUSION", "TRACK_FALL", "PLATFORM_FALL", "ABANDONED_LUGGAGE"):
        lines.append(f"- **{k}:** {by_type.get(k, 0)}")

    lines.extend(["", "## 3. Recent High-Priority Incidents"])
    if not recent_events:
        lines.append("- No incidents recorded during this shift window.")
    else:
        for ev in recent_events[:5]:
            lines.append(
                f"- `{ev['event_time']}` | **{ev['camera_id']}** | `{ev['event_type']}` ({ev['tier']}) | "
                f"Status: `{ev['status']}` | Path A: `{ev['latency_ms']:.1f} ms`"
            )

    lines.extend(
        [
            "",
            "## 4. Operational Recommendations",
            "- Review any `OPEN` Tier-1 or Tier-2 incidents before shift handover." if open_ev > 0 else "- Incident queue clear; verify camera polygon calibration overlays prior to peak headways.",
            "- Inspect cameras with elevated false alarms and adjust homography or track polygon safety margins if needed."
            if false_rate_pct > 20.0
            else "- False-alarm ratio remains within normal operational tolerances.",
        ]
    )
    return "\n".join(lines)


async def _call_gemini_markdown(
    settings: Settings,
    stats: dict[str, Any],
    recent_events: list[dict[str, Any]],
) -> str | None:
    if not settings.gemini_api_key:
        return None
    prompt = (
        "You are a Transit Safety Operations Analyst. Write a concise, executive Markdown "
        "Station Shift Safety Report summarizing these aggregated telemetry & incident metrics "
        "(do not invent numbers not present in the JSON):\n\n"
        f"Stats JSON:\n{json.dumps(stats, default=str, indent=2)}\n\n"
        f"Recent Events:\n{json.dumps(recent_events[:10], default=str, indent=2)}"
    )
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.gemini_model}:generateContent?key={settings.gemini_api_key}"
    )
    body = {"contents": [{"parts": [{"text": prompt}]}]}
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(url, json=body)
            resp.raise_for_status()
            data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        return text or None
    except Exception as exc:
        logger.warning("Gemini shift report generation failed, using deterministic fallback: %s", exc)
        return None


async def generate_shift_summary(settings: Settings, hours: int = 8) -> dict[str, Any]:
    """Generate and persist a Path B shift safety report without ever blocking Path A."""
    shift_end = datetime.now(timezone.utc)
    shift_start = shift_end - timedelta(hours=max(1, hours))

    stats = await asyncio.to_thread(query_analytics_summary, settings.database_url, hours)
    recent_events = await asyncio.to_thread(query_events, settings.database_url, None, None, None, None, 15)

    llm_md = await _call_gemini_markdown(settings, stats, recent_events)
    if llm_md is not None:
        summary_md = llm_md
        model_used = settings.gemini_model
    else:
        summary_md = _build_deterministic_markdown(stats, recent_events, shift_start, shift_end)
        model_used = "deterministic-fallback-v1"

    saved = await asyncio.to_thread(
        insert_shift_summary,
        settings.database_url,
        shift_start,
        shift_end,
        summary_md,
        model_used,
        stats,
    )
    return saved
