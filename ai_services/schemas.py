"""Pydantic v2 structured output schemas for RedLine AI's Gemini Layer."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

VerifiedEventType = Literal[
    "TRACK_INTRUSION",
    "TRACK_FALL",
    "PLATFORM_FALL",
    "ABANDONED_LUGGAGE",
    "FALSE_ALARM",
    "UNCERTAIN",
]

SeverityAssessment = Literal[
    "TIER_1_CRITICAL",
    "TIER_2_WARNING",
    "DISMISS",
]


class AlertVerificationResult(BaseModel):
    """Structured triage result from Gemini visual verification of alert frames."""

    is_real_hazard: bool = Field(
        description="True if frames show a genuine safety hazard; False if clearly a false alarm."
    )
    verified_event_type: VerifiedEventType = Field(
        description="Verified incident classification after inspecting the alert frames."
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence score between 0.0 and 1.0 in this assessment.",
    )
    severity_assessment: SeverityAssessment = Field(
        description="Recommended operational severity triage tier or DISMISS for false alarms."
    )
    scene_caption: str = Field(
        description="Concise 1-2 sentence control-room description of what is visible in the frames."
    )
    false_alarm_reason: Optional[str] = Field(
        default=None,
        description=(
            "Reason if classified as a false alarm (e.g., 'commuter tying shoelace', "
            "'station trash bin', 'OSD timestamp flicker'), otherwise null."
        ),
    )
    recommended_action: str = Field(
        description="Single concise instruction for the station control-room operator."
    )
    model_used: str = Field(
        description="Model identifier used for verification, or 'offline-fallback'."
    )
    latency_ms: float = Field(
        ge=0.0,
        description="End-to-end verification latency in milliseconds.",
    )
    used_fallback: bool = Field(
        default=False,
        description="True if the deterministic offline fallback was returned.",
    )


class ShiftReportOutput(BaseModel):
    """Structured executive handover report generated for Path B shift summaries."""

    title: str = Field(
        description="Report title including shift label or period."
    )
    executive_summary: str = Field(
        description="Concise executive overview grounded strictly on the supplied metrics."
    )
    summary_markdown: str = Field(
        description=(
            "Clean Markdown report containing KPI Overview, Critical & Warning Incidents, "
            "False-Alarm & Latency Health vs 500 ms SLA, and Operational Recommendations."
        )
    )
    key_risks: list[str] = Field(
        default_factory=list,
        description="Bullet list of key operational safety risks observed during the shift.",
    )
    recommendations: list[str] = Field(
        default_factory=list,
        description="Actionable recommendations for the incoming station shift.",
    )
    model_used: str = Field(
        description="Model identifier used for report generation, or 'offline-fallback'."
    )
    latency_ms: float = Field(
        ge=0.0,
        description="End-to-end report generation latency in milliseconds.",
    )
    used_fallback: bool = Field(
        default=False,
        description="True if the deterministic offline fallback was returned.",
    )
