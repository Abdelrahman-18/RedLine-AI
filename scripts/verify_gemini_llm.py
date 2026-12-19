"""Standalone CLI verification script for RedLine AI's Gemini LLM Layer (ai_services/)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
for _k, _p in (
    ("HF_HOME", REPO_ROOT / ".cache" / "huggingface"),
    ("HF_HUB_CACHE", REPO_ROOT / ".cache" / "huggingface" / "hub"),
    ("TMP", REPO_ROOT / ".tmp"),
    ("TEMP", REPO_ROOT / ".tmp"),
    ("UV_CACHE_DIR", REPO_ROOT / ".cache" / "uv"),
    ("YOLO_CONFIG_DIR", REPO_ROOT / ".cache" / "ultralytics"),
):
    _p.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault(_k, str(_p))

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv

load_dotenv(REPO_ROOT / ".env", override=False)

from ai_services import RedLineGeminiClient, build_contact_sheet_jpeg


def _sample_shift_metrics() -> tuple[dict, list[dict]]:
    metrics = {
        "active_cameras": 2,
        "total_events": 12,
        "tier1_critical": 2,
        "tier2_warning": 10,
        "interlocks_engaged": 2,
        "false_alarms": 3,
        "false_alarm_rate_pct": 25.0,
        "mean_path_a_ms": 50.17,
        "p95_path_a_ms": 66.10,
        "events_by_type": {
            "TRACK_INTRUSION": 1,
            "TRACK_FALL": 1,
            "PLATFORM_FALL": 2,
            "ABANDONED_LUGGAGE": 8,
        },
    }
    events = [
        {
            "event_time": datetime.now(timezone.utc).isoformat(),
            "camera_id": "cam_platform_1",
            "event_type": "TRACK_INTRUSION",
            "tier": "TIER_1_CRITICAL",
            "status": "ACKNOWLEDGED",
        },
        {
            "event_time": datetime.now(timezone.utc).isoformat(),
            "camera_id": "cam_concourse_1",
            "event_type": "ABANDONED_LUGGAGE",
            "tier": "TIER_2_WARNING",
            "status": "OPEN",
        },
        {
            "event_time": datetime.now(timezone.utc).isoformat(),
            "camera_id": "cam_concourse_1",
            "event_type": "ABANDONED_LUGGAGE",
            "tier": "TIER_2_WARNING",
            "status": "FALSE_ALARM",
        },
    ]
    return metrics, events


def _default_frames() -> list[Path | np.ndarray]:
    candidate = REPO_ROOT / "outputs" / "run_e3_snapshots" / "video1_t68.9s_bag88.jpg"
    if candidate.exists():
        return [candidate]
    synthetic = np.full((360, 640, 3), 38, dtype=np.uint8)
    return [synthetic]


def main() -> None:
    default_mode = "live" if os.getenv("GEMINI_API_KEY", "").strip() else "offline"
    parser = argparse.ArgumentParser(
        description="Verify RedLine AI standalone Gemini client (offline fallback or live API)."
    )
    parser.add_argument(
        "--mode",
        choices=["offline", "live"],
        default=default_mode,
        help="Run with offline deterministic fallback or live Gemini Interactions API.",
    )
    parser.add_argument(
        "--snapshot",
        nargs="+",
        type=Path,
        default=None,
        help="Optional 1-3 alert image paths for visual triage verification.",
    )
    parser.add_argument(
        "--event-type",
        type=str,
        default="ABANDONED_LUGGAGE",
        help="Simulated Path A event type for alert verification.",
    )
    parser.add_argument(
        "--tier",
        type=int,
        default=2,
        help="Simulated alert tier (1 or 2).",
    )
    parser.add_argument(
        "--camera-id",
        type=str,
        default="cam_platform_1",
        help="Simulated camera ID.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model override for both report and verifier calls.",
    )
    parser.add_argument(
        "--test-shift-report",
        action="store_true",
        help="Generate and save a Shift Handover Report to outputs/debug_shift_report.md.",
    )
    args = parser.parse_args()

    api_key = "" if args.mode == "offline" else os.getenv("GEMINI_API_KEY", "").strip()
    client = RedLineGeminiClient(
        api_key=api_key,
        report_model=args.model,
        verifier_model=args.model,
    )

    outputs_dir = REPO_ROOT / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    run_alert = args.snapshot is not None or not args.test_shift_report
    print(
        f"[Gemini Verify] mode={args.mode} | verifier_model={client.verifier_model} | "
        f"report_model={client.report_model}"
    )

    if run_alert:
        frames: list[Path | np.ndarray] = list(args.snapshot) if args.snapshot else _default_frames()
        contact_jpeg = build_contact_sheet_jpeg(frames)
        cs_path = outputs_dir / "debug_contact_sheet.jpg"
        cs_path.write_bytes(contact_jpeg)

        alert_payload = {
            "camera_id": args.camera_id,
            "event_type": args.event_type,
            "tier": args.tier,
            "trigger_interlock": (args.tier == 1),
            "confidence": 0.87,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "metadata_json": {"dwell_sec": 15.0, "owner_distance_m": 6.4},
        }
        res = client.verify_alert_frames(alert_payload=alert_payload, frames=frames)
        print(f"\n--- Alert Verification Result (saved contact sheet: {cs_path}) ---")
        print(json.dumps(res.model_dump(), indent=2))
        print(f"model_used={res.model_used} | latency_ms={res.latency_ms:.2f}")

    if args.test_shift_report:
        metrics, events = _sample_shift_metrics()
        report = client.generate_shift_report(
            shift_metrics=metrics,
            recent_events=events,
            shift_label="Morning Station Shift Handover",
        )
        md_path = outputs_dir / "debug_shift_report.md"
        md_path.write_text(report.summary_markdown, encoding="utf-8")
        print(f"\n--- Shift Report Result (saved markdown: {md_path}) ---")
        summary_dict = report.model_dump()
        summary_dict["summary_markdown"] = f"<{len(report.summary_markdown)} chars saved to {md_path.name}>"
        print(json.dumps(summary_dict, indent=2))
        print(f"model_used={report.model_used} | latency_ms={report.latency_ms:.2f}")


if __name__ == "__main__":
    main()
