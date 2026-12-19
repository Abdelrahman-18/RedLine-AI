"""Batch zero-training evaluation script on the held-out ABODA benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2

# Ensure repo root is importable and keep all caches/temp artifacts strictly on D:\
REPO_ROOT = Path(__file__).resolve().parent.parent
for _k, _p in (
    ("YOLO_CONFIG_DIR", REPO_ROOT / ".cache" / "ultralytics"),
    ("HF_HOME", REPO_ROOT / ".cache" / "huggingface"),
    ("TMP", REPO_ROOT / ".tmp"),
    ("TEMP", REPO_ROOT / ".tmp"),
):
    _p.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault(_k, str(_p))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vision_engine.luggage.pipeline import AbandonedLuggagePipeline
from vision_engine.luggage.schemas import (
    BAG_CLASS_IDS,
    AbandonedLuggageEvent,
    BagState,
    LuggagePipelineConfig,
)

_STATE_RANK: dict[str, int] = {
    "NONE": 0,
    BagState.CARRIED.value: 1,
    BagState.MOVING.value: 2,
    BagState.STATIC_ATTENDED.value: 3,
    BagState.UNATTENDED_COUNTDOWN.value: 4,
    BagState.TIER_2_ABANDONED_ALERT.value: 5,
}


@dataclass
class VideoEvalSummary:
    video: str
    resolution: str
    frames: int
    duration_s: float
    avg_fps: float
    mean_infer_ms: float
    p95_infer_ms: float
    raw_bag_dets: int
    unique_bag_ids: int
    highest_state: str
    max_attended_s: float
    max_countdown_s: float
    alert_count: int
    first_alert_s: Optional[float]
    alert_timestamps_s: list[float]


def _natural_video_key(path: Path) -> tuple[int, str]:
    match = re.search(r"(\d+)", path.stem)
    return (int(match.group(1)) if match else 999999, path.name.lower())


def _discover_videos(input_dir: Path, requested: Optional[list[str]]) -> list[Path]:
    all_videos = sorted(
        [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in {".avi", ".mp4", ".mkv"}],
        key=_natural_video_key,
    )
    if not requested:
        return all_videos

    tokens: set[str] = set()
    for item in requested:
        for part in item.split(","):
            tok = part.strip().lower()
            if tok:
                tokens.add(tok)
                if not tok.endswith(".avi") and "." not in tok:
                    tokens.add(f"{tok}.avi")

    selected = [
        v for v in all_videos if v.name.lower() in tokens or v.stem.lower() in tokens
    ]
    missing = tokens - {v.name.lower() for v in selected} - {v.stem.lower() for v in selected}
    if not selected:
        raise FileNotFoundError(
            f"No matching videos found in {input_dir} for filter {sorted(tokens)}"
        )
    if missing:
        print(f"[WARN] Some requested filters matched no files: {sorted(missing)}")
    return selected


def evaluate_video(
    pipeline: AbandonedLuggagePipeline,
    video_path: Path,
    preview_dir: Optional[Path],
    snapshot_dir: Optional[Path] = None,
) -> tuple[VideoEvalSummary, list[AbandonedLuggageEvent]]:
    """Run pipeline on a single video with strict prior state/tracker reset."""
    # CRITICAL: strictly reset tracker, dual-BG, and state machine before each video.
    pipeline.reset(camera_id=video_path.stem)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0.0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer: Optional[cv2.VideoWriter] = None
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        out_path = preview_dir / f"{video_path.stem}_annotated.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open VideoWriter for {out_path}")

    frame_idx = 0
    dt = 1.0 / fps
    video_events: list[AbandonedLuggageEvent] = []
    draw = writer is not None

    raw_bag_dets = 0
    unique_bag_ids: set[int] = set()
    highest_state = "NONE"
    attended_streak_s: dict[int, float] = {}
    countdown_streak_s: dict[int, float] = {}
    max_attended_s = 0.0
    max_countdown_s = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            timestamp = frame_idx / fps
            res = pipeline.process_frame(frame, timestamp=timestamp, draw=draw)

            for det in res.detections:
                if det.class_id in BAG_CLASS_IDS or det.source == "dual_bg":
                    raw_bag_dets += 1
                    unique_bag_ids.add(det.track_id)

            active_snap_ids: set[int] = set()
            for snap in res.snapshots:
                active_snap_ids.add(snap.bag_id)
                if _STATE_RANK[snap.state.value] > _STATE_RANK[highest_state]:
                    highest_state = snap.state.value

                if snap.state == BagState.STATIC_ATTENDED:
                    attended_streak_s[snap.bag_id] = attended_streak_s.get(snap.bag_id, 0.0) + dt
                    if attended_streak_s[snap.bag_id] > max_attended_s:
                        max_attended_s = attended_streak_s[snap.bag_id]
                else:
                    attended_streak_s[snap.bag_id] = 0.0

                if snap.state == BagState.UNATTENDED_COUNTDOWN:
                    countdown_streak_s[snap.bag_id] = countdown_streak_s.get(snap.bag_id, 0.0) + dt
                    if countdown_streak_s[snap.bag_id] > max_countdown_s:
                        max_countdown_s = countdown_streak_s[snap.bag_id]
                else:
                    countdown_streak_s[snap.bag_id] = 0.0

            for expired_id in list(attended_streak_s.keys()):
                if expired_id not in active_snap_ids:
                    attended_streak_s.pop(expired_id, None)
                    countdown_streak_s.pop(expired_id, None)

            if res.events:
                video_events.extend(res.events)
                if snapshot_dir is not None:
                    snapshot_dir.mkdir(parents=True, exist_ok=True)
                    snap_img = (
                        res.annotated_frame
                        if res.annotated_frame is not None
                        else pipeline.visualizer.draw(
                            frame=frame,
                            detections=res.detections,
                            snapshots=res.snapshots,
                            camera_id=pipeline.config.camera_id,
                            inference_ms=res.inference_ms,
                            avg_fps=pipeline.detector_tracker.avg_fps,
                            owner_proximity_radius_m=pipeline.config.state_machine.owner_proximity_radius_m,
                        )
                    )
                    for ev in res.events:
                        snap_path = (
                            snapshot_dir
                            / f"{video_path.stem}_t{ev.timestamp:.1f}s_bag{ev.bag_id}.jpg"
                        )
                        cv2.imwrite(str(snap_path), snap_img)
            if writer is not None and res.annotated_frame is not None:
                writer.write(res.annotated_frame)
            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    duration_s = frame_idx / fps if fps > 0 else 0.0
    alert_timestamps = [round(ev.timestamp, 2) for ev in video_events]
    summary = VideoEvalSummary(
        video=video_path.name,
        resolution=f"{width}x{height}",
        frames=frame_idx,
        duration_s=round(duration_s, 2),
        avg_fps=round(pipeline.detector_tracker.avg_fps, 2),
        mean_infer_ms=round(pipeline.detector_tracker.mean_latency_ms, 2),
        p95_infer_ms=round(pipeline.detector_tracker.p95_latency_ms, 2),
        raw_bag_dets=raw_bag_dets,
        unique_bag_ids=len(unique_bag_ids),
        highest_state=highest_state,
        max_attended_s=round(max_attended_s, 2),
        max_countdown_s=round(max_countdown_s, 2),
        alert_count=len(video_events),
        first_alert_s=alert_timestamps[0] if alert_timestamps else None,
        alert_timestamps_s=alert_timestamps,
    )
    return summary, video_events


def write_reports(
    output_dir: Path,
    config: LuggagePipelineConfig,
    summaries: list[VideoEvalSummary],
    events: list[AbandonedLuggageEvent],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "aboda_benchmark.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "video",
                "resolution",
                "frames",
                "duration_s",
                "avg_fps",
                "mean_infer_ms",
                "p95_infer_ms",
                "raw_bag_dets",
                "unique_bag_ids",
                "highest_state",
                "max_attended_s",
                "max_countdown_s",
                "alert_count",
                "first_alert_s",
                "alert_timestamps_s",
            ]
        )
        for s in summaries:
            writer.writerow(
                [
                    s.video,
                    s.resolution,
                    s.frames,
                    s.duration_s,
                    s.avg_fps,
                    s.mean_infer_ms,
                    s.p95_infer_ms,
                    s.raw_bag_dets,
                    s.unique_bag_ids,
                    s.highest_state,
                    s.max_attended_s,
                    s.max_countdown_s,
                    s.alert_count,
                    "" if s.first_alert_s is None else s.first_alert_s,
                    ";".join(map(str, s.alert_timestamps_s)),
                ]
            )

    total_frames = sum(s.frames for s in summaries)
    total_alerts = sum(s.alert_count for s in summaries)
    weighted_ms = (
        sum(s.mean_infer_ms * s.frames for s in summaries) / total_frames
        if total_frames > 0
        else 0.0
    )
    overall_fps = 1000.0 / weighted_ms if weighted_ms > 0 else 0.0

    md_lines = [
        "# ABODA Zero-Training Benchmark Report",
        "",
        f"- **Model:** `{config.detector.model_path}` (imgsz=`{config.detector.imgsz}`, conf=`{config.detector.conf}`, FP16=`{config.detector.half}`, device=`{config.detector.device}`)",
        f"- **Tracker:** `{config.tracker.config}` | **Dual-BG Hybrid:** `{config.dual_bg_hybrid.enable_dual_bg_hybrid}`",
        f"- **Distance Scale:** `scale_mode={config.distance.scale_mode}` (`pixels_per_meter={config.distance.pixels_per_meter}`, `person_height_m={config.distance.person_height_m}`)",
        f"- **5m Owner Proximity Threshold:** `{config.state_machine.owner_proximity_radius_m} m` | **Abandon Dwell Threshold:** `{config.state_machine.abandon_threshold_sec} s`",
        f"- **Videos Evaluated:** `{len(summaries)}` | **Total Frames:** `{total_frames}` | **Total Tier-2 Alerts:** `{total_alerts}`",
        f"- **Weighted Mean Inference Latency:** `{weighted_ms:.2f} ms/frame` (**{overall_fps:.2f} FPS**)",
        "",
        "| Video | Res | Frames | Avg FPS | Mean ms | Raw Bag Dets | Unique Bag IDs | Highest State | Max Attended (s) | Max Countdown (s) | Alerts | First Alert (s) | Alert Timestamps (s) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for s in summaries:
        first_str = "-" if s.first_alert_s is None else f"{s.first_alert_s:.2f}"
        ts_str = ", ".join(f"{t:.2f}" for t in s.alert_timestamps_s) if s.alert_timestamps_s else "-"
        md_lines.append(
            f"| `{s.video}` | {s.resolution} | {s.frames} | {s.avg_fps:.2f} | "
            f"{s.mean_infer_ms:.2f} | {s.raw_bag_dets} | {s.unique_bag_ids} | "
            f"`{s.highest_state}` | {s.max_attended_s:.2f} | {s.max_countdown_s:.2f} | "
            f"{s.alert_count} | {first_str} | {ts_str} |"
        )

    md_path = output_dir / "aboda_benchmark.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    events_path = output_dir / "aboda_events.jsonl"
    with events_path.open("w", encoding="utf-8") as f:
        for ev in events:
            f.write(ev.model_dump_json() + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate RedLine AI Abandoned Luggage pipeline on held-out ABODA videos."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "luggage_config.yaml",
        help="Path to luggage YAML config.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=REPO_ROOT / "ABODA-master",
        help="Directory containing ABODA .avi videos.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs",
        help="Output directory for previews and CSV/Markdown reports.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Optional detector weights override (e.g., yolo26m.pt, yolo26s.pt, yolo11m.pt, yolov8m.pt).",
    )
    parser.add_argument(
        "--videos",
        nargs="+",
        default=None,
        help="Optional subset of videos to evaluate (e.g., --videos video1.avi video2.avi).",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Skip saving annotated preview videos for fast FPS sweeps.",
    )
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="Enable optional Stage-3 Dual-Rate MOG2 background subtraction hybrid.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Optional detector confidence threshold override (e.g., 0.15).",
    )
    parser.add_argument(
        "--abandon-sec",
        type=float,
        default=None,
        help="Optional unattended dwell threshold override in seconds (e.g., 15.0).",
    )
    parser.add_argument(
        "--scale-mode",
        choices=["fixed", "person_height", "perspective"],
        default=None,
        help="Optional distance fallback scale mode override.",
    )
    parser.add_argument(
        "--tracker",
        type=str,
        default=None,
        help="Optional tracker YAML override (e.g. vision_engine/configs/redline_tracker.yaml or botsort.yaml).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="Optional detector input resolution override (e.g., 640, 960).",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional run name used for alert snapshot folder (outputs/<run_name>_snapshots).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = LuggagePipelineConfig.from_yaml(args.config)
    if args.weights:
        cfg.detector.model_path = args.weights
    if args.hybrid:
        cfg.dual_bg_hybrid.enable_dual_bg_hybrid = True
    if args.conf is not None:
        cfg.detector.conf = args.conf
    if args.abandon_sec is not None:
        cfg.state_machine.abandon_threshold_sec = args.abandon_sec
    if args.scale_mode is not None:
        cfg.distance.scale_mode = args.scale_mode
    if args.tracker is not None:
        cfg.tracker.config = args.tracker
    if args.imgsz is not None:
        cfg.detector.imgsz = args.imgsz

    run_name = args.run_name or args.output_dir.name
    videos = _discover_videos(args.input_dir, args.videos)
    preview_dir = None if args.no_preview else (args.output_dir / "aboda_previews")
    snapshot_dir = REPO_ROOT / "outputs" / f"{run_name}_snapshots"

    print(
        f"[ABODA Eval] Run={run_name} | Model={cfg.detector.model_path} | "
        f"imgsz={cfg.detector.imgsz} | conf={cfg.detector.conf} | "
        f"Tracker={cfg.tracker.config} | Half={cfg.detector.half} | "
        f"DualBG={cfg.dual_bg_hybrid.enable_dual_bg_hybrid} | "
        f"Scale={cfg.distance.scale_mode} | Abandon={cfg.state_machine.abandon_threshold_sec}s | "
        f"Videos={len(videos)}"
    )
    pipeline = AbandonedLuggagePipeline(cfg)

    summaries: list[VideoEvalSummary] = []
    all_events: list[AbandonedLuggageEvent] = []
    for idx, video_path in enumerate(videos, start=1):
        print(f"[{idx}/{len(videos)}] Processing {video_path.name}...", flush=True)
        summary, video_events = evaluate_video(pipeline, video_path, preview_dir, snapshot_dir)
        summaries.append(summary)
        all_events.extend(video_events)
        print(
            f"  -> {summary.frames} frames | {summary.avg_fps:.2f} FPS ({summary.mean_infer_ms:.2f} ms) | "
            f"Bags={summary.raw_bag_dets} ({summary.unique_bag_ids} IDs) | "
            f"MaxState={summary.highest_state} | Att={summary.max_attended_s:.1f}s | "
            f"Cdn={summary.max_countdown_s:.1f}s | Alerts={summary.alert_count} {summary.alert_timestamps_s}"
        )

    write_reports(args.output_dir, cfg, summaries, all_events)
    print(f"[ABODA Eval] Reports written to {args.output_dir}")


if __name__ == "__main__":
    main()
