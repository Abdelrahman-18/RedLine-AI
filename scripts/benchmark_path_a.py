"""End-to-end Path A latency and safety benchmark on sample rail videos."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / ".cache" / "ultralytics"
TMP_DIR = REPO_ROOT / ".tmp"
for d in (CACHE_DIR, TMP_DIR):
    d.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(CACHE_DIR))
os.environ.setdefault("TMP", str(TMP_DIR))
os.environ.setdefault("TEMP", str(TMP_DIR))

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shapely.geometry import MultiPolygon, Polygon

from vision_engine.track_safety.pipeline import TrackSafetyPipeline
from vision_engine.track_safety.schemas import TrackIntrusionEvent, TrackSafetyConfig


def _draw_polygon_debug_frame(
    frame: np.ndarray,
    pipeline: TrackSafetyPipeline,
    res: object,
    out_path: Path,
) -> None:
    """Save mid-frame visual verification overlay: green raw rail masks + red bridged polygon + poses."""
    canvas = frame.copy()
    raw_mask = pipeline.polygon_manager.last_raw_rail_mask
    poly = pipeline.polygon_manager.cached_polygon
    if poly is not None and not poly.is_empty:
        geoms = list(poly.geoms) if isinstance(poly, MultiPolygon) else [poly]
        red_overlay = canvas.copy()
        for g in geoms:
            if not isinstance(g, Polygon) or g.is_empty:
                continue
            pts = np.round(np.asarray(g.exterior.coords)).astype(np.int32)
            cv2.fillPoly(red_overlay, [pts], (0, 0, 220))
        canvas = cv2.addWeighted(red_overlay, 0.25, canvas, 0.75, 0.0)
        for g in geoms:
            if not isinstance(g, Polygon) or g.is_empty:
                continue
            pts = np.round(np.asarray(g.exterior.coords)).astype(np.int32)
            cv2.polylines(canvas, [pts], isClosed=True, color=(0, 0, 255), thickness=3)

    if raw_mask is not None and raw_mask.shape[:2] == canvas.shape[:2] and np.any(raw_mask):
        green_layer = canvas.copy()
        green_layer[raw_mask > 0] = (0, 255, 0)
        canvas = cv2.addWeighted(green_layer, 0.35, canvas, 0.65, 0.0)
        raw_cnts, _ = cv2.findContours(raw_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, raw_cnts, -1, (0, 255, 0), 2)

    for snap in getattr(res, "snapshots", []):
        x1, y1, x2, y2 = [int(round(v)) for v in snap.bbox]
        color = (0, 0, 255) if snap.tier == 1 else ((0, 165, 255) if snap.tier == 2 or snap.in_track_zone else (0, 255, 0))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        for ax, ay in snap.foot_points:
            cv2.circle(canvas, (int(round(ax)), int(round(ay))), 5, (255, 255, 0), -1)
        zone_lbl = "IN_TRACK" if snap.in_track_zone else "SAFE"
        cv2.putText(
            canvas,
            f"P-{snap.person_id} {zone_lbl} P_fall={snap.fall_probability:.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def _default_sample_videos() -> list[Path]:
    samples_dir = REPO_ROOT / "datasets" / "railrakshak" / "data" / "samples"
    if not samples_dir.exists():
        return []
    return sorted(
        [p for p in samples_dir.iterdir() if p.is_file() and p.suffix.lower() in {".mp4", ".avi", ".mkv"}]
    )


def benchmark_video(
    pipeline: TrackSafetyPipeline,
    video_path: Path,
    preview_dir: Path | None,
    debug_dir: Path | None = None,
) -> tuple[dict[str, object], list[TrackIntrusionEvent]]:
    pipeline.reset(camera_id=video_path.stem)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0.0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    debug_frame_idx = (total_frames // 2) if total_frames > 0 else 96

    writer = None
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        out_path = preview_dir / f"{video_path.stem}_path_a.mp4"
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open VideoWriter for {out_path}")

    grab_times: list[float] = []
    pose_times: list[float] = []
    seg_times: list[float] = []
    stgcn_times: list[float] = []
    shapely_times: list[float] = []
    total_times: list[float] = []
    events_all: list[TrackIntrusionEvent] = []
    frame_idx = 0

    try:
        while True:
            tg0 = time.perf_counter()
            ok, frame = cap.read()
            grab_ms = (time.perf_counter() - tg0) * 1000.0
            if not ok:
                break

            res = pipeline.process_frame(
                frame,
                timestamp=frame_idx / fps,
                grab_ms=grab_ms,
                draw=(writer is not None),
            )
            grab_times.append(res.grab_ms)
            pose_times.append(res.pose_ms)
            if res.seg_ms > 0.0:
                seg_times.append(res.seg_ms)
            stgcn_times.append(res.stgcn_ms)
            shapely_times.append(res.shapely_ms)
            total_times.append(res.total_path_a_ms)
            if res.events:
                events_all.extend(res.events)

            if writer is not None and res.annotated_frame is not None:
                writer.write(res.annotated_frame)
            if debug_dir is not None and frame_idx == debug_frame_idx:
                _draw_polygon_debug_frame(
                    frame,
                    pipeline,
                    res,
                    debug_dir / f"polygon_debug_{video_path.stem}.jpg",
                )
            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    # Drop frame 0 warmup spike from steady-state mean/P95 if > 5 frames exist
    steady = slice(1, None) if len(total_times) > 5 else slice(None)
    mean_total = float(np.mean(total_times[steady]))
    p95_total = float(np.percentile(total_times[steady], 95))
    tier1_cnt = sum(1 for e in events_all if e.tier == 1)
    tier2_cnt = sum(1 for e in events_all if e.tier == 2)

    summary = {
        "video": video_path.name,
        "resolution": f"{width}x{height}",
        "frames": frame_idx,
        "avg_fps": round(1000.0 / mean_total if mean_total > 0 else 0.0, 2),
        "grab_ms": round(float(np.mean(grab_times[steady])), 2),
        "pose_ms": round(float(np.mean(pose_times[steady])), 2),
        "seg_refresh_ms": round(float(np.mean(seg_times)) if seg_times else 0.0, 2),
        "seg_refreshes": len(seg_times),
        "blocked_refreshes": pipeline.polygon_manager.blocked_refresh_count,
        "refresh_interval_sec": pipeline.config.track_polygon.refresh_interval_sec,
        "stgcn_ms": round(float(np.mean(stgcn_times[steady])), 2),
        "shapely_ms": round(float(np.mean(shapely_times[steady])), 3),
        "total_mean_ms": round(mean_total, 2),
        "total_p95_ms": round(p95_total, 2),
        "tier1_events": tier1_cnt,
        "tier2_events": tier2_cnt,
    }
    return summary, events_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Path A Track Safety Pipeline.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "track_safety_config.yaml")
    parser.add_argument("--videos", nargs="+", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs")
    parser.add_argument(
        "--seg-refresh-sec",
        type=float,
        default=None,
        help="Override track polygon refresh interval in seconds (e.g. 0.5 for moving-cab demos).",
    )
    parser.add_argument("--append-report", action="store_true", help="Append rows to existing benchmark report.")
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args()

    videos = args.videos or _default_sample_videos()
    if not videos:
        raise FileNotFoundError("No videos provided and no samples found in datasets/railrakshak/data/samples.")

    cfg = TrackSafetyConfig.from_yaml(args.config)
    if args.seg_refresh_sec is not None:
        cfg.track_polygon.refresh_interval_sec = float(args.seg_refresh_sec)
        if cfg.track_polygon.refresh_interval_sec < 5.0:
            cfg.track_polygon.warmup_frames = 1
            cfg.track_polygon.protect_person_refresh = False

    pipeline = TrackSafetyPipeline(cfg)
    preview_dir = None if args.no_preview else (args.output_dir / "path_a_previews")

    summaries: list[dict[str, object]] = []
    all_events: list[TrackIntrusionEvent] = []
    for idx, vp in enumerate(videos, start=1):
        print(f"[{idx}/{len(videos)}] Benchmarking {vp.name}...", flush=True)
        summary, events = benchmark_video(pipeline, vp, preview_dir, debug_dir=args.output_dir)
        summaries.append(summary)
        all_events.extend(events)
        print(
            f"  -> {summary['frames']} frames | {summary['avg_fps']} FPS | "
            f"Total={summary['total_mean_ms']}ms (P95={summary['total_p95_ms']}ms) | "
            f"Pose={summary['pose_ms']}ms ST-GCN={summary['stgcn_ms']}ms Shapely={summary['shapely_ms']}ms | "
            f"SegRefreshes={summary['seg_refreshes']} Blocked={summary['blocked_refreshes']} | "
            f"T1={summary['tier1_events']} T2={summary['tier2_events']}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    md_path = args.output_dir / "path_a_benchmark.md"
    events_path = args.output_dir / "path_a_events.jsonl"

    new_rows = [
        f"| `{s['video']}` | {s['resolution']} | {s['frames']} | {s['avg_fps']} | "
        f"{s['grab_ms']} | {s['pose_ms']} | {s['seg_refresh_ms']} × {s['seg_refreshes']} ({s['refresh_interval_sec']}s) | "
        f"{s['stgcn_ms']} | {s['shapely_ms']} | **{s['total_mean_ms']}** | {s['total_p95_ms']} | "
        f"{s['tier1_events']} | {s['tier2_events']} |"
        for s in summaries
    ]

    if args.append_report and md_path.exists():
        existing_lines = md_path.read_text(encoding="utf-8").splitlines()
        md_lines = existing_lines + new_rows
    else:
        md_lines = [
            "# Path A Deterministic Track Safety Benchmark Report",
            "",
            f"- **Pose Model:** `{cfg.pose_tracker.model_path}` (`{cfg.pose_tracker.tracker}`, FP16=`{cfg.pose_tracker.half}`)",
            f"- **ST-GCN Classifier:** `{cfg.fall_classifier.weights_path}` (`T={cfg.fall_classifier.window_size}`)",
            f"- **Track Polygon Seg Model:** `{cfg.track_polygon.seg_model_path}` (`margin={cfg.track_polygon.safety_margin_px}px`, `scanline_bridging={cfg.track_polygon.enable_scanline_bridging}`)",
            "- **Hard SLA:** `< 500 ms` per frame (zero LLM calls, zero cloud calls, zero direct DB writes)",
            "",
            "| Video | Res | Frames | Avg FPS | Grab (ms) | Pose (ms) | Seg Refresh (ms × n @ interval) | ST-GCN (ms) | Shapely (ms) | Total Mean (ms) | Total P95 (ms) | Tier-1 | Tier-2 |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            *new_rows,
        ]

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    mode = "a" if (args.append_report and events_path.exists()) else "w"
    with events_path.open(mode, encoding="utf-8") as f:
        for ev in all_events:
            f.write(ev.model_dump_json() + "\n")
    print(f"[Path A Benchmark] Report saved to {md_path}")


if __name__ == "__main__":
    main()
