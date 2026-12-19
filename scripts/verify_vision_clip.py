"""Standalone CLI verification script for RedLine AI pose, tracker, RedLine & hybrid fall engine."""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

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

from vision_engine.track_safety.pipeline import TrackSafetyPipeline
from vision_engine.track_safety.schemas import TrackSafetyConfig


def _parse_polygon_arg(raw: str) -> list[list[float]]:
    pts: list[list[float]] = []
    for token in raw.strip().split(";"):
        token = token.strip()
        if not token:
            continue
        xs, ys = token.split(",", 1)
        pts.append([float(xs.strip()), float(ys.strip())])
    if len(pts) < 3:
        raise ValueError(f"--polygon requires at least 3 'x,y' points separated by ';', got: {raw}")
    return pts


def _interactive_draw_polygon(first_frame: np.ndarray) -> list[list[float]]:
    """Open an OpenCV click-to-draw polygon window on Frame 0."""
    points: list[tuple[int, int]] = []
    win_name = "RedLine Polygon Setup (L-Click: Add | R-Click/Z: Undo | Enter: Confirm | Esc: Cancel)"

    def _on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win_name, _on_mouse)
    try:
        while True:
            canvas = first_frame.copy()
            if points:
                arr = np.asarray(points, dtype=np.int32)
                if len(points) >= 3:
                    ov = canvas.copy()
                    cv2.fillPoly(ov, [arr], (0, 0, 220))
                    cv2.addWeighted(ov, 0.25, canvas, 0.75, 0, canvas)
                    cv2.polylines(canvas, [arr], True, (0, 0, 255), 2, cv2.LINE_AA)
                elif len(points) == 2:
                    cv2.line(canvas, points[0], points[1], (0, 0, 255), 2, cv2.LINE_AA)
                for i, p in enumerate(points):
                    cv2.circle(canvas, p, 5, (0, 255, 255), -1, cv2.LINE_AA)
                    cv2.putText(canvas, str(i + 1), (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(
                canvas,
                f"Points: {len(points)} (min 3) | ENTER=Confirm | Z/RClick=Undo | ESC=Cancel",
                (16, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(win_name, canvas)
            key = cv2.waitKey(30) & 0xFF
            if key in (13, 10, ord("c"), ord("C")) and len(points) >= 3:
                return [[float(x), float(y)] for x, y in points]
            if key in (ord("z"), ord("Z")) and points:
                points.pop()
            if key == 27:
                raise RuntimeError("Polygon selection cancelled by user.")
    finally:
        cv2.destroyWindow(win_name)


def _gpu_vram_used_mb() -> float:
    try:
        import pynvml  # type: ignore[import-not-found]

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        return float(pynvml.nvmlDeviceGetMemoryInfo(handle).used) / (1024.0 * 1024.0)
    except Exception:
        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated(0)) / (1024.0 * 1024.0)
        return 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify upgraded RedLine AI vision pipeline on a video clip.")
    parser.add_argument("--video", type=Path, required=True, help="Path to input CCTV/test video.")
    parser.add_argument("--polygon", type=str, default=None, help='Polygon vertices "x1,y1;x2,y2;x3,y3;..."')
    parser.add_argument("--auto-seg", action="store_true", help="Use RailRakshak auto polygon instead of GUI prompt.")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs" / "debug_verified.mp4")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "track_safety_config.yaml")
    parser.add_argument("--model", type=str, default=None, help="Optional pose model override (e.g. weights/yolo26s-pose.pt).")
    parser.add_argument("--imgsz", type=int, default=None, help="Optional pose inference size override.")
    parser.add_argument("--debug-overlay", action="store_true", help="Render ang/h/stgcn diagnostics below each person.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional limit on processed frames.")
    parser.add_argument("--seg-refresh-sec", type=float, default=None, help="Optional seg refresh interval override.")
    args = parser.parse_args()

    if not args.video.exists():
        raise FileNotFoundError(f"Video not found: {args.video}")

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {args.video}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0.0 or fps > 120.0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok0, first_frame = cap.read()
    if not ok0 or first_frame is None:
        cap.release()
        raise RuntimeError(f"Could not read first frame from {args.video}")

    manual_points: list[list[float]] | None = None
    if args.polygon is not None:
        manual_points = _parse_polygon_arg(args.polygon)
    elif not args.auto_seg:
        manual_points = _interactive_draw_polygon(first_frame)

    cfg = TrackSafetyConfig.from_yaml(args.config)
    cfg.camera_id = args.video.stem
    if args.model is not None:
        cfg.pose_tracker.model_path = args.model
    if args.imgsz is not None:
        cfg.pose_tracker.imgsz = int(args.imgsz)
    if args.debug_overlay:
        cfg.visualizer.debug_overlay = True
    if args.seg_refresh_sec is not None:
        cfg.track_polygon.refresh_interval_sec = float(args.seg_refresh_sec)
        if args.seg_refresh_sec < 5.0:
            cfg.track_polygon.warmup_frames = 1
            cfg.track_polygon.protect_person_refresh = False

    pipeline = TrackSafetyPipeline(cfg)
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.reset_peak_memory_stats(0)
    if manual_points is not None:
        pipeline.polygon_manager.set_manual_polygon(
            manual_points,
            safety_margin_px=cfg.track_polygon.safety_margin_px,
            ref_size=(width, height),
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open output video writer: {args.output}")

    unique_ids: set[int] = set()
    alerts_by_id: dict[int, list[str]] = defaultdict(list)
    total_times_ms: list[float] = []
    pose_times_ms: list[float] = []
    stgcn_times_ms: list[float] = []
    peak_vram_mb = _gpu_vram_used_mb()
    frame_idx = 0

    try:
        frame = first_frame
        grab_ms = 0.0
        while True:
            if args.max_frames is not None and frame_idx >= args.max_frames:
                break
            res = pipeline.process_frame(
                frame,
                timestamp=frame_idx / fps,
                grab_ms=grab_ms,
                draw=True,
            )
            total_times_ms.append(res.total_path_a_ms)
            pose_times_ms.append(res.pose_ms)
            stgcn_times_ms.append(res.stgcn_ms)
            for snap in res.snapshots:
                unique_ids.add(snap.person_id)
            for ev in res.events:
                alerts_by_id[ev.person_id].append(f"{ev.alert_label}@t={ev.timestamp:.2f}s(T{ev.tier})")
            if res.annotated_frame is not None:
                writer.write(res.annotated_frame)
            if frame_idx % 15 == 0:
                peak_vram_mb = max(peak_vram_mb, _gpu_vram_used_mb())
            frame_idx += 1

            tg0 = time.perf_counter()
            ok, frame = cap.read()
            grab_ms = (time.perf_counter() - tg0) * 1000.0
            if not ok or frame is None:
                break
    finally:
        cap.release()
        writer.release()

    peak_vram_mb = max(peak_vram_mb, _gpu_vram_used_mb())
    steady = slice(1, None) if len(total_times_ms) > 5 else slice(None)
    mean_ms = float(np.mean(total_times_ms[steady])) if total_times_ms else 0.0
    p95_ms = float(np.percentile(total_times_ms[steady], 95)) if total_times_ms else 0.0
    mean_pose_ms = float(np.mean(pose_times_ms[steady])) if pose_times_ms else 0.0
    mean_stgcn_ms = float(np.mean(stgcn_times_ms[steady])) if stgcn_times_ms else 0.0
    avg_fps = (1000.0 / mean_ms) if mean_ms > 0.0 else 0.0
    torch_peak_mb = (
        float(torch.cuda.max_memory_allocated(0)) / (1024.0 * 1024.0)
        if torch.cuda.is_available()
        else 0.0
    )

    print("\n=== RedLine AI Vision Verification Summary ===")
    print(f"Video          : {args.video} ({width}x{height}, {frame_idx} frames @ {fps:.1f} FPS)")
    print(f"Output MP4     : {args.output}")
    print(f"Pose Model     : {pipeline.pose_tracker.resolved_model_path} (imgsz={cfg.pose_tracker.imgsz})")
    print(f"Tracker Config : {pipeline.pose_tracker.active_tracker}")
    print(f"Latency (Mean) : {mean_ms:.2f} ms  |  P95: {p95_ms:.2f} ms  |  Avg FPS: {avg_fps:.2f}")
    print(f"Breakdown      : Pose={mean_pose_ms:.2f} ms  |  ST-GCN={mean_stgcn_ms:.2f} ms")
    print(f"Peak GPU VRAM  : {peak_vram_mb:.1f} MB (GPU total used) | PyTorch peak alloc: {torch_peak_mb:.1f} MB")
    print(f"Unique IDs     : {len(unique_ids)} {sorted(unique_ids)}")
    print("Per-ID Alerts  :")
    if not alerts_by_id:
        print("  (none)")
    else:
        for pid in sorted(alerts_by_id):
            print(f"  ID:{pid:<4} -> {', '.join(alerts_by_id[pid])}")


if __name__ == "__main__":
    main()
