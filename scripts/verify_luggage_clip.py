"""Standalone CLI verification & concurrent Path A benchmark for RedLine AI Luggage v2."""

from __future__ import annotations

import argparse
from collections import defaultdict
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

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

from vision_engine.luggage.pipeline import (
    AbandonedLuggagePipeline,
    pose_detections_to_luggage_persons,
)
from vision_engine.luggage.schemas import BAG_CLASS_IDS, BagState, LuggagePipelineConfig

_STATE_RANK: dict[str, int] = {
    "NONE": 0,
    BagState.CARRIED.value: 1,
    BagState.MOVING.value: 2,
    BagState.STATIC_ATTENDED.value: 3,
    BagState.UNATTENDED_COUNTDOWN.value: 4,
    BagState.TIER_2_ABANDONED_ALERT.value: 5,
}


def _parse_polygon_arg(raw: str) -> list[list[float]]:
    pts: list[list[float]] = []
    for token in raw.strip().split(";"):
        token = token.strip()
        if not token:
            continue
        xs, ys = token.split(",", 1)
        pts.append([float(xs.strip()), float(ys.strip())])
    if len(pts) < 3:
        raise ValueError(f"Polygon requires >= 3 'x,y' points separated by ';', got: {raw}")
    return pts


def _interactive_draw_polygon(first_frame: np.ndarray, title: str) -> list[list[float]]:
    """Open an OpenCV click-to-draw polygon window on Frame 0."""
    points: list[tuple[int, int]] = []
    win_name = f"{title} (L-Click: Add | R-Click/Z: Undo | Enter: Confirm | Esc: Cancel)"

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
                    cv2.fillPoly(ov, [arr], (160, 210, 40))
                    cv2.addWeighted(ov, 0.22, canvas, 0.78, 0, canvas)
                    cv2.polylines(canvas, [arr], True, (180, 240, 60), 2, cv2.LINE_AA)
                elif len(points) == 2:
                    cv2.line(canvas, points[0], points[1], (180, 240, 60), 2, cv2.LINE_AA)
                for i, p in enumerate(points):
                    cv2.circle(canvas, p, 5, (0, 255, 255), -1, cv2.LINE_AA)
                    cv2.putText(
                        canvas,
                        str(i + 1),
                        (p[0] + 6, p[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1,
                    )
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
                raise RuntimeError("ROI selection cancelled by user.")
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
    parser = argparse.ArgumentParser(
        description="Verify RedLine AI Abandoned Luggage v2 (standalone or concurrent with Track Safety)."
    )
    parser.add_argument("--video", type=Path, required=True, help="Path to input video clip.")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs" / "debug_luggage_verified.mp4")
    parser.add_argument("--no-video", action="store_true", help="Skip writing annotated MP4 (benchmark only).")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "luggage_config.yaml")
    parser.add_argument("--track-config", type=Path, default=REPO_ROOT / "configs" / "track_safety_config.yaml")
    parser.add_argument("--roi", type=str, default=None, help='Monitored ROI polygon "x1,y1;x2,y2;..."')
    parser.add_argument("--exclude", action="append", default=[], help='Exclusion polygon "x1,y1;x2,y2;..." (repeatable)')
    parser.add_argument("--draw-roi", action="store_true", help="Interactively click-to-draw monitored ROI on Frame 0.")
    parser.add_argument("--hybrid", action="store_true", help="Enable hardened Dual-BG hybrid.")
    parser.add_argument("--weights", type=str, default=None, help="Optional luggage detector weights override.")
    parser.add_argument("--imgsz", type=int, default=None, help="Optional luggage detector imgsz override.")
    parser.add_argument("--conf", type=float, default=None, help="Optional luggage detector conf override.")
    parser.add_argument("--abandon-sec", type=float, default=None, help="Optional abandonment threshold seconds.")
    parser.add_argument(
        "--scale-mode",
        choices=["fixed", "person_height", "perspective"],
        default=None,
        help="Optional distance scale mode override.",
    )
    parser.add_argument("--debug-overlay", action="store_true", help="Render owner_score/ppm/bg_diff diagnostics.")
    parser.add_argument(
        "--with-track-safety",
        action="store_true",
        help="Run TrackSafetyPipeline concurrently with shared PoseTracker persons + bag stride.",
    )
    parser.add_argument(
        "--bag-stride",
        type=int,
        default=None,
        help="Bag detection frame stride in concurrent mode (default: config value, 2).",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Optional limit on processed frames.")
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

    roi_pts = _parse_polygon_arg(args.roi) if args.roi else None
    if args.draw_roi and roi_pts is None:
        roi_pts = _interactive_draw_polygon(first_frame, "RedLine Monitored Platform ROI")
    ex_polys = [_parse_polygon_arg(raw) for raw in args.exclude]

    cfg = LuggagePipelineConfig.from_yaml(args.config)
    cfg.camera_id = args.video.stem
    if args.weights:
        cfg.detector.model_path = args.weights
    if args.imgsz is not None:
        cfg.detector.imgsz = int(args.imgsz)
    if args.conf is not None:
        cfg.detector.conf = float(args.conf)
    if args.abandon_sec is not None:
        cfg.state_machine.abandon_threshold_sec = float(args.abandon_sec)
    if args.scale_mode is not None:
        cfg.distance.scale_mode = args.scale_mode
    if args.hybrid:
        cfg.dual_bg_hybrid.enable_dual_bg_hybrid = True
    if args.debug_overlay:
        cfg.visualizer.debug_overlay = True
    if roi_pts is not None:
        cfg.dual_bg_hybrid.monitored_roi_polygon = roi_pts
        cfg.dual_bg_hybrid.roi_ref_size = (width, height)
    if ex_polys:
        cfg.dual_bg_hybrid.exclusion_polygons = ex_polys
        cfg.dual_bg_hybrid.roi_ref_size = (width, height)

    track_pipeline = None
    bag_stride = 1
    if args.with_track_safety:
        from vision_engine.track_safety.pipeline import TrackSafetyPipeline
        from vision_engine.track_safety.schemas import TrackSafetyConfig

        t_cfg = TrackSafetyConfig.from_yaml(args.track_config)
        t_cfg.camera_id = args.video.stem
        if args.debug_overlay:
            t_cfg.visualizer.debug_overlay = True
        track_pipeline = TrackSafetyPipeline(t_cfg)
        cfg.detector.target_classes = sorted(BAG_CLASS_IDS)
        cfg.visualizer.show_hud = False
        cfg.visualizer.show_person_boxes = False
        bag_stride = max(1, int(args.bag_stride if args.bag_stride is not None else cfg.detector.bag_detect_stride))

    luggage_pipeline = AbandonedLuggagePipeline(cfg)

    # 3-frame CUDA warm-up for steady-state timing accuracy
    dummy = np.zeros((height, width, 3), dtype=np.uint8)
    if track_pipeline is not None:
        for _ in range(3):
            track_pipeline.pose_tracker.track_frame(dummy)
        track_pipeline.reset(camera_id=args.video.stem)
    for _ in range(3):
        luggage_pipeline.detector_tracker.track_frame(dummy)
    luggage_pipeline.reset(camera_id=args.video.stem)

    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.reset_peak_memory_stats(0)

    writer = None
    if not args.no_video:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open VideoWriter: {args.output}")

    total_times_ms: list[float] = []
    luggage_times_ms: list[float] = []
    pose_times_ms: list[float] = []
    stgcn_times_ms: list[float] = []
    bag_peak_state: dict[int, str] = {}
    bag_owner: dict[int, int | None] = {}
    alerts_by_bag: dict[int, list[str]] = defaultdict(list)
    peak_vram_mb = _gpu_vram_used_mb()
    frame_idx = 0

    try:
        frame = first_frame
        grab_ms = 0.0
        while True:
            if args.max_frames is not None and frame_idx >= args.max_frames:
                break
            ts = frame_idx / fps
            t0 = time.perf_counter()
            canvas = None
            shared_persons = None

            if track_pipeline is not None:
                t_res = track_pipeline.process_frame(
                    frame, timestamp=ts, grab_ms=grab_ms, draw=(writer is not None)
                )
                canvas = t_res.annotated_frame
                pose_times_ms.append(t_res.pose_ms)
                stgcn_times_ms.append(t_res.stgcn_ms)
                shared_persons = pose_detections_to_luggage_persons(t_res.pose_detections)

            run_bags = (frame_idx % bag_stride) == 0
            l_res = luggage_pipeline.process_frame(
                frame,
                timestamp=ts,
                draw=(writer is not None and canvas is None),
                external_persons=shared_persons,
                run_bag_detector=run_bags,
            )
            luggage_times_ms.append(l_res.total_ms)

            if writer is not None:
                if canvas is None:
                    canvas = l_res.annotated_frame
                else:
                    mon_poly, resolved_ex = luggage_pipeline.roi_manager.get_polygons((height, width))
                    canvas = luggage_pipeline.visualizer.draw(
                        frame=canvas,
                        detections=l_res.detections,
                        snapshots=l_res.snapshots,
                        camera_id=cfg.camera_id,
                        inference_ms=l_res.inference_ms,
                        avg_fps=luggage_pipeline.detector_tracker.avg_fps,
                        owner_proximity_radius_m=cfg.state_machine.owner_proximity_radius_m,
                        monitored_polygon=mon_poly,
                        exclusion_polygons=resolved_ex,
                    )

            total_ms = grab_ms + (time.perf_counter() - t0) * 1000.0
            total_times_ms.append(total_ms)

            for snap in l_res.snapshots:
                prev_st = bag_peak_state.get(snap.bag_id, "NONE")
                if _STATE_RANK[snap.state.value] > _STATE_RANK[prev_st]:
                    bag_peak_state[snap.bag_id] = snap.state.value
                bag_owner[snap.bag_id] = snap.owner_id
            for ev in l_res.events:
                alerts_by_bag[ev.bag_id].append(f"t={ev.timestamp:.2f}s(dwell={ev.dwell_sec:.1f}s)")

            if writer is not None and canvas is not None:
                writer.write(canvas)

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
        if writer is not None:
            writer.release()

    peak_vram_mb = max(peak_vram_mb, _gpu_vram_used_mb())
    steady = slice(1, None) if len(total_times_ms) > 5 else slice(None)
    mean_ms = float(np.mean(total_times_ms[steady])) if total_times_ms else 0.0
    p95_ms = float(np.percentile(total_times_ms[steady], 95)) if total_times_ms else 0.0
    mean_lug_ms = float(np.mean(luggage_times_ms[steady])) if luggage_times_ms else 0.0
    avg_fps = (1000.0 / mean_ms) if mean_ms > 0.0 else 0.0
    torch_peak_mb = (
        float(torch.cuda.max_memory_allocated(0)) / (1024.0 * 1024.0)
        if torch.cuda.is_available()
        else 0.0
    )

    print("\n=== RedLine AI Luggage v2 Verification Summary ===")
    mode_label = f"CONCURRENT (Track Safety + Luggage, stride={bag_stride})" if track_pipeline else "STANDALONE (Luggage Only)"
    print(f"Mode           : {mode_label}")
    print(f"Video          : {args.video} ({width}x{height}, {frame_idx} frames @ {fps:.1f} FPS)")
    if not args.no_video:
        print(f"Output MP4     : {args.output}")
    print(f"Bag Model      : {luggage_pipeline.detector_tracker.resolved_model_path} (imgsz={cfg.detector.imgsz}, conf={cfg.detector.conf})")
    print(f"Tracker Config : {luggage_pipeline.detector_tracker.active_tracker}")
    print(f"Scale / DualBG : {cfg.distance.scale_mode} (persp_curve={luggage_pipeline.distance_estimator.has_perspective_curve}) | DualBG={cfg.dual_bg_hybrid.enable_dual_bg_hybrid}")
    print(f"Path A Latency : Mean={mean_ms:.2f} ms | P95={p95_ms:.2f} ms | Avg FPS={avg_fps:.2f}")
    if track_pipeline is not None and pose_times_ms:
        print(
            f"Stage Breakdown: Pose={float(np.mean(pose_times_ms[steady])):.2f} ms | "
            f"ST-GCN={float(np.mean(stgcn_times_ms[steady])):.2f} ms | "
            f"Luggage={mean_lug_ms:.2f} ms"
        )
    else:
        print(f"Stage Breakdown: Luggage Total={mean_lug_ms:.2f} ms | Infer={luggage_pipeline.detector_tracker.mean_latency_ms:.2f} ms")
    print(f"Peak GPU VRAM  : {peak_vram_mb:.1f} MB (GPU total used) | PyTorch peak alloc: {torch_peak_mb:.1f} MB")
    print(f"Unique Bags    : {len(bag_peak_state)}")
    print("Per-Bag Timeline:")
    if not bag_peak_state:
        print("  (none)")
    else:
        for bid in sorted(bag_peak_state):
            al = ", ".join(alerts_by_bag[bid]) if bid in alerts_by_bag else "-"
            print(f"  Bag:{bid:<6} | Owner:{str(bag_owner.get(bid)):<4} | Peak:{bag_peak_state[bid]:<23} | Alerts:{al}")


if __name__ == "__main__":
    main()
