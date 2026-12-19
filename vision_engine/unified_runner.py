"""Unified Path A GPU Vision Orchestrator (Track Safety + Abandoned Luggage -> Redis)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any, Optional
import uuid

import cv2
import numpy as np
import redis
import torch

from vision_engine.luggage.pipeline import (
    AbandonedLuggagePipeline,
    pose_detections_to_luggage_persons,
)
from vision_engine.luggage.schemas import (
    BAG_CLASS_IDS,
    AbandonedLuggageEvent,
    LuggagePipelineConfig,
)
from vision_engine.track_safety.pipeline import TrackSafetyPipeline
from vision_engine.track_safety.schemas import TrackIntrusionEvent, TrackSafetyConfig

logger = logging.getLogger("redline.unified_runner")

REPO_ROOT = Path(__file__).resolve().parent.parent
ALERTS_CHANNEL = "redline:alerts"
TELEMETRY_CHANNEL = "redline:telemetry"
PATH_B_QUEUE_KEY = "redline:path_b_queue"


def interlock_key(camera_id: str) -> str:
    return f"redline:interlock:{camera_id}"


def get_gpu_stats() -> dict[str, Any]:
    """Read current GPU 0 utilization/VRAM without blocking inference."""
    try:
        import pynvml  # type: ignore[import-not-found]

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        raw_name = pynvml.nvmlDeviceGetName(handle)
        name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return {
            "available": True,
            "name": name,
            "vram_used_mb": round(float(mem.used) / (1024.0 * 1024.0), 1),
            "vram_total_mb": round(float(mem.total) / (1024.0 * 1024.0), 1),
        }
    except Exception:
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return {
                "available": True,
                "name": torch.cuda.get_device_name(0),
                "vram_used_mb": round(float(torch.cuda.memory_reserved(0)) / (1024.0 * 1024.0), 1),
                "vram_total_mb": round(float(props.total_memory) / (1024.0 * 1024.0), 1),
            }
        return {
            "available": False,
            "name": "CPU",
            "vram_used_mb": 0.0,
            "vram_total_mb": 0.0,
        }


def map_track_event_to_payload(
    ev: TrackIntrusionEvent,
    snapshot_path: str | None = None,
    event_time_iso: str | None = None,
) -> dict[str, Any]:
    """Convert Path A TrackIntrusionEvent into Stage 3 Redis/TimescaleDB alert payload."""
    if ev.alert_label in {"TRACK_INTRUSION", "TRACK_FALL", "PLATFORM_FALL"}:
        mapped_type = ev.alert_label
    elif ev.in_track_zone and ev.fall_probability >= 0.55:
        mapped_type = "TRACK_FALL"
    elif ev.in_track_zone:
        mapped_type = "TRACK_INTRUSION"
    else:
        mapped_type = "PLATFORM_FALL"

    mapped_tier = "TIER_1_CRITICAL" if ev.tier == 1 else "TIER_2_WARNING"
    return {
        "event_id": str(uuid.uuid4()),
        "event_time": event_time_iso or datetime.now(timezone.utc).isoformat(),
        "camera_id": ev.camera_id,
        "event_type": mapped_type,
        "tier": mapped_tier,
        "trigger_interlock": bool(ev.trigger_interlock),
        "confidence": float(ev.fall_probability if ev.fall_probability > 0.0 else 1.0),
        "track_id": int(ev.person_id),
        "snapshot_path": snapshot_path,
        "latency_ms": float(ev.latency_ms),
        "status": "OPEN",
        "metadata_json": {
            "source_event_type": ev.event_type,
            "in_track_zone": bool(ev.in_track_zone),
            "fall_probability": float(ev.fall_probability),
            "bbox": [float(v) for v in ev.bbox],
            "stream_timestamp_sec": float(ev.timestamp),
        },
    }


def map_luggage_event_to_payload(
    ev: AbandonedLuggageEvent,
    latency_ms: float,
    snapshot_path: str | None = None,
    event_time_iso: str | None = None,
) -> dict[str, Any]:
    """Convert Path A AbandonedLuggageEvent into Stage 3 Redis/TimescaleDB alert payload."""
    return {
        "event_id": str(uuid.uuid4()),
        "event_time": event_time_iso or datetime.now(timezone.utc).isoformat(),
        "camera_id": ev.camera_id,
        "event_type": "ABANDONED_LUGGAGE",
        "tier": "TIER_2_WARNING",
        "trigger_interlock": False,
        "confidence": float(ev.confidence),
        "track_id": int(ev.bag_id),
        "snapshot_path": snapshot_path,
        "latency_ms": float(latency_ms),
        "status": "OPEN",
        "metadata_json": {
            "bag_id": int(ev.bag_id),
            "owner_id": ev.owner_id,
            "dwell_sec": float(ev.dwell_sec),
            "owner_distance_m": ev.owner_distance_m,
            "bbox": [float(v) for v in ev.bbox],
            "stream_timestamp_sec": float(ev.timestamp),
        },
    }


class UnifiedCameraRunner:
    """Threaded Path A runner executing Track Safety + Luggage on GPU 0 and publishing to Redis."""

    def __init__(
        self,
        camera_id: str,
        source_uri: str,
        redis_url: str = "redis://127.0.0.1:6379/0",
        enable_track_safety: bool = True,
        enable_luggage: bool = True,
        loop: bool = True,
        seg_refresh_sec: Optional[float] = None,
        manual_polygon: Optional[dict[str, Any]] = None,
        snapshots_dir: Path | str = REPO_ROOT / "outputs" / "live_snapshots",
        track_config_path: Path | str = REPO_ROOT / "configs" / "track_safety_config.yaml",
        luggage_config_path: Path | str = REPO_ROOT / "configs" / "luggage_config.yaml",
        bag_detect_stride: Optional[int] = None,
    ) -> None:
        if not enable_track_safety and not enable_luggage:
            raise ValueError("At least one of enable_track_safety or enable_luggage must be True.")

        self.camera_id = camera_id
        self.source_uri = source_uri
        self.redis_url = redis_url
        self.enable_track_safety = bool(enable_track_safety)
        self.enable_luggage = bool(enable_luggage)
        self.loop = bool(loop)
        self.snapshots_dir = Path(snapshots_dir)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._frame_lock = threading.Lock()
        self._frame_cond = threading.Condition(self._frame_lock)
        self._latest_jpeg: Optional[bytes] = None
        self._frame_seq: int = 0

        self._stats_lock = threading.Lock()
        self._running = False
        self._last_error: Optional[str] = None
        self._metrics: dict[str, Any] = {
            "camera_id": self.camera_id,
            "fps": 0.0,
            "path_a_ms": 0.0,
            "pose_ms": 0.0,
            "stgcn_ms": 0.0,
            "luggage_ms": 0.0,
            "vram_mb": 0.0,
            "active_persons": 0,
            "active_bags": 0,
            "frames_processed": 0,
        }

        self._snapshot_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix=f"snap_{camera_id}")
        self._redis_client: Optional[redis.Redis] = None

        self.track_pipeline: Optional[TrackSafetyPipeline] = None
        self.luggage_pipeline: Optional[AbandonedLuggagePipeline] = None

        if self.enable_track_safety:
            t_cfg = TrackSafetyConfig.from_yaml(track_config_path)
            t_cfg.camera_id = self.camera_id
            if seg_refresh_sec is not None:
                t_cfg.track_polygon.refresh_interval_sec = float(seg_refresh_sec)
                if t_cfg.track_polygon.refresh_interval_sec < 5.0:
                    t_cfg.track_polygon.warmup_frames = 1
                    t_cfg.track_polygon.protect_person_refresh = False
            self.track_pipeline = TrackSafetyPipeline(t_cfg)
            if manual_polygon is not None and manual_polygon.get("points"):
                self.track_pipeline.polygon_manager.set_manual_polygon(
                    manual_polygon["points"],
                    safety_margin_px=manual_polygon.get("safety_margin_px"),
                )

        self.bag_detect_stride: int = 1
        if self.enable_luggage:
            l_cfg = LuggagePipelineConfig.from_yaml(luggage_config_path)
            l_cfg.camera_id = self.camera_id
            if self.enable_track_safety:
                # Concurrent mode: share PoseTracker persons & run YOLO on bag classes only.
                l_cfg.detector.target_classes = sorted(BAG_CLASS_IDS)
                l_cfg.visualizer.show_hud = False
                l_cfg.visualizer.show_person_boxes = False
                self.bag_detect_stride = max(
                    1,
                    int(
                        bag_detect_stride
                        if bag_detect_stride is not None
                        else l_cfg.detector.bag_detect_stride
                    ),
                )
            else:
                self.bag_detect_stride = max(1, int(bag_detect_stride or 1))
            self.luggage_pipeline = AbandonedLuggagePipeline(l_cfg)

    def _resolve_capture_source(self) -> int | str:
        raw = self.source_uri.strip()
        if raw.isdigit():
            return int(raw)
        if "://" in raw:
            return raw
        path = Path(raw)
        if not path.is_absolute():
            path = REPO_ROOT / path
        if not path.exists():
            raise FileNotFoundError(f"Video source not found: {path}")
        return str(path)

    def _warmup_models(self) -> None:
        """Run 3 dummy frames through CUDA models so live stream avoids cold-start spikes."""
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        if self.track_pipeline is not None:
            for _ in range(3):
                self.track_pipeline.pose_tracker.track_frame(dummy)
            poly_mgr = self.track_pipeline.polygon_manager
            if not poly_mgr._manual_mode and poly_mgr._seg_model is not None:
                kw: dict[str, object] = {
                    "conf": poly_mgr.config.conf,
                    "imgsz": poly_mgr.config.imgsz,
                    "device": poly_mgr.config.device,
                    "retina_masks": True,
                    "verbose": False,
                }
                if not poly_mgr._is_engine and not poly_mgr._supports_quantize:
                    kw["half"] = poly_mgr._use_half
                for _ in range(3):
                    poly_mgr._seg_model.predict(dummy, **kw)  # type: ignore[attr-defined]
            win_size = self.track_pipeline.config.fall_classifier.window_size
            dummy_win = np.zeros((win_size, 17, 3), dtype=np.float32)
            for _ in range(3):
                self.track_pipeline.stgcn_predictor.predict_batch([dummy_win])
            self.track_pipeline.reset(camera_id=self.camera_id)

        if self.luggage_pipeline is not None:
            for _ in range(3):
                self.luggage_pipeline.detector_tracker.track_frame(dummy)
            self.luggage_pipeline.reset(camera_id=self.camera_id)

    def _get_redis(self) -> Optional[redis.Redis]:
        if self._redis_client is None:
            try:
                self._redis_client = redis.Redis.from_url(
                    self.redis_url,
                    decode_responses=True,
                    socket_connect_timeout=0.5,
                    socket_timeout=0.5,
                )
            except Exception as exc:
                logger.warning("[%s] Redis client init failed: %s", self.camera_id, exc)
                self._redis_client = None
        return self._redis_client

    def _save_snapshot_async(self, frame_bgr: np.ndarray, filename: str) -> None:
        out_path = self.snapshots_dir / filename
        try:
            self._snapshot_pool.submit(cv2.imwrite, str(out_path), frame_bgr.copy())
        except Exception as exc:
            logger.warning("[%s] Snapshot submit failed: %s", self.camera_id, exc)

    def _publish_event(self, payload: dict[str, Any]) -> None:
        client = self._get_redis()
        if client is None:
            return
        try:
            payload_json = json.dumps(payload)
            pipe = client.pipeline(transaction=False)
            pipe.publish(ALERTS_CHANNEL, payload_json)
            pipe.rpush(
                PATH_B_QUEUE_KEY,
                json.dumps({"kind": "safety_event", "payload": payload}),
            )
            if payload.get("trigger_interlock"):
                interlock_state = {
                    "camera_id": self.camera_id,
                    "engaged": True,
                    "event_id": payload["event_id"],
                    "reason": payload["event_type"],
                    "latency_ms": payload["latency_ms"],
                    "engaged_at": payload["event_time"],
                }
                pipe.set(interlock_key(self.camera_id), json.dumps(interlock_state))
                pipe.rpush(
                    PATH_B_QUEUE_KEY,
                    json.dumps(
                        {
                            "kind": "interlock_log",
                            "payload": {
                                "camera_id": self.camera_id,
                                "action": "ENGAGED",
                                "reason": f"{payload['event_type']} (track {payload.get('track_id')})",
                                "triggered_by": "path_a_reflex",
                                "latency_ms": payload["latency_ms"],
                                "created_at": payload["event_time"],
                            },
                        }
                    ),
                )
            pipe.execute()
        except Exception as exc:
            logger.warning("[%s] Redis alert publish failed (non-fatal): %s", self.camera_id, exc)

    def _publish_telemetry(self, metrics: dict[str, Any]) -> None:
        client = self._get_redis()
        if client is None:
            return
        try:
            ts_iso = datetime.now(timezone.utc).isoformat()
            telemetry_payload = {
                "recorded_at": ts_iso,
                "camera_id": self.camera_id,
                "fps": float(metrics["fps"]),
                "path_a_ms": float(metrics["path_a_ms"]),
                "pose_ms": float(metrics["pose_ms"]),
                "stgcn_ms": float(metrics["stgcn_ms"]),
                "luggage_ms": float(metrics["luggage_ms"]),
                "vram_mb": float(metrics["vram_mb"]),
                "active_persons": int(metrics["active_persons"]),
                "active_bags": int(metrics["active_bags"]),
            }
            ws_msg = json.dumps({"kind": "telemetry", "payload": telemetry_payload})
            pipe = client.pipeline(transaction=False)
            pipe.publish(TELEMETRY_CHANNEL, ws_msg)
            pipe.rpush(PATH_B_QUEUE_KEY, ws_msg)
            pipe.execute()
        except Exception as exc:
            logger.warning("[%s] Redis telemetry publish failed (non-fatal): %s", self.camera_id, exc)

    def update_manual_polygon(
        self,
        points: list[list[float]] | list[tuple[float, float]] | list[list[list[float]]],
        safety_margin_px: float | None = None,
    ) -> bool:
        """Hot-reload TrackPolygonManager geometry live without stopping the stream."""
        if self.track_pipeline is None:
            return False
        self.track_pipeline.polygon_manager.set_manual_polygon(
            points,
            safety_margin_px=safety_margin_px,
        )
        return True

    def start(self) -> None:
        """Warm up GPU models and launch the background inference thread."""
        if self._running:
            return
        self._stop_event.clear()
        self._last_error = None
        cap_src = self._resolve_capture_source()
        self._warmup_models()

        self._running = True
        self._thread = threading.Thread(
            target=self._run_loop,
            args=(cap_src,),
            name=f"runner_{self.camera_id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Signal inference loop to exit cleanly and free GPU/capture handles."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self._running = False
        self._snapshot_pool.shutdown(wait=False)
        if self._redis_client is not None:
            try:
                self._redis_client.close()
            except Exception:
                pass
            self._redis_client = None
        self.track_pipeline = None
        self.luggage_pipeline = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_latest_jpeg(self, last_seq: int = -1, timeout: float = 1.0) -> tuple[Optional[bytes], int]:
        """Wait briefly for the next encoded JPEG frame for MJPEG streaming."""
        with self._frame_cond:
            if self._frame_seq <= last_seq and not self._stop_event.is_set():
                self._frame_cond.wait(timeout=timeout)
            return self._latest_jpeg, self._frame_seq

    @property
    def is_running(self) -> bool:
        return self._running and not self._stop_event.is_set()

    def status_snapshot(self) -> dict[str, Any]:
        with self._stats_lock:
            return {
                "running": self.is_running,
                "source_uri": self.source_uri,
                "enable_track_safety": self.enable_track_safety,
                "enable_luggage": self.enable_luggage,
                "last_error": self._last_error,
                **self._metrics,
            }

    def _run_loop(self, cap_src: int | str) -> None:
        cap = cv2.VideoCapture(cap_src)
        if not cap.isOpened():
            self._last_error = f"Failed to open video source: {cap_src}"
            self._running = False
            logger.error("[%s] %s", self.camera_id, self._last_error)
            return

        src_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if src_fps <= 0.0 or src_fps > 120.0:
            src_fps = 30.0

        local_frame_idx = 0
        total_frames = 0
        loop_time_offset = 0.0
        last_telemetry_ts = time.monotonic()
        ema_ms: Optional[float] = None

        try:
            while not self._stop_event.is_set():
                t_grab0 = time.perf_counter()
                ok, frame = cap.read()
                grab_ms = (time.perf_counter() - t_grab0) * 1000.0
                if not ok or frame is None:
                    if self.loop and isinstance(cap_src, str) and "://" not in cap_src:
                        loop_time_offset += max(local_frame_idx / src_fps, 0.1)
                        local_frame_idx = 0
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        if self.track_pipeline is not None:
                            self.track_pipeline.pose_tracker.reset_tracker()
                            self.track_pipeline.intrusion_engine.reset(camera_id=self.camera_id)
                        if self.luggage_pipeline is not None:
                            self.luggage_pipeline.reset(camera_id=self.camera_id)
                        continue
                    break

                stream_ts = loop_time_offset + (local_frame_idx / src_fps)
                t_proc0 = time.perf_counter()

                canvas: Optional[np.ndarray] = None
                pose_ms = 0.0
                stgcn_ms = 0.0
                luggage_ms = 0.0
                active_persons = 0
                active_bags = 0
                track_events: list[TrackIntrusionEvent] = []
                luggage_events: list[AbandonedLuggageEvent] = []

                shared_persons = None
                if self.track_pipeline is not None:
                    t_res = self.track_pipeline.process_frame(
                        frame,
                        timestamp=stream_ts,
                        grab_ms=grab_ms,
                        draw=True,
                    )
                    canvas = t_res.annotated_frame
                    pose_ms = t_res.pose_ms
                    stgcn_ms = t_res.stgcn_ms
                    active_persons = len(t_res.snapshots)
                    track_events = t_res.events
                    if self.luggage_pipeline is not None:
                        shared_persons = pose_detections_to_luggage_persons(t_res.pose_detections)

                if self.luggage_pipeline is not None:
                    run_bags = (local_frame_idx % self.bag_detect_stride) == 0
                    l_res = self.luggage_pipeline.process_frame(
                        frame,
                        timestamp=stream_ts,
                        draw=(canvas is None),
                        external_persons=shared_persons,
                        run_bag_detector=run_bags,
                    )
                    luggage_ms = l_res.total_ms
                    active_bags = len(l_res.snapshots)
                    luggage_events = l_res.events
                    if canvas is None:
                        canvas = l_res.annotated_frame
                    else:
                        frame_shape = (int(frame.shape[0]), int(frame.shape[1]))
                        mon_poly, ex_polys = self.luggage_pipeline.roi_manager.get_polygons(
                            frame_shape
                        )
                        canvas = self.luggage_pipeline.visualizer.draw(
                            frame=canvas,
                            detections=l_res.detections,
                            snapshots=l_res.snapshots,
                            camera_id=self.camera_id,
                            inference_ms=l_res.inference_ms,
                            avg_fps=self.luggage_pipeline.detector_tracker.avg_fps,
                            owner_proximity_radius_m=self.luggage_pipeline.config.state_machine.owner_proximity_radius_m,
                            monitored_polygon=mon_poly,
                            exclusion_polygons=ex_polys,
                        )
                        if active_persons == 0:
                            active_persons = sum(1 for d in l_res.detections if d.class_id == 0)

                if canvas is None:
                    canvas = frame

                path_a_ms = grab_ms + (time.perf_counter() - t_proc0) * 1000.0
                if self.track_pipeline is not None and self.luggage_pipeline is not None:
                    cv2.rectangle(canvas, (8, 98), (470, 124), (18, 18, 24), -1)
                    cv2.putText(
                        canvas,
                        f"Luggage:{luggage_ms:.1f}ms | Bags:{active_bags} | Unified Path A:{path_a_ms:.1f}ms",
                        (16, 116),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        (0, 220, 120) if path_a_ms < 500.0 else (0, 0, 255),
                        1,
                        cv2.LINE_AA,
                    )

                now_iso = datetime.now(timezone.utc).isoformat()
                for ev in track_events:
                    snap_file = f"{self.camera_id}_{total_frames}_{uuid.uuid4().hex[:8]}.jpg"
                    self._save_snapshot_async(canvas, snap_file)
                    payload = map_track_event_to_payload(
                        ev,
                        snapshot_path=f"/snapshots/{snap_file}",
                        event_time_iso=now_iso,
                    )
                    payload["latency_ms"] = round(path_a_ms, 2)
                    self._publish_event(payload)

                for ev in luggage_events:
                    snap_file = f"{self.camera_id}_{total_frames}_{uuid.uuid4().hex[:8]}.jpg"
                    self._save_snapshot_async(canvas, snap_file)
                    payload = map_luggage_event_to_payload(
                        ev,
                        latency_ms=round(path_a_ms, 2),
                        snapshot_path=f"/snapshots/{snap_file}",
                        event_time_iso=now_iso,
                    )
                    self._publish_event(payload)

                ok_jpg, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok_jpg:
                    jpg_bytes = buf.tobytes()
                    with self._frame_cond:
                        self._latest_jpeg = jpg_bytes
                        self._frame_seq += 1
                        self._frame_cond.notify_all()

                ema_ms = path_a_ms if ema_ms is None else (0.15 * path_a_ms + 0.85 * ema_ms)
                fps_est = 1000.0 / ema_ms if ema_ms > 0 else 0.0

                local_frame_idx += 1
                total_frames += 1

                now_mono = time.monotonic()
                vram_mb = float(self._metrics["vram_mb"])
                should_pub_tel = (now_mono - last_telemetry_ts) >= 1.0
                if should_pub_tel:
                    vram_mb = float(get_gpu_stats()["vram_used_mb"])
                    last_telemetry_ts = now_mono

                snapshot_metrics = {
                    "camera_id": self.camera_id,
                    "fps": round(fps_est, 2),
                    "path_a_ms": round(path_a_ms, 2),
                    "pose_ms": round(pose_ms, 2),
                    "stgcn_ms": round(stgcn_ms, 2),
                    "luggage_ms": round(luggage_ms, 2),
                    "vram_mb": round(vram_mb, 1),
                    "active_persons": active_persons,
                    "active_bags": active_bags,
                    "frames_processed": total_frames,
                }
                with self._stats_lock:
                    self._metrics = snapshot_metrics

                if should_pub_tel:
                    self._publish_telemetry(snapshot_metrics)
        except Exception as exc:
            self._last_error = str(exc)
            logger.exception("[%s] UnifiedCameraRunner loop error: %s", self.camera_id, exc)
        finally:
            cap.release()
            self._running = False
            with self._frame_cond:
                self._frame_cond.notify_all()
