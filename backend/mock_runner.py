"""Pure-Pillow Synthetic CCTV & Event Engine for No-GPU Team Development (`MOCK_MODE=true`)."""

from __future__ import annotations

from datetime import datetime, timezone
import io
import json
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any, Optional
import uuid

from PIL import Image, ImageDraw
import redis

from backend.constants import (
    ALERTS_CHANNEL,
    PATH_B_QUEUE_KEY,
    TELEMETRY_CHANNEL,
    interlock_key,
)

logger = logging.getLogger("transitguard.mock_runner")

DEFAULT_TRACK_POLYGON: list[list[float]] = [
    [450.0, 175.0],
    [830.0, 175.0],
    [1060.0, 700.0],
    [220.0, 700.0],
]

_PERIODIC_EVENTS: tuple[tuple[str, str], ...] = (
    ("TRACK_INTRUSION", "TIER_1_CRITICAL"),
    ("PLATFORM_FALL", "TIER_2_WARNING"),
    ("ABANDONED_LUGGAGE", "TIER_2_WARNING"),
)


def _normalize_polygon_rings(points: Any) -> list[list[tuple[float, float]]]:
    if not points or not isinstance(points, list):
        return []
    first = points[0]
    raw_rings = points if (first and isinstance(first[0], (list, tuple))) else [points]
    rings: list[list[tuple[float, float]]] = []
    for ring in raw_rings:
        if len(ring) >= 3:
            rings.append([(float(p[0]), float(p[1])) for p in ring])
    return rings


def build_mock_event_payload(
    camera_id: str,
    event_type: str,
    tier: str,
    snapshot_path: str,
    latency_ms: float = 18.4,
) -> dict[str, Any]:
    now_iso = datetime.now(timezone.utc).isoformat()
    trigger_interlock = tier == "TIER_1_CRITICAL"
    in_track = event_type in {"TRACK_INTRUSION", "TRACK_FALL"}
    conf = 0.94 if trigger_interlock else 0.78
    return {
        "event_id": str(uuid.uuid4()),
        "event_time": now_iso,
        "camera_id": camera_id,
        "event_type": event_type,
        "tier": tier,
        "trigger_interlock": trigger_interlock,
        "confidence": conf,
        "track_id": 1 if event_type != "ABANDONED_LUGGAGE" else 101,
        "snapshot_path": snapshot_path,
        "latency_ms": round(latency_ms, 2),
        "status": "OPEN",
        "metadata_json": {
            "mock_mode": True,
            "in_track_zone": in_track,
            "fall_probability": 0.89 if "FALL" in event_type else 0.12,
            "dwell_sec": 16.2 if event_type == "ABANDONED_LUGGAGE" else 0.8,
            "bbox": [580.0, 260.0, 690.0, 560.0],
        },
    }


def render_synthetic_frame(
    camera_id: str,
    polygon_rings: list[list[tuple[float, float]]],
    t_sec: float,
    enable_track_safety: bool = True,
    enable_luggage: bool = True,
    banner_text: Optional[str] = None,
    fps: float = 15.0,
    latency_ms: float = 18.4,
) -> Image.Image:
    """Render a 1280x720 dark-mode synthetic station feed using only Pillow."""
    w, h = 1280, 720
    base = Image.new("RGBA", (w, h), (15, 23, 42, 255))
    draw = ImageDraw.Draw(base)

    # Platform apron & track ballast gradient bands
    draw.rectangle([0, 0, w, 170], fill=(17, 24, 39, 255))
    draw.polygon([(0, 170), (450, 170), (200, h), (0, h)], fill=(30, 41, 59, 255))
    draw.polygon([(830, 170), (w, 170), (w, h), (1080, h)], fill=(30, 41, 59, 255))

    # Yellow tactile platform safety edge lines
    draw.line([(425, 170), (165, h)], fill=(234, 179, 8, 255), width=5)
    draw.line([(855, 170), (1115, h)], fill=(234, 179, 8, 255), width=5)

    # Perspective wooden/concrete sleepers and steel rails
    for i in range(18):
        p = i / 17.0
        y = int(185 + (p**1.45) * (h - 205))
        xl = int(455 - p * 230)
        xr = int(825 + p * 230)
        draw.line([(xl, y), (xr, y)], fill=(71, 85, 105, 255), width=max(2, int(2 + p * 5)))
    draw.line([(485, 175), (290, h)], fill=(148, 163, 184, 255), width=5)
    draw.line([(795, 175), (990, h)], fill=(148, 163, 184, 255), width=5)

    # Translucent red Track_Polygon overlay (hot-reloaded dynamically)
    if enable_track_safety and polygon_rings:
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        for ring in polygon_rings:
            odraw.polygon(ring, fill=(239, 68, 68, 72), outline=(239, 68, 68, 235))
        base = Image.alpha_composite(base, overlay)
        draw = ImageDraw.Draw(base)
        for ring in polygon_rings:
            draw.line(ring + [ring[0]], fill=(248, 113, 113, 255), width=3)

    # Animated passenger P-1 walking on platform / near track boundary
    if enable_track_safety:
        px = int(310 + 190 * (0.5 + 0.5 * math.sin(t_sec * 0.9)))
        py_top, py_bot = 310, 560
        is_alert = banner_text is not None and "TIER-1" in banner_text
        p_col = (239, 68, 68, 255) if is_alert else (34, 197, 94, 255)
        draw.rectangle([px - 42, py_top, px + 42, py_bot], outline=p_col, width=3)
        # Minimal synthetic skeleton stick figure
        draw.ellipse([px - 12, py_top + 10, px + 12, py_top + 34], outline=p_col, width=2)
        draw.line([(px, py_top + 34), (px, py_top + 135)], fill=p_col, width=3)
        draw.line([(px - 26, py_top + 65), (px + 26, py_top + 65)], fill=p_col, width=2)
        draw.line([(px, py_top + 135), (px - 20, py_bot - 10)], fill=p_col, width=3)
        draw.line([(px, py_top + 135), (px + 20, py_bot - 10)], fill=p_col, width=3)
        draw.rectangle([px - 42, py_top - 22, px + 125, py_top], fill=p_col)
        draw.text((px - 36, py_top - 17), "P-1 | FallP=0.09 | MOCK", fill=(255, 255, 255, 255))

    # Animated suitcase B-1 on concourse apron
    if enable_luggage:
        bx, by = 1040, 470
        dwell = (t_sec % 15.0)
        b_col = (245, 158, 11, 255) if dwell > 5.0 else (56, 189, 248, 255)
        draw.rectangle([bx - 35, by - 25, bx + 35, by + 35], outline=b_col, width=3)
        draw.rectangle([bx - 35, by - 46, bx + 115, by - 25], fill=b_col)
        draw.text((bx - 30, by - 41), f"B-1 SUITCASE {dwell:.1f}s", fill=(15, 23, 42, 255))

    # Top-left HUD
    draw.rectangle([14, 14, 520, 96], fill=(15, 23, 42, 215), outline=(51, 65, 85, 255), width=2)
    draw.text((26, 24), f"CAM: {camera_id} | Path A: {latency_ms:.1f} ms | FPS: {fps:.1f}", fill=(34, 197, 94, 255))
    draw.text((26, 46), "Track Safety + Abandoned Luggage (Synthetic Stream)", fill=(226, 232, 240, 255))
    draw.text((26, 68), datetime.now(timezone.utc).strftime("UTC %Y-%m-%d %H:%M:%S"), fill=(148, 163, 184, 255))

    # Prominent MOCK MODE badge (top-right)
    draw.rectangle([w - 255, 16, w - 16, 54], fill=(245, 158, 11, 245))
    draw.text((w - 236, 28), "MOCK MODE (NO-GPU)", fill=(15, 23, 42, 255))

    # Optional Tier-1 / Tier-2 Alert Banner
    if banner_text:
        is_crit = "TIER-1" in banner_text or "INTRUSION" in banner_text or "TRACK_FALL" in banner_text
        ban_col = (220, 38, 38, 245) if is_crit else (217, 119, 6, 245)
        if is_crit:
            draw.rectangle([0, 0, w - 1, h - 1], outline=(239, 68, 68, 255), width=8)
        draw.rectangle([w // 2 - 260, h - 62, w // 2 + 260, h - 18], fill=ban_col)
        draw.text((w // 2 - 230, h - 46), banner_text, fill=(255, 255, 255, 255))

    return base.convert("RGB")


def _publish_payload_to_redis(
    client: Optional[redis.Redis],
    payload: dict[str, Any],
) -> None:
    if client is None:
        return
    try:
        payload_json = json.dumps(payload)
        pipe = client.pipeline(transaction=False)
        pipe.publish(ALERTS_CHANNEL, payload_json)
        pipe.rpush(PATH_B_QUEUE_KEY, json.dumps({"kind": "safety_event", "payload": payload}))
        if payload.get("trigger_interlock"):
            cam_id = payload["camera_id"]
            pipe.set(
                interlock_key(cam_id),
                json.dumps(
                    {
                        "camera_id": cam_id,
                        "engaged": True,
                        "event_id": payload["event_id"],
                        "reason": payload["event_type"],
                        "latency_ms": payload["latency_ms"],
                        "engaged_at": payload["event_time"],
                    }
                ),
            )
            pipe.rpush(
                PATH_B_QUEUE_KEY,
                json.dumps(
                    {
                        "kind": "interlock_log",
                        "payload": {
                            "camera_id": cam_id,
                            "action": "ENGAGED",
                            "reason": f"{payload['event_type']} (mock trigger)",
                            "triggered_by": "mock_runner",
                            "latency_ms": payload["latency_ms"],
                            "created_at": payload["event_time"],
                        },
                    }
                ),
            )
        pipe.execute()
    except Exception as exc:
        logger.warning("Mock Redis publish failed (non-fatal): %s", exc)


def emit_mock_event(
    camera_id: str,
    event_type: str,
    tier: str,
    redis_url: str,
    snapshots_dir: Path,
) -> dict[str, Any]:
    """Emit a synthetic alert, save a snapshot JPEG, and push to Redis without an active stream."""
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    snap_name = f"mock_{camera_id}_{uuid.uuid4().hex[:8]}.jpg"
    banner = f"{tier}: {event_type} (MOCK TRIGGER)"
    rings = _normalize_polygon_rings(DEFAULT_TRACK_POLYGON)
    img = render_synthetic_frame(camera_id=camera_id, polygon_rings=rings, t_sec=time.monotonic(), banner_text=banner)
    img.save(snapshots_dir / snap_name, format="JPEG", quality=85)

    payload = build_mock_event_payload(
        camera_id=camera_id,
        event_type=event_type,
        tier=tier,
        snapshot_path=f"/snapshots/{snap_name}",
    )
    client = redis.Redis.from_url(redis_url, decode_responses=True, socket_connect_timeout=0.5, socket_timeout=0.5)
    try:
        _publish_payload_to_redis(client, payload)
    finally:
        client.close()
    return payload


class MockCameraRunner:
    """No-GPU synthetic MJPEG + Redis alert/telemetry runner matching UnifiedCameraRunner API."""

    def __init__(
        self,
        camera_id: str,
        source_uri: str = "mock://synthetic",
        redis_url: str = "redis://127.0.0.1:6379/0",
        enable_track_safety: bool = True,
        enable_luggage: bool = True,
        loop: bool = True,
        manual_polygon: Optional[dict[str, Any]] = None,
        snapshots_dir: Path | str = Path("outputs/live_snapshots"),
        target_fps: float = 15.0,
        event_interval_sec: float = 13.0,
    ) -> None:
        self.camera_id = camera_id
        self.source_uri = source_uri or "mock://synthetic"
        self.redis_url = redis_url
        self.enable_track_safety = bool(enable_track_safety)
        self.enable_luggage = bool(enable_luggage)
        self.loop = bool(loop)
        self.snapshots_dir = Path(snapshots_dir)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.target_fps = max(1.0, float(target_fps))
        self.event_interval_sec = max(1.0, float(event_interval_sec))

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._frame_lock = threading.Lock()
        self._frame_cond = threading.Condition(self._frame_lock)
        self._latest_jpeg: Optional[bytes] = None
        self._frame_seq: int = 0

        self._poly_lock = threading.RLock()
        init_pts = manual_polygon.get("points") if (manual_polygon and manual_polygon.get("points")) else DEFAULT_TRACK_POLYGON
        self._polygon_rings = _normalize_polygon_rings(init_pts)

        self._stats_lock = threading.Lock()
        self._running = False
        self._last_error: Optional[str] = None
        self._banner_text: Optional[str] = None
        self._banner_until: float = 0.0
        self._metrics: dict[str, Any] = {
            "camera_id": self.camera_id,
            "mode": "mock",
            "fps": self.target_fps,
            "path_a_ms": 18.4,
            "pose_ms": 6.2,
            "stgcn_ms": 1.1,
            "luggage_ms": 5.4,
            "vram_mb": 0.0,
            "active_persons": 1 if self.enable_track_safety else 0,
            "active_bags": 1 if self.enable_luggage else 0,
            "frames_processed": 0,
        }
        self._redis_client: Optional[redis.Redis] = None
        self._event_cycle_idx = 0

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
                logger.warning("[%s] Mock Redis init failed: %s", self.camera_id, exc)
                self._redis_client = None
        return self._redis_client

    def update_manual_polygon(
        self,
        points: list[Any],
        safety_margin_px: float | None = None,
    ) -> bool:
        del safety_margin_px
        rings = _normalize_polygon_rings(points)
        if not rings:
            return False
        with self._poly_lock:
            self._polygon_rings = rings
        return True

    def trigger_synthetic_event(self, event_type: str, tier: str) -> dict[str, Any]:
        """Generate a synthetic alert snapshot + Redis publish immediately."""
        banner = f"{tier}: {event_type} (MOCK)"
        with self._stats_lock:
            self._banner_text = banner
            self._banner_until = time.monotonic() + 4.0

        with self._poly_lock:
            rings = list(self._polygon_rings)
        img = render_synthetic_frame(
            camera_id=self.camera_id,
            polygon_rings=rings,
            t_sec=time.monotonic(),
            enable_track_safety=self.enable_track_safety,
            enable_luggage=self.enable_luggage,
            banner_text=banner,
            fps=self.target_fps,
        )
        snap_name = f"mock_{self.camera_id}_{uuid.uuid4().hex[:8]}.jpg"
        img.save(self.snapshots_dir / snap_name, format="JPEG", quality=85)

        payload = build_mock_event_payload(
            camera_id=self.camera_id,
            event_type=event_type,
            tier=tier,
            snapshot_path=f"/snapshots/{snap_name}",
        )
        _publish_payload_to_redis(self._get_redis(), payload)
        return payload

    def start(self) -> None:
        if self._running:
            return
        self._stop_event.clear()
        self._last_error = None
        self._running = True
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"mock_runner_{self.camera_id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self._running = False
        if self._redis_client is not None:
            try:
                self._redis_client.close()
            except Exception:
                pass
            self._redis_client = None

    def get_latest_jpeg(self, last_seq: int = -1, timeout: float = 1.0) -> tuple[Optional[bytes], int]:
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

    def _publish_telemetry(self, metrics: dict[str, Any]) -> None:
        client = self._get_redis()
        if client is None:
            return
        try:
            payload = {
                "recorded_at": datetime.now(timezone.utc).isoformat(),
                "camera_id": self.camera_id,
                "fps": float(metrics["fps"]),
                "path_a_ms": float(metrics["path_a_ms"]),
                "pose_ms": float(metrics["pose_ms"]),
                "stgcn_ms": float(metrics["stgcn_ms"]),
                "luggage_ms": float(metrics["luggage_ms"]),
                "vram_mb": 0.0,
                "active_persons": int(metrics["active_persons"]),
                "active_bags": int(metrics["active_bags"]),
            }
            ws_msg = json.dumps({"kind": "telemetry", "payload": payload})
            pipe = client.pipeline(transaction=False)
            pipe.publish(TELEMETRY_CHANNEL, ws_msg)
            pipe.rpush(PATH_B_QUEUE_KEY, ws_msg)
            pipe.execute()
        except Exception as exc:
            logger.warning("[%s] Mock telemetry publish failed: %s", self.camera_id, exc)

    def _run_loop(self) -> None:
        frame_period = 1.0 / self.target_fps
        start_ts = time.monotonic()
        last_tel_ts = start_ts - 1.0
        last_ev_ts = start_ts
        frames = 0

        try:
            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                now_mono = time.monotonic()

                with self._stats_lock:
                    banner = self._banner_text if now_mono < self._banner_until else None

                with self._poly_lock:
                    rings = list(self._polygon_rings)

                img = render_synthetic_frame(
                    camera_id=self.camera_id,
                    polygon_rings=rings,
                    t_sec=now_mono - start_ts,
                    enable_track_safety=self.enable_track_safety,
                    enable_luggage=self.enable_luggage,
                    banner_text=banner,
                    fps=self.target_fps,
                )
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=80)
                jpg_bytes = buf.getvalue()

                with self._frame_cond:
                    self._latest_jpeg = jpg_bytes
                    self._frame_seq += 1
                    self._frame_cond.notify_all()

                frames += 1
                render_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                metrics = {
                    "camera_id": self.camera_id,
                    "mode": "mock",
                    "fps": round(self.target_fps, 2),
                    "path_a_ms": render_ms,
                    "pose_ms": round(render_ms * 0.4, 2),
                    "stgcn_ms": 0.8 if self.enable_track_safety else 0.0,
                    "luggage_ms": round(render_ms * 0.3, 2) if self.enable_luggage else 0.0,
                    "vram_mb": 0.0,
                    "active_persons": 1 if self.enable_track_safety else 0,
                    "active_bags": 1 if self.enable_luggage else 0,
                    "frames_processed": frames,
                }
                with self._stats_lock:
                    self._metrics = metrics

                if (now_mono - last_tel_ts) >= 1.0:
                    self._publish_telemetry(metrics)
                    last_tel_ts = now_mono

                if (now_mono - last_ev_ts) >= self.event_interval_sec:
                    ev_type, ev_tier = _PERIODIC_EVENTS[self._event_cycle_idx % len(_PERIODIC_EVENTS)]
                    self._event_cycle_idx += 1
                    self.trigger_synthetic_event(ev_type, ev_tier)
                    last_ev_ts = now_mono

                elapsed = time.perf_counter() - t0
                sleep_sec = frame_period - elapsed
                if sleep_sec > 0.0:
                    self._stop_event.wait(timeout=sleep_sec)
        except Exception as exc:
            self._last_error = str(exc)
            logger.exception("[%s] MockCameraRunner loop error: %s", self.camera_id, exc)
        finally:
            self._running = False
            with self._frame_cond:
                self._frame_cond.notify_all()
