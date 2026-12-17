"""FastAPI Unified Dual-Path Backend: Live MJPEG, WebSocket Alerts, Calibration & Analytics."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
import math
import threading
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import redis.asyncio as aioredis

from backend.config import Settings, get_settings
from backend.constants import (
    ALERTS_CHANNEL,
    PATH_B_QUEUE_KEY,
    TELEMETRY_CHANNEL,
    get_gpu_stats,
    interlock_key,
    is_gpu_vision_available,
)
from backend.db import (
    acknowledge_event,
    check_db_health,
    get_camera_db,
    get_cameras_db,
    insert_interlock_log,
    query_analytics_summary,
    query_events,
    set_camera_status,
    update_camera_polygon,
)
from backend.mock_runner import MockCameraRunner, emit_mock_event
from backend.path_b_worker import PathBWorker
from backend.shift_summary import generate_shift_summary

logger = logging.getLogger("transitguard.api")


class CameraStartRequest(BaseModel):
    source_uri: Optional[str] = None
    enable_track_safety: bool = True
    enable_luggage: bool = True
    loop: bool = True
    seg_refresh_sec: Optional[float] = Field(default=None, gt=0.0)


class PolygonCalibrationRequest(BaseModel):
    points: list[Any]
    safety_margin_px: float = Field(default=10.0, ge=0.0)


class AcknowledgeEventRequest(BaseModel):
    status: Literal["ACKNOWLEDGED", "FALSE_ALARM", "RESOLVED"]
    acknowledged_by: str = Field(default="station_operator", min_length=1)


class InterlockResetRequest(BaseModel):
    reason: str = Field(default="Operator visual clearance verified", min_length=1)
    triggered_by: str = Field(default="station_operator", min_length=1)


class ShiftReportRequest(BaseModel):
    hours: int = Field(default=8, ge=1, le=720)


class MockTriggerEventRequest(BaseModel):
    camera_id: str = Field(default="cam_platform_1", min_length=1)
    event_type: Literal[
        "TRACK_INTRUSION",
        "TRACK_FALL",
        "PLATFORM_FALL",
        "ABANDONED_LUGGAGE",
    ] = "TRACK_INTRUSION"
    tier: Literal["TIER_1_CRITICAL", "TIER_2_WARNING"] = "TIER_1_CRITICAL"


def _validate_polygon_points(points: list[Any]) -> None:
    """Validate polygon rings in pure Python without requiring Shapely/OpenCV/PyTorch."""
    if not points:
        raise ValueError("Polygon points must not be empty.")
    first = points[0]
    raw_rings = points if (first and isinstance(first[0], (list, tuple))) else [points]
    for ring in raw_rings:
        if not isinstance(ring, (list, tuple)) or len(ring) < 3:
            raise ValueError("Each polygon must contain at least 3 coordinate points.")
        coords: list[tuple[float, float]] = []
        for pt in ring:
            if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                raise ValueError("Each coordinate must be an [x, y] pair.")
            x, y = float(pt[0]), float(pt[1])
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError("Polygon coordinates must be finite numbers.")
            coords.append((x, y))
        area2 = sum(
            coords[i][0] * coords[(i + 1) % len(coords)][1]
            - coords[(i + 1) % len(coords)][0] * coords[i][1]
            for i in range(len(coords))
        )
        if abs(area2) <= 1e-6:
            raise ValueError("Polygon must enclose non-zero area.")


class ConnectionManager:
    """Thread-safe asyncio fan-out manager for `/ws/alerts` dashboard clients."""

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._connections.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._connections.discard(ws)

    async def broadcast_text(self, message: str) -> None:
        stale: list[WebSocket] = []
        for ws in list(self._connections):
            try:
                await ws.send_text(message)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self._connections.discard(ws)


class CameraStreamManager:
    """Registry managing live Path A UnifiedCameraRunner instances by camera_id."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._runners: dict[str, Any] = {}

    def get(self, camera_id: str) -> Optional[Any]:
        with self._lock:
            return self._runners.get(camera_id)

    def attach_runner(self, camera_id: str, runner: Any) -> None:
        with self._lock:
            self._runners[camera_id] = runner

    def start_camera(
        self,
        camera_id: str,
        source_uri: str,
        enable_track_safety: bool = True,
        enable_luggage: bool = True,
        loop: bool = True,
        seg_refresh_sec: Optional[float] = None,
        manual_polygon: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        self.stop_camera(camera_id)

        runner: Any = None
        if self.settings.mock_mode:
            runner = MockCameraRunner(
                camera_id=camera_id,
                source_uri=source_uri or "mock://synthetic",
                redis_url=self.settings.redis_url,
                enable_track_safety=enable_track_safety,
                enable_luggage=enable_luggage,
                loop=loop,
                manual_polygon=manual_polygon,
                snapshots_dir=self.settings.snapshots_dir,
            )
        else:
            try:
                from vision_engine.unified_runner import UnifiedCameraRunner

                runner = UnifiedCameraRunner(
                    camera_id=camera_id,
                    source_uri=source_uri,
                    redis_url=self.settings.redis_url,
                    enable_track_safety=enable_track_safety,
                    enable_luggage=enable_luggage,
                    loop=loop,
                    seg_refresh_sec=seg_refresh_sec,
                    manual_polygon=manual_polygon,
                    snapshots_dir=self.settings.snapshots_dir,
                )
            except (ImportError, FileNotFoundError) as exc:
                logger.warning(
                    "[%s] GPU runner unavailable (%s); falling back to MockCameraRunner.",
                    camera_id,
                    exc,
                )
                runner = MockCameraRunner(
                    camera_id=camera_id,
                    source_uri=source_uri or "mock://synthetic",
                    redis_url=self.settings.redis_url,
                    enable_track_safety=enable_track_safety,
                    enable_luggage=enable_luggage,
                    loop=loop,
                    manual_polygon=manual_polygon,
                    snapshots_dir=self.settings.snapshots_dir,
                )

        runner.start()
        with self._lock:
            self._runners[camera_id] = runner
        return runner.status_snapshot()

    def stop_camera(self, camera_id: str) -> bool:
        with self._lock:
            runner = self._runners.pop(camera_id, None)
        if runner is None:
            return False
        runner.stop()
        return True

    def stop_all(self) -> None:
        with self._lock:
            runners = list(self._runners.values())
            self._runners.clear()
        for runner in runners:
            try:
                runner.stop()
            except Exception as exc:
                logger.warning("Error stopping runner: %s", exc)

    def list_statuses(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            items = list(self._runners.items())
        return {cid: r.status_snapshot() for cid, r in items}


async def _redis_pubsub_loop(settings: Settings, ws_manager: ConnectionManager) -> None:
    """Subscribe once to Redis alerts & telemetry and fan out instantly to WebSockets."""
    client = aioredis.from_url(settings.redis_url, decode_responses=True)
    pubsub = client.pubsub()
    await pubsub.subscribe(ALERTS_CHANNEL, TELEMETRY_CHANNEL)
    try:
        while True:
            msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=0.5)
            if msg is not None and msg.get("type") == "message":
                data = msg.get("data")
                if isinstance(data, str):
                    await ws_manager.broadcast_text(data)
            else:
                await asyncio.sleep(0.01)
    except asyncio.CancelledError:
        pass
    finally:
        try:
            await pubsub.unsubscribe(ALERTS_CHANNEL, TELEMETRY_CHANNEL)
            await pubsub.aclose()
        except Exception:
            pass
        await client.aclose()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    settings.snapshots_dir.mkdir(parents=True, exist_ok=True)

    ws_manager = ConnectionManager()
    camera_manager = CameraStreamManager(settings)
    path_b_worker = PathBWorker(settings)
    redis_client = aioredis.from_url(settings.redis_url, decode_responses=True)

    app.state.settings = settings
    app.state.ws_manager = ws_manager
    app.state.camera_manager = camera_manager
    app.state.path_b_worker = path_b_worker
    app.state.redis = redis_client

    pubsub_task = asyncio.create_task(_redis_pubsub_loop(settings, ws_manager))
    path_b_task = asyncio.create_task(path_b_worker.run())
    try:
        yield
    finally:
        await asyncio.to_thread(camera_manager.stop_all)
        pubsub_task.cancel()
        await path_b_worker.stop()
        path_b_task.cancel()
        await asyncio.gather(pubsub_task, path_b_task, return_exceptions=True)
        await redis_client.aclose()


settings = get_settings()
app = FastAPI(
    title="TransitGuard AI — Dual-Path Operations Backend",
    version="0.3.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/snapshots", StaticFiles(directory=str(settings.snapshots_dir)), name="snapshots")


@app.get("/api/v1/health")
async def health() -> dict[str, Any]:
    s: Settings = app.state.settings
    redis_ok = False
    redis_err: Optional[str] = None
    queue_depth = 0
    try:
        redis_ok = bool(await app.state.redis.ping())
        queue_depth = int(await app.state.redis.llen(PATH_B_QUEUE_KEY))
    except Exception as exc:
        redis_err = str(exc)

    db_ok, db_err = await asyncio.to_thread(check_db_health, s.database_url)
    gpu_info = await asyncio.to_thread(get_gpu_stats)
    statuses = app.state.camera_manager.list_statuses()
    active_streams = [cid for cid, st in statuses.items() if st.get("running")]

    mode = "mock" if (s.mock_mode or not is_gpu_vision_available()) else "gpu"
    return {
        "status": "ok" if (redis_ok and db_ok) else "degraded",
        "mode": mode,
        "mock_mode": s.mock_mode,
        "redis": {"connected": redis_ok, "error": redis_err},
        "timescaledb": {"connected": db_ok, "error": db_err},
        "gpu": gpu_info,
        "active_streams": active_streams,
        "path_b_queue_depth": queue_depth,
    }


@app.get("/api/v1/cameras")
async def list_cameras() -> dict[str, Any]:
    s: Settings = app.state.settings
    rows = await asyncio.to_thread(get_cameras_db, s.database_url)
    live_statuses = app.state.camera_manager.list_statuses()

    cameras_out: list[dict[str, Any]] = []
    for row in rows:
        cid = row["camera_id"]
        raw_interlock = await app.state.redis.get(interlock_key(cid))
        interlock_state = json.loads(raw_interlock) if raw_interlock else {"engaged": False}
        live = live_statuses.get(cid)
        cameras_out.append(
            {
                "camera_id": cid,
                "name": row["name"],
                "location": row["location"],
                "source_uri": row["source_uri"],
                "status": "RUNNING" if (live and live.get("running")) else row["status"],
                "manual_polygon_json": row["manual_polygon_json"],
                "updated_at": row["updated_at"].isoformat() if row.get("updated_at") else None,
                "interlock": interlock_state,
                "live_metrics": live,
            }
        )
    return {"cameras": cameras_out}


@app.post("/api/v1/cameras/{camera_id}/start")
async def start_camera(
    camera_id: str,
    req: CameraStartRequest | None = None,
) -> dict[str, Any]:
    s: Settings = app.state.settings
    body = req or CameraStartRequest()
    db_row = await asyncio.to_thread(get_camera_db, s.database_url, camera_id)

    default_source = (
        db_row["source_uri"]
        if db_row and db_row.get("source_uri")
        else (
            "ABODA-master/video1.avi"
            if "concourse" in camera_id.lower() or "luggage" in camera_id.lower()
            else "datasets/railrakshak/data/samples/test.mp4"
        )
    )
    source_uri = body.source_uri or default_source
    manual_poly = db_row.get("manual_polygon_json") if db_row else None

    try:
        snapshot = await asyncio.to_thread(
            app.state.camera_manager.start_camera,
            camera_id,
            source_uri,
            body.enable_track_safety,
            body.enable_luggage,
            body.loop,
            body.seg_refresh_sec,
            manual_poly,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    await asyncio.to_thread(set_camera_status, s.database_url, camera_id, "RUNNING", source_uri)
    return {"camera_id": camera_id, "status": "RUNNING", "runner": snapshot}


@app.post("/api/v1/cameras/{camera_id}/stop")
async def stop_camera(camera_id: str) -> dict[str, Any]:
    s: Settings = app.state.settings
    was_running = await asyncio.to_thread(app.state.camera_manager.stop_camera, camera_id)
    await asyncio.to_thread(set_camera_status, s.database_url, camera_id, "STOPPED", None)
    return {"camera_id": camera_id, "status": "STOPPED", "was_running": was_running}


@app.get("/api/v1/cameras/{camera_id}/stream")
async def stream_camera_mjpeg(camera_id: str) -> StreamingResponse:
    runner = app.state.camera_manager.get(camera_id)
    if runner is None or not runner.is_running:
        raise HTTPException(status_code=404, detail=f"Camera '{camera_id}' is not actively streaming.")

    async def frame_generator():
        last_seq = -1
        while runner.is_running:
            jpg_bytes, seq = await asyncio.to_thread(runner.get_latest_jpeg, last_seq, 0.5)
            if jpg_bytes is not None and seq != last_seq:
                last_seq = seq
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpg_bytes + b"\r\n"
                )
            else:
                await asyncio.sleep(0.01)

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.put("/api/v1/cameras/{camera_id}/polygon")
async def update_polygon(camera_id: str, req: PolygonCalibrationRequest) -> dict[str, Any]:
    s: Settings = app.state.settings
    try:
        _validate_polygon_points(req.points)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid polygon geometry: {exc}") from exc

    poly_payload = {
        "points": req.points,
        "safety_margin_px": float(req.safety_margin_px),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    row = await asyncio.to_thread(update_camera_polygon, s.database_url, camera_id, poly_payload)

    reloaded_live = False
    runner = app.state.camera_manager.get(camera_id)
    if runner is not None:
        reloaded_live = bool(
            runner.update_manual_polygon(req.points, safety_margin_px=req.safety_margin_px)
        )

    return {
        "camera_id": camera_id,
        "saved": True,
        "reloaded_live": reloaded_live,
        "manual_polygon_json": row["manual_polygon_json"],
    }


@app.get("/api/v1/events")
async def list_events(
    camera_id: Optional[str] = None,
    tier: Optional[str] = None,
    event_type: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    s: Settings = app.state.settings
    rows = await asyncio.to_thread(
        query_events,
        s.database_url,
        camera_id,
        tier,
        event_type,
        status,
        limit,
    )
    return {"count": len(rows), "events": rows}


@app.post("/api/v1/events/{event_id}/acknowledge")
async def acknowledge_safety_event(
    event_id: str,
    req: AcknowledgeEventRequest,
) -> dict[str, Any]:
    s: Settings = app.state.settings
    try:
        updated = await asyncio.to_thread(
            acknowledge_event,
            s.database_url,
            event_id,
            req.status,
            req.acknowledged_by,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid event_id UUID.") from exc

    if updated is None:
        raise HTTPException(status_code=404, detail=f"Event '{event_id}' not found.")

    return {"event": updated}


@app.post("/api/v1/interlock/{camera_id}/reset")
async def reset_interlock(
    camera_id: str,
    req: InterlockResetRequest | None = None,
) -> dict[str, Any]:
    s: Settings = app.state.settings
    body = req or InterlockResetRequest()

    await app.state.redis.delete(interlock_key(camera_id))
    log_row = await asyncio.to_thread(
        insert_interlock_log,
        s.database_url,
        camera_id,
        "RESET",
        body.reason,
        body.triggered_by,
        0.0,
    )

    reset_msg = {
        "kind": "interlock_reset",
        "payload": {
            "camera_id": camera_id,
            "action": "RESET",
            "engaged": False,
            "reason": body.reason,
            "triggered_by": body.triggered_by,
            "timestamp": log_row["created_at"].isoformat(),
        },
    }
    await app.state.redis.publish(ALERTS_CHANNEL, json.dumps(reset_msg))
    return {"camera_id": camera_id, "engaged": False, "log": log_row}


@app.get("/api/v1/analytics/summary")
async def analytics_summary(hours: int = Query(default=24, ge=1, le=720)) -> dict[str, Any]:
    s: Settings = app.state.settings
    return await asyncio.to_thread(query_analytics_summary, s.database_url, hours)


@app.post("/api/v1/analytics/shift-report")
async def create_shift_report(req: ShiftReportRequest | None = None) -> dict[str, Any]:
    s: Settings = app.state.settings
    body = req or ShiftReportRequest()
    report = await generate_shift_summary(s, hours=body.hours)
    return {
        "id": report["id"],
        "shift_start": report["shift_start"].isoformat(),
        "shift_end": report["shift_end"].isoformat(),
        "summary_markdown": report["summary_markdown"],
        "model_used": report["model_used"],
        "stats_json": report["stats_json"],
        "created_at": report["created_at"].isoformat(),
    }


@app.post("/api/v1/mock/trigger-event")
async def mock_trigger_event(req: MockTriggerEventRequest) -> dict[str, Any]:
    """On-demand synthetic event trigger for UI/backend testing (MOCK_MODE=true only)."""
    s: Settings = app.state.settings
    if not s.mock_mode:
        raise HTTPException(
            status_code=403,
            detail="POST /api/v1/mock/trigger-event is only enabled when MOCK_MODE=true.",
        )

    runner = app.state.camera_manager.get(req.camera_id)
    if runner is not None and hasattr(runner, "trigger_synthetic_event"):
        payload = await asyncio.to_thread(runner.trigger_synthetic_event, req.event_type, req.tier)
    else:
        payload = await asyncio.to_thread(
            emit_mock_event,
            req.camera_id,
            req.event_type,
            req.tier,
            s.redis_url,
            s.snapshots_dir,
        )
    return {"triggered": True, "event": payload}


@app.websocket("/ws/alerts")
async def ws_alerts(websocket: WebSocket) -> None:
    ws_manager: ConnectionManager = app.state.ws_manager
    await ws_manager.connect(websocket)
    try:
        while True:
            # Keep socket open cleanly; ignore optional client keepalive pings.
            await websocket.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
    except Exception:
        ws_manager.disconnect(websocket)
