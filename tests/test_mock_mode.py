"""No-GPU Mock Mode tests (`MOCK_MODE=true` + MockCameraRunner + /api/v1/mock/trigger-event)."""

from __future__ import annotations

import asyncio
from pathlib import Path
import time
import uuid

from fastapi.testclient import TestClient
import redis

from backend.config import get_settings
from backend.constants import PATH_B_QUEUE_KEY, interlock_key
from backend.db import get_db_conn
from backend.main import app


def _cleanup_mock_artifacts(cam_id: str, snapshot_paths: list[str]) -> None:
    settings = get_settings()
    r = redis.Redis.from_url(settings.redis_url, decode_responses=True)
    try:
        r.delete(interlock_key(cam_id))
        r.delete(PATH_B_QUEUE_KEY)
    finally:
        r.close()

    with get_db_conn(settings.database_url) as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM safety_events WHERE camera_id = %s", (cam_id,))
            cur.execute("DELETE FROM interlock_logs WHERE camera_id = %s", (cam_id,))
            cur.execute("DELETE FROM telemetry_metrics WHERE camera_id = %s", (cam_id,))
            cur.execute("DELETE FROM cameras WHERE camera_id = %s", (cam_id,))
        conn.commit()

    for snap in snapshot_paths:
        if snap and snap.startswith("/snapshots/"):
            fname = snap.split("/snapshots/", 1)[1]
            fp = settings.snapshots_dir / fname
            if fp.exists():
                fp.unlink()


def test_mock_mode_health_mjpeg_polygon_and_path_b_persistence(monkeypatch) -> None:
    """Verify MOCK_MODE health, synthetic MJPEG stream, live polygon update, and Path B flush."""
    cam_id = f"cam_mock_{uuid.uuid4().hex[:6]}"
    snap_paths: list[str] = []
    monkeypatch.setenv("MOCK_MODE", "true")
    get_settings.cache_clear()

    try:
        with TestClient(app) as client:
            health = client.get("/api/v1/health")
            assert health.status_code == 200
            hdata = health.json()
            assert hdata["mode"] == "mock"
            assert hdata["mock_mode"] is True

            start = client.post(
                f"/api/v1/cameras/{cam_id}/start",
                json={"enable_track_safety": True, "enable_luggage": True, "loop": True},
            )
            assert start.status_code == 200, start.text
            assert start.json()["runner"]["mode"] == "mock"

            # Read at least 2 valid JPEG frames from synthetic MJPEG endpoint
            frames_seen = 0
            buf = bytearray()
            with client.stream("GET", f"/api/v1/cameras/{cam_id}/stream") as stream_resp:
                assert stream_resp.status_code == 200
                for chunk in stream_resp.iter_bytes():
                    buf.extend(chunk)
                    while True:
                        s_idx = buf.find(b"\xff\xd8")
                        if s_idx == -1:
                            break
                        e_idx = buf.find(b"\xff\xd9", s_idx + 2)
                        if e_idx == -1:
                            break
                        frames_seen += 1
                        del buf[: e_idx + 2]
                        if frames_seen >= 2:
                            break
                    if frames_seen >= 2:
                        break
            assert frames_seen >= 2

            # Hot-reload polygon live on active MockCameraRunner
            poly_resp = client.put(
                f"/api/v1/cameras/{cam_id}/polygon",
                json={
                    "points": [[300, 200], [900, 200], [1000, 680], [200, 680]],
                    "safety_margin_px": 10.0,
                },
            )
            assert poly_resp.status_code == 200
            assert poly_resp.json()["saved"] is True
            assert poly_resp.json()["reloaded_live"] is True

            # Wait briefly so 1 Hz telemetry is queued, trigger an event, then flush Path B
            time.sleep(1.1)
            trig = client.post(
                "/api/v1/mock/trigger-event",
                json={"camera_id": cam_id, "event_type": "ABANDONED_LUGGAGE", "tier": "TIER_2_WARNING"},
            )
            assert trig.status_code == 200
            ev_payload = trig.json()["event"]
            if ev_payload.get("snapshot_path"):
                snap_paths.append(ev_payload["snapshot_path"])

            flushed = asyncio.run(app.state.path_b_worker.flush_once())
            assert flushed["events"] >= 1
            assert flushed["telemetry"] >= 1

            evs = client.get(f"/api/v1/events?camera_id={cam_id}").json()["events"]
            assert any(e["event_id"] == ev_payload["event_id"] for e in evs)

            snap_resp = client.get(ev_payload["snapshot_path"])
            assert snap_resp.status_code == 200
            assert snap_resp.content.startswith(b"\xff\xd8")

            stop = client.post(f"/api/v1/cameras/{cam_id}/stop")
            assert stop.status_code == 200
    finally:
        _cleanup_mock_artifacts(cam_id, snap_paths)
        monkeypatch.delenv("MOCK_MODE", raising=False)
        get_settings.cache_clear()


def test_mock_trigger_endpoint_allowed_in_mock_and_forbidden_in_gpu_mode(monkeypatch) -> None:
    """Verify POST /api/v1/mock/trigger-event broadcasts over WS in mock mode and returns 403 otherwise."""
    cam_id = f"cam_trig_{uuid.uuid4().hex[:6]}"
    snap_paths: list[str] = []

    try:
        monkeypatch.setenv("MOCK_MODE", "true")
        get_settings.cache_clear()
        with TestClient(app) as client:
            with client.websocket_connect("/ws/alerts") as ws:
                time.sleep(0.05)
                t0 = time.perf_counter()
                resp = client.post(
                    "/api/v1/mock/trigger-event",
                    json={"camera_id": cam_id, "event_type": "TRACK_INTRUSION", "tier": "TIER_1_CRITICAL"},
                )
                assert resp.status_code == 200
                ev_payload = resp.json()["event"]
                if ev_payload.get("snapshot_path"):
                    snap_paths.append(ev_payload["snapshot_path"])

                received = None
                for _ in range(10):
                    msg = ws.receive_json()
                    if msg.get("event_id") == ev_payload["event_id"]:
                        received = msg
                        break
                delivery_ms = (time.perf_counter() - t0) * 1000.0
                assert received is not None
                assert received["tier"] == "TIER_1_CRITICAL"
                assert received["trigger_interlock"] is True
                assert delivery_ms < 500.0

            flushed = asyncio.run(app.state.path_b_worker.flush_once())
            assert flushed["events"] >= 1
            assert flushed["interlocks"] >= 1

        monkeypatch.setenv("MOCK_MODE", "false")
        get_settings.cache_clear()
        with TestClient(app) as client:
            forbidden = client.post(
                "/api/v1/mock/trigger-event",
                json={"camera_id": cam_id, "event_type": "TRACK_INTRUSION", "tier": "TIER_1_CRITICAL"},
            )
            assert forbidden.status_code == 403
    finally:
        _cleanup_mock_artifacts(cam_id, snap_paths)
        monkeypatch.delenv("MOCK_MODE", raising=False)
        get_settings.cache_clear()
