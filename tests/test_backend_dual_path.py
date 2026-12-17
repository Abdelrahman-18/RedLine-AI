"""Stage 3 Dual-Path integration tests (Redis Pub/Sub, WebSockets, Path B worker, TimescaleDB)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import uuid

from fastapi.testclient import TestClient
import pytest
import redis

from backend.config import get_settings
from backend.db import get_db_conn
from backend.main import app
from vision_engine.track_safety.schemas import TrackPolygonConfig
from vision_engine.track_safety.track_polygon import TrackPolygonManager
from vision_engine.unified_runner import ALERTS_CHANNEL, PATH_B_QUEUE_KEY, interlock_key


def _cleanup_test_camera(cam_id: str) -> None:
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


def test_health_and_cameras_seeded() -> None:
    """Verify Redis + TimescaleDB health, GPU metadata, and seeded platform/concourse cameras."""
    with TestClient(app) as client:
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["redis"]["connected"] is True
        assert data["timescaledb"]["connected"] is True
        assert "gpu" in data and "vram_total_mb" in data["gpu"]

        cam_resp = client.get("/api/v1/cameras")
        assert cam_resp.status_code == 200
        cam_ids = {c["camera_id"] for c in cam_resp.json()["cameras"]}
        assert "cam_platform_1" in cam_ids
        assert "cam_concourse_1" in cam_ids


def test_path_a_redis_publish_to_websocket_sla() -> None:
    """Verify Path A alert published to Redis arrives over /ws/alerts well under 500 ms."""
    settings = get_settings()
    cam_id = f"cam_test_ws_{uuid.uuid4().hex[:6]}"
    ev_id = str(uuid.uuid4())
    r = redis.Redis.from_url(settings.redis_url, decode_responses=True)

    try:
        with TestClient(app) as client:
            with client.websocket_connect("/ws/alerts") as ws:
                time.sleep(0.05)
                payload = {
                    "event_id": ev_id,
                    "event_time": datetime.now(timezone.utc).isoformat(),
                    "camera_id": cam_id,
                    "event_type": "TRACK_FALL",
                    "tier": "TIER_1_CRITICAL",
                    "trigger_interlock": True,
                    "confidence": 0.96,
                    "track_id": 11,
                    "latency_ms": 28.4,
                    "status": "OPEN",
                }
                t0 = time.perf_counter()
                r.publish(ALERTS_CHANNEL, json.dumps(payload))

                received = None
                for _ in range(10):
                    msg = ws.receive_json()
                    if msg.get("event_id") == ev_id:
                        received = msg
                        break
                delivery_ms = (time.perf_counter() - t0) * 1000.0
                assert received is not None
                assert received["tier"] == "TIER_1_CRITICAL"
                assert received["trigger_interlock"] is True
                assert delivery_ms < 500.0
    finally:
        r.close()
        _cleanup_test_camera(cam_id)


def test_path_b_batch_worker_persists_events_interlocks_and_telemetry() -> None:
    """Verify Path B worker drains Redis queue in batch into TimescaleDB tables."""
    settings = get_settings()
    cam_id = f"cam_test_pb_{uuid.uuid4().hex[:6]}"
    ev_id = str(uuid.uuid4())
    now_iso = datetime.now(timezone.utc).isoformat()
    r = redis.Redis.from_url(settings.redis_url, decode_responses=True)

    try:
        r.delete(PATH_B_QUEUE_KEY)
        r.rpush(
            PATH_B_QUEUE_KEY,
            json.dumps(
                {
                    "kind": "safety_event",
                    "payload": {
                        "event_id": ev_id,
                        "event_time": now_iso,
                        "camera_id": cam_id,
                        "event_type": "TRACK_INTRUSION",
                        "tier": "TIER_1_CRITICAL",
                        "trigger_interlock": True,
                        "confidence": 0.91,
                        "track_id": 7,
                        "metadata_json": {"in_track_zone": True},
                        "snapshot_path": "/snapshots/dummy.jpg",
                        "latency_ms": 31.2,
                        "status": "OPEN",
                    },
                }
            ),
            json.dumps(
                {
                    "kind": "interlock_log",
                    "payload": {
                        "camera_id": cam_id,
                        "action": "ENGAGED",
                        "reason": "TRACK_INTRUSION (track 7)",
                        "triggered_by": "path_a_reflex",
                        "latency_ms": 31.2,
                        "created_at": now_iso,
                    },
                }
            ),
            json.dumps(
                {
                    "kind": "telemetry",
                    "payload": {
                        "recorded_at": now_iso,
                        "camera_id": cam_id,
                        "fps": 38.5,
                        "path_a_ms": 26.0,
                        "pose_ms": 19.5,
                        "stgcn_ms": 2.1,
                        "luggage_ms": 0.0,
                        "vram_mb": 1450.0,
                        "active_persons": 1,
                        "active_bags": 0,
                    },
                }
            ),
        )

        with TestClient(app) as client:
            flushed = asyncio.run(app.state.path_b_worker.flush_once())
            assert flushed == {"events": 1, "interlocks": 1, "telemetry": 1}
            assert r.llen(PATH_B_QUEUE_KEY) == 0

            ev_resp = client.get(f"/api/v1/events?camera_id={cam_id}&tier=TIER_1_CRITICAL")
            assert ev_resp.status_code == 200
            events = ev_resp.json()["events"]
            assert len(events) == 1
            assert events[0]["event_id"] == ev_id
            assert events[0]["event_type"] == "TRACK_INTRUSION"

            an_resp = client.get("/api/v1/analytics/summary?hours=1")
            assert an_resp.status_code == 200
            an = an_resp.json()
            assert an["total_events"] >= 1
            assert an["telemetry_samples"] >= 1
            assert an["mean_path_a_ms"] > 0.0
    finally:
        r.close()
        _cleanup_test_camera(cam_id)


def test_manual_polygon_put_persists_and_hot_reloads() -> None:
    """Verify PUT /api/v1/cameras/{id}/polygon persists to TimescaleDB and reloads live manager."""
    cam_id = f"cam_test_poly_{uuid.uuid4().hex[:6]}"
    poly_mgr = TrackPolygonManager(TrackPolygonConfig(safety_margin_px=0.0), seg_model=object())

    class _StubRunner:
        def update_manual_polygon(self, points, safety_margin_px=None) -> bool:
            poly_mgr.set_manual_polygon(points, safety_margin_px=safety_margin_px)
            return True

        def status_snapshot(self) -> dict:
            return {"running": True, "camera_id": cam_id}

        def stop(self) -> None:
            return None

    try:
        with TestClient(app) as client:
            app.state.camera_manager.attach_runner(cam_id, _StubRunner())
            assert poly_mgr.intersects_point(150.0, 250.0) is False

            resp = client.put(
                f"/api/v1/cameras/{cam_id}/polygon",
                json={
                    "points": [[100, 200], [250, 200], [250, 350], [100, 350]],
                    "safety_margin_px": 5.0,
                },
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["saved"] is True
            assert body["reloaded_live"] is True

            assert poly_mgr.intersects_point(150.0, 250.0) is True
            assert poly_mgr.intersects_point(253.0, 250.0) is True  # within +5px margin
            assert poly_mgr.intersects_point(400.0, 400.0) is False

            cams = client.get("/api/v1/cameras").json()["cameras"]
            match = next(c for c in cams if c["camera_id"] == cam_id)
            assert match["manual_polygon_json"]["points"][0] == [100, 200]
            app.state.camera_manager.stop_camera(cam_id)
    finally:
        _cleanup_test_camera(cam_id)


def test_event_acknowledge_false_alarm_and_interlock_reset_audit() -> None:
    """Verify event acknowledge/false-alarm update and interlock reset audit + WebSocket event."""
    settings = get_settings()
    cam_id = f"cam_test_ack_{uuid.uuid4().hex[:6]}"
    ev_id = str(uuid.uuid4())
    now_iso = datetime.now(timezone.utc).isoformat()
    r = redis.Redis.from_url(settings.redis_url, decode_responses=True)

    try:
        r.delete(PATH_B_QUEUE_KEY)
        r.set(interlock_key(cam_id), json.dumps({"camera_id": cam_id, "engaged": True}))
        r.rpush(
            PATH_B_QUEUE_KEY,
            json.dumps(
                {
                    "kind": "safety_event",
                    "payload": {
                        "event_id": ev_id,
                        "event_time": now_iso,
                        "camera_id": cam_id,
                        "event_type": "ABANDONED_LUGGAGE",
                        "tier": "TIER_2_WARNING",
                        "trigger_interlock": False,
                        "confidence": 0.87,
                        "track_id": 42,
                        "metadata_json": {"dwell_sec": 16.5},
                        "latency_ms": 22.1,
                        "status": "OPEN",
                    },
                }
            ),
        )

        with TestClient(app) as client:
            asyncio.run(app.state.path_b_worker.flush_once())

            ack_resp = client.post(
                f"/api/v1/events/{ev_id}/acknowledge",
                json={"status": "FALSE_ALARM", "acknowledged_by": "supervisor_ali"},
            )
            assert ack_resp.status_code == 200
            ev_data = ack_resp.json()["event"]
            assert ev_data["status"] == "FALSE_ALARM"
            assert ev_data["acknowledged_by"] == "supervisor_ali"
            assert ev_data["acknowledged_at"] is not None

            with client.websocket_connect("/ws/alerts") as ws:
                time.sleep(0.05)
                reset_resp = client.post(
                    f"/api/v1/interlock/{cam_id}/reset",
                    json={"reason": "Track verified clear on CCTV", "triggered_by": "supervisor_ali"},
                )
                assert reset_resp.status_code == 200
                reset_body = reset_resp.json()
                assert reset_body["engaged"] is False
                assert reset_body["log"]["action"] == "RESET"

                assert r.get(interlock_key(cam_id)) is None
                ws_msg = None
                for _ in range(10):
                    msg = ws.receive_json()
                    if msg.get("kind") == "interlock_reset" and msg.get("payload", {}).get("camera_id") == cam_id:
                        ws_msg = msg
                        break
                assert ws_msg is not None
                assert ws_msg["payload"]["action"] == "RESET"
    finally:
        r.close()
        _cleanup_test_camera(cam_id)


def test_analytics_summary_and_shift_report() -> None:
    """Verify /api/v1/analytics/summary and /api/v1/analytics/shift-report persistence."""
    settings = get_settings()
    report_id = None
    try:
        with TestClient(app) as client:
            summary_resp = client.get("/api/v1/analytics/summary?hours=24")
            assert summary_resp.status_code == 200
            summary = summary_resp.json()
            assert "false_alarm_rate" in summary
            assert "hourly_incidents" in summary

            rep_resp = client.post("/api/v1/analytics/shift-report", json={"hours": 8})
            assert rep_resp.status_code == 200
            rep = rep_resp.json()
            report_id = rep["id"]
            assert "Station Shift Safety Report" in rep["summary_markdown"]
            assert rep["model_used"] != ""
            assert isinstance(rep["stats_json"], dict)
    finally:
        if report_id is not None:
            with get_db_conn(settings.database_url) as conn:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM shift_summaries WHERE id = %s", (report_id,))
                conn.commit()
