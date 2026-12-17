# TransitGuard AI — Backend API & WebSocket Contract

Base HTTP URL: `http://localhost:8000`  
Interactive Swagger Docs: `http://localhost:8000/docs`  
WebSocket URL: `ws://localhost:8000/ws/alerts`

---

## 1. Health & System Status

### `GET /api/v1/health`
Returns backend status, running mode (`"mock"` vs `"gpu"`), Redis/TimescaleDB connectivity, GPU telemetry, active camera streams, and Path B queue depth.

```json
{
  "status": "ok",
  "mode": "mock",
  "mock_mode": true,
  "redis": { "connected": true, "error": null },
  "timescaledb": { "connected": true, "error": null },
  "gpu": {
    "available": false,
    "name": "CPU / No-GPU",
    "vram_used_mb": 0.0,
    "vram_total_mb": 0.0
  },
  "active_streams": ["cam_platform_1"],
  "path_b_queue_depth": 0
}
```

---

## 2. Camera Feeds, Control & Live Calibration

### `GET /api/v1/cameras`
Lists all configured cameras with DB metadata, live interlock status, saved calibration polygon, and live stream metrics.

### `POST /api/v1/cameras/{camera_id}/start`
Starts Path A vision processing (`UnifiedCameraRunner` in GPU mode, `MockCameraRunner` in `MOCK_MODE=true`).

Request body (all fields optional):
```json
{
  "source_uri": "datasets/railrakshak/data/samples/test.mp4",
  "enable_track_safety": true,
  "enable_luggage": true,
  "loop": true,
  "seg_refresh_sec": null
}
```

### `POST /api/v1/cameras/{camera_id}/stop`
Stops the active stream cleanly and marks status `STOPPED`.

### `GET /api/v1/cameras/{camera_id}/stream`
Live `multipart/x-mixed-replace; boundary=frame` MJPEG video feed for `<img src="http://localhost:8000/api/v1/cameras/cam_platform_1/stream" />`.

### `PUT /api/v1/cameras/{camera_id}/polygon`
Saves a manual `Track_Polygon` hazard zone to TimescaleDB and immediately hot-reloads the live runner (both GPU Shapely `TrackPolygonManager` and Mock Pillow renderer) without restarting the stream.

Request body:
```json
{
  "points": [[450, 175], [830, 175], [1060, 700], [220, 700]],
  "safety_margin_px": 10.0
}
```

---

## 3. Safety Events, Interlock & Snapshots

### `GET /api/v1/events`
Query TimescaleDB `safety_events` hypertable.
- Optional query params: `camera_id`, `tier` (`TIER_1_CRITICAL` | `TIER_2_WARNING`), `event_type` (`TRACK_INTRUSION` | `TRACK_FALL` | `PLATFORM_FALL` | `ABANDONED_LUGGAGE`), `status` (`OPEN` | `ACKNOWLEDGED` | `FALSE_ALARM` | `RESOLVED`), `limit` (default `100`, max `500`).

### `POST /api/v1/events/{event_id}/acknowledge`
```json
{
  "status": "ACKNOWLEDGED",
  "acknowledged_by": "station_operator"
}
```
Allowed statuses: `"ACKNOWLEDGED"`, `"FALSE_ALARM"`, `"RESOLVED"`.

### `POST /api/v1/interlock/{camera_id}/reset`
Clears the simulated Track Brake Interlock in Redis, logs a `RESET` audit entry to `interlock_logs`, and broadcasts an `interlock_reset` message over `/ws/alerts`.
```json
{
  "reason": "Track verified clear on CCTV",
  "triggered_by": "station_operator"
}
```

### `GET /snapshots/{filename}`
Static JPEG snapshots referenced by `event.snapshot_path` (e.g., `http://localhost:8000/snapshots/mock_cam_platform_1_ab12cd34.jpg`).

---

## 4. Analytics & Shift Summary

### `GET /api/v1/analytics/summary?hours=24`
Returns incident totals, false-alarm rate, event counts by type/tier, hourly TimescaleDB buckets, interlock action counts, and mean/P95 Path A latency (`mean_path_a_ms`, `p95_path_a_ms`, `mean_fps`, `mean_vram_mb`).

### `POST /api/v1/analytics/shift-report`
```json
{ "hours": 8 }
```
Runs Path B Shift Summary generation (async Gemini if `GEMINI_API_KEY` is configured, else deterministic Markdown fallback) and persists to `shift_summaries`.

---

## 5. Mock Testing Endpoint (`MOCK_MODE=true` Only)

### `POST /api/v1/mock/trigger-event`
Returns `403 Forbidden` when `MOCK_MODE=false`. When `MOCK_MODE=true`, triggers an immediate synthetic alert, saves a snapshot JPEG, pushes to Redis Pub/Sub `/ws/alerts`, engages Redis interlock (if `TIER_1_CRITICAL`), and queues Path B persistence.

```json
{
  "camera_id": "cam_platform_1",
  "event_type": "TRACK_INTRUSION",
  "tier": "TIER_1_CRITICAL"
}
```

---

## 6. Real-Time WebSocket (`WS /ws/alerts`)

Server broadcasts JSON strings from Redis Pub/Sub on two shapes:

1. **Safety Alert:**
```json
{
  "event_id": "uuid",
  "event_time": "2026-12-17T15:30:00+00:00",
  "camera_id": "cam_platform_1",
  "event_type": "TRACK_INTRUSION",
  "tier": "TIER_1_CRITICAL",
  "trigger_interlock": true,
  "confidence": 0.94,
  "track_id": 1,
  "snapshot_path": "/snapshots/mock_cam_platform_1_abcd1234.jpg",
  "latency_ms": 18.4,
  "status": "OPEN",
  "metadata_json": {}
}
```

2. **1 Hz Camera Telemetry:**
```json
{
  "kind": "telemetry",
  "payload": {
    "recorded_at": "2026-12-17T15:30:00+00:00",
    "camera_id": "cam_platform_1",
    "fps": 15.0,
    "path_a_ms": 18.4,
    "pose_ms": 6.2,
    "stgcn_ms": 1.1,
    "luggage_ms": 5.4,
    "vram_mb": 0.0,
    "active_persons": 1,
    "active_bags": 1
  }
}
```

3. **Interlock Reset Notification:**
```json
{
  "kind": "interlock_reset",
  "payload": {
    "camera_id": "cam_platform_1",
    "action": "RESET",
    "engaged": false,
    "reason": "Track verified clear on CCTV",
    "triggered_by": "station_operator",
    "timestamp": "2026-12-17T15:31:00+00:00"
  }
}
```
