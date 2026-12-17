"""Synchronous TimescaleDB/PostgreSQL helpers (executed via asyncio.to_thread in Path B & API)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional
import uuid

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb


def get_db_conn(database_url: str) -> psycopg.Connection[dict[str, Any]]:
    return psycopg.connect(database_url, row_factory=dict_row, connect_timeout=3)


def check_db_health(database_url: str) -> tuple[bool, Optional[str]]:
    try:
        with get_db_conn(database_url) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 AS ok")
                cur.fetchone()
        return True, None
    except Exception as exc:
        return False, str(exc)


def ensure_camera_row(
    database_url: str,
    camera_id: str,
    name: Optional[str] = None,
    location: Optional[str] = None,
    source_uri: Optional[str] = None,
) -> None:
    with get_db_conn(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO cameras (camera_id, name, location, source_uri, status)
                VALUES (%s, %s, %s, %s, 'STOPPED')
                ON CONFLICT (camera_id) DO NOTHING
                """,
                (
                    camera_id,
                    name or camera_id,
                    location or "Station Zone",
                    source_uri,
                ),
            )
        conn.commit()


def get_cameras_db(database_url: str) -> list[dict[str, Any]]:
    with get_db_conn(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT camera_id, name, location, source_uri, status, manual_polygon_json, updated_at
                FROM cameras
                ORDER BY camera_id ASC
                """
            )
            return list(cur.fetchall())


def get_camera_db(database_url: str, camera_id: str) -> Optional[dict[str, Any]]:
    with get_db_conn(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT camera_id, name, location, source_uri, status, manual_polygon_json, updated_at
                FROM cameras
                WHERE camera_id = %s
                """,
                (camera_id,),
            )
            return cur.fetchone()


def set_camera_status(
    database_url: str,
    camera_id: str,
    status: str,
    source_uri: Optional[str] = None,
) -> None:
    ensure_camera_row(database_url, camera_id=camera_id, source_uri=source_uri)
    with get_db_conn(database_url) as conn:
        with conn.cursor() as cur:
            if source_uri is not None:
                cur.execute(
                    """
                    UPDATE cameras
                    SET status = %s, source_uri = %s, updated_at = NOW()
                    WHERE camera_id = %s
                    """,
                    (status, source_uri, camera_id),
                )
            else:
                cur.execute(
                    """
                    UPDATE cameras
                    SET status = %s, updated_at = NOW()
                    WHERE camera_id = %s
                    """,
                    (status, camera_id),
                )
        conn.commit()


def update_camera_polygon(
    database_url: str,
    camera_id: str,
    polygon_payload: dict[str, Any],
) -> dict[str, Any]:
    ensure_camera_row(database_url, camera_id=camera_id)
    with get_db_conn(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE cameras
                SET manual_polygon_json = %s, updated_at = NOW()
                WHERE camera_id = %s
                RETURNING camera_id, name, location, source_uri, status, manual_polygon_json, updated_at
                """,
                (Jsonb(polygon_payload), camera_id),
            )
            row = cur.fetchone()
        conn.commit()
    assert row is not None
    return row


def query_events(
    database_url: str,
    camera_id: Optional[str] = None,
    tier: Optional[str] = None,
    event_type: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if camera_id:
        clauses.append("camera_id = %s")
        params.append(camera_id)
    if tier:
        clauses.append("tier = %s")
        params.append(tier)
    if event_type:
        clauses.append("event_type = %s")
        params.append(event_type)
    if status:
        clauses.append("status = %s")
        params.append(status)

    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    params.append(max(1, min(limit, 500)))
    sql = f"""
        SELECT event_id, event_time, camera_id, event_type, tier, trigger_interlock,
               confidence, track_id, metadata_json, snapshot_path, latency_ms,
               status, acknowledged_by, acknowledged_at
        FROM safety_events
        {where_sql}
        ORDER BY event_time DESC
        LIMIT %s
    """
    with get_db_conn(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = list(cur.fetchall())
    for r in rows:
        r["event_id"] = str(r["event_id"])
    return rows


def acknowledge_event(
    database_url: str,
    event_id: str,
    status: str,
    acknowledged_by: str,
) -> Optional[dict[str, Any]]:
    uid = uuid.UUID(str(event_id))
    with get_db_conn(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE safety_events
                SET status = %s, acknowledged_by = %s, acknowledged_at = NOW()
                WHERE event_id = %s
                RETURNING event_id, event_time, camera_id, event_type, tier, trigger_interlock,
                          confidence, track_id, metadata_json, snapshot_path, latency_ms,
                          status, acknowledged_by, acknowledged_at
                """,
                (status, acknowledged_by, uid),
            )
            row = cur.fetchone()
        conn.commit()
    if row is not None:
        row["event_id"] = str(row["event_id"])
    return row


def insert_interlock_log(
    database_url: str,
    camera_id: str,
    action: str,
    reason: Optional[str] = None,
    triggered_by: Optional[str] = None,
    latency_ms: float = 0.0,
) -> dict[str, Any]:
    with get_db_conn(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO interlock_logs (camera_id, action, reason, triggered_by, latency_ms)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id, camera_id, action, reason, triggered_by, latency_ms, created_at
                """,
                (camera_id, action, reason, triggered_by, latency_ms),
            )
            row = cur.fetchone()
        conn.commit()
    assert row is not None
    return row


def batch_insert_path_b(
    database_url: str,
    safety_events: list[dict[str, Any]],
    interlock_logs: list[dict[str, Any]],
    telemetry_rows: list[dict[str, Any]],
) -> tuple[int, int, int]:
    """Persist drained Path B queue records in a single TimescaleDB transaction."""
    if not safety_events and not interlock_logs and not telemetry_rows:
        return 0, 0, 0

    with get_db_conn(database_url) as conn:
        with conn.cursor() as cur:
            if safety_events:
                event_tuples = [
                    (
                        uuid.UUID(str(ev.get("event_id") or uuid.uuid4())),
                        ev.get("event_time") or datetime.now(timezone.utc),
                        ev["camera_id"],
                        ev["event_type"],
                        ev["tier"],
                        bool(ev.get("trigger_interlock", False)),
                        float(ev.get("confidence", 0.0)),
                        ev.get("track_id"),
                        Jsonb(ev.get("metadata_json") or {}),
                        ev.get("snapshot_path"),
                        float(ev.get("latency_ms", 0.0)),
                        ev.get("status", "OPEN"),
                    )
                    for ev in safety_events
                ]
                cur.executemany(
                    """
                    INSERT INTO safety_events (
                        event_id, event_time, camera_id, event_type, tier,
                        trigger_interlock, confidence, track_id, metadata_json,
                        snapshot_path, latency_ms, status
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (event_id, event_time) DO NOTHING
                    """,
                    event_tuples,
                )

            if interlock_logs:
                interlock_tuples = [
                    (
                        il["camera_id"],
                        il["action"],
                        il.get("reason"),
                        il.get("triggered_by"),
                        float(il.get("latency_ms", 0.0)),
                        il.get("created_at") or datetime.now(timezone.utc),
                    )
                    for il in interlock_logs
                ]
                cur.executemany(
                    """
                    INSERT INTO interlock_logs (
                        camera_id, action, reason, triggered_by, latency_ms, created_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    interlock_tuples,
                )

            if telemetry_rows:
                tel_tuples = [
                    (
                        t.get("recorded_at") or datetime.now(timezone.utc),
                        t["camera_id"],
                        float(t.get("fps", 0.0)),
                        float(t.get("path_a_ms", 0.0)),
                        float(t.get("pose_ms", 0.0)),
                        float(t.get("stgcn_ms", 0.0)),
                        float(t.get("luggage_ms", 0.0)),
                        float(t.get("vram_mb", 0.0)),
                        int(t.get("active_persons", 0)),
                        int(t.get("active_bags", 0)),
                    )
                    for t in telemetry_rows
                ]
                cur.executemany(
                    """
                    INSERT INTO telemetry_metrics (
                        recorded_at, camera_id, fps, path_a_ms, pose_ms,
                        stgcn_ms, luggage_ms, vram_mb, active_persons, active_bags
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    tel_tuples,
                )
        conn.commit()
    return len(safety_events), len(interlock_logs), len(telemetry_rows)


def query_analytics_summary(database_url: str, hours: int = 24) -> dict[str, Any]:
    hours_clamped = max(1, min(int(hours), 24 * 30))
    with get_db_conn(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    COUNT(*)::int AS total_events,
                    COUNT(*) FILTER (WHERE status = 'OPEN')::int AS open_events,
                    COUNT(*) FILTER (WHERE status = 'ACKNOWLEDGED')::int AS acknowledged_events,
                    COUNT(*) FILTER (WHERE status = 'FALSE_ALARM')::int AS false_alarm_events,
                    COUNT(*) FILTER (WHERE status = 'RESOLVED')::int AS resolved_events,
                    COUNT(*) FILTER (WHERE trigger_interlock = TRUE)::int AS interlock_events
                FROM safety_events
                WHERE event_time >= NOW() - make_interval(hours => %s)
                """,
                (hours_clamped,),
            )
            totals = cur.fetchone() or {}

            cur.execute(
                """
                SELECT event_type, COUNT(*)::int AS count
                FROM safety_events
                WHERE event_time >= NOW() - make_interval(hours => %s)
                GROUP BY event_type
                """,
                (hours_clamped,),
            )
            by_type = {r["event_type"]: r["count"] for r in cur.fetchall()}

            cur.execute(
                """
                SELECT tier, COUNT(*)::int AS count
                FROM safety_events
                WHERE event_time >= NOW() - make_interval(hours => %s)
                GROUP BY tier
                """,
                (hours_clamped,),
            )
            by_tier = {r["tier"]: r["count"] for r in cur.fetchall()}

            cur.execute(
                """
                SELECT
                    time_bucket('1 hour', event_time) AS bucket,
                    COUNT(*)::int AS count
                FROM safety_events
                WHERE event_time >= NOW() - make_interval(hours => %s)
                GROUP BY bucket
                ORDER BY bucket ASC
                """,
                (hours_clamped,),
            )
            hourly = [
                {"bucket": r["bucket"].isoformat(), "count": r["count"]}
                for r in cur.fetchall()
            ]

            cur.execute(
                """
                SELECT
                    COALESCE(AVG(path_a_ms), 0.0)::float AS mean_path_a_ms,
                    COALESCE(percentile_cont(0.95) WITHIN GROUP (ORDER BY path_a_ms), 0.0)::float AS p95_path_a_ms,
                    COALESCE(AVG(fps), 0.0)::float AS mean_fps,
                    COALESCE(AVG(vram_mb), 0.0)::float AS mean_vram_mb,
                    COUNT(*)::int AS telemetry_samples
                FROM telemetry_metrics
                WHERE recorded_at >= NOW() - make_interval(hours => %s)
                """,
                (hours_clamped,),
            )
            perf = cur.fetchone() or {}

            cur.execute(
                """
                SELECT action, COUNT(*)::int AS count
                FROM interlock_logs
                WHERE created_at >= NOW() - make_interval(hours => %s)
                GROUP BY action
                """,
                (hours_clamped,),
            )
            interlocks_by_action = {r["action"]: r["count"] for r in cur.fetchall()}

    total_ev = int(totals.get("total_events", 0))
    false_alarm_ev = int(totals.get("false_alarm_events", 0))
    false_alarm_rate = round(false_alarm_ev / total_ev, 4) if total_ev > 0 else 0.0

    return {
        "window_hours": hours_clamped,
        "total_events": total_ev,
        "open_events": int(totals.get("open_events", 0)),
        "acknowledged_events": int(totals.get("acknowledged_events", 0)),
        "false_alarm_events": false_alarm_ev,
        "resolved_events": int(totals.get("resolved_events", 0)),
        "interlock_events": int(totals.get("interlock_events", 0)),
        "false_alarm_rate": false_alarm_rate,
        "by_type": by_type,
        "by_tier": by_tier,
        "hourly_incidents": hourly,
        "interlocks_by_action": interlocks_by_action,
        "mean_path_a_ms": round(float(perf.get("mean_path_a_ms", 0.0)), 2),
        "p95_path_a_ms": round(float(perf.get("p95_path_a_ms", 0.0)), 2),
        "mean_fps": round(float(perf.get("mean_fps", 0.0)), 2),
        "mean_vram_mb": round(float(perf.get("mean_vram_mb", 0.0)), 1),
        "telemetry_samples": int(perf.get("telemetry_samples", 0)),
    }


def insert_shift_summary(
    database_url: str,
    shift_start: datetime,
    shift_end: datetime,
    summary_markdown: str,
    model_used: str,
    stats_json: dict[str, Any],
) -> dict[str, Any]:
    with get_db_conn(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO shift_summaries (
                    shift_start, shift_end, summary_markdown, model_used, stats_json
                )
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id, shift_start, shift_end, summary_markdown, model_used, stats_json, created_at
                """,
                (shift_start, shift_end, summary_markdown, model_used, Jsonb(stats_json)),
            )
            row = cur.fetchone()
        conn.commit()
    assert row is not None
    return row
