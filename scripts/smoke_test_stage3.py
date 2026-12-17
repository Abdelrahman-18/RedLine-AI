"""End-to-end Stage 3 Smoke Test: FastAPI + Unified GPU Runner + MJPEG + WS + Path B -> TimescaleDB."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import httpx
import websockets

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_EXE = Path(sys.executable)
BASE_HTTP = "http://127.0.0.1:8000"
BASE_WS = "ws://127.0.0.1:8000/ws/alerts"


def _build_env() -> dict[str, str]:
    env = os.environ.copy()
    env["HF_HOME"] = str(REPO_ROOT / ".cache" / "huggingface")
    env["HF_HUB_CACHE"] = str(REPO_ROOT / ".cache" / "huggingface" / "hub")
    env["TMP"] = str(REPO_ROOT / ".tmp")
    env["TEMP"] = str(REPO_ROOT / ".tmp")
    env["UV_CACHE_DIR"] = str(REPO_ROOT / ".cache" / "uv")
    env["YOLO_CONFIG_DIR"] = str(REPO_ROOT / ".cache" / "ultralytics")
    return env


async def _wait_for_health(client: httpx.AsyncClient, timeout_sec: float = 30.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    last_err: str = ""
    while time.monotonic() < deadline:
        try:
            resp = await client.get(f"{BASE_HTTP}/api/v1/health")
            if resp.status_code == 200:
                data = resp.json()
                if data.get("redis", {}).get("connected") and data.get("timescaledb", {}).get("connected"):
                    return data
        except Exception as exc:
            last_err = str(exc)
        await asyncio.sleep(0.5)
    raise RuntimeError(f"FastAPI health check failed within {timeout_sec}s: {last_err}")


async def _consume_ws(
    telemetry_msgs: list[dict[str, Any]],
    alert_msgs: list[dict[str, Any]],
    stop_evt: asyncio.Event,
) -> None:
    async with websockets.connect(BASE_WS) as ws:
        while not stop_evt.is_set():
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            except websockets.ConnectionClosed:
                break
            data = json.loads(raw)
            if data.get("kind") == "telemetry":
                telemetry_msgs.append(data["payload"])
            else:
                alert_msgs.append(data)


async def _read_mjpeg_frames(client: httpx.AsyncClient, min_frames: int = 3) -> int:
    frames_seen = 0
    buf = bytearray()
    async with client.stream("GET", f"{BASE_HTTP}/api/v1/cameras/cam_platform_1/stream") as resp:
        assert resp.status_code == 200, f"Expected 200 OK on MJPEG stream, got {resp.status_code}"
        async for chunk in resp.aiter_bytes():
            buf.extend(chunk)
            while True:
                start = buf.find(b"\xff\xd8")
                if start == -1:
                    break
                end = buf.find(b"\xff\xd9", start + 2)
                if end == -1:
                    break
                frames_seen += 1
                del buf[: end + 2]
                if frames_seen >= min_frames:
                    return frames_seen
    return frames_seen


async def main_async() -> None:
    proc = subprocess.Popen(
        [str(PYTHON_EXE), "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(REPO_ROOT),
        env=_build_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    telemetry_msgs: list[dict[str, Any]] = []
    alert_msgs: list[dict[str, Any]] = []
    ws_stop = asyncio.Event()
    ws_task: asyncio.Task[None] | None = None

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(60.0)) as client:
            health0 = await _wait_for_health(client, timeout_sec=30.0)
            print(f"[Smoke] Health ready: GPU={health0['gpu']['name']} VRAM={health0['gpu']['vram_used_mb']} MB")

            ws_task = asyncio.create_task(_consume_ws(telemetry_msgs, alert_msgs, ws_stop))
            await asyncio.sleep(0.2)

            start_resp = await client.post(
                f"{BASE_HTTP}/api/v1/cameras/cam_platform_1/start",
                json={
                    "source_uri": "datasets/railrakshak/data/samples/Test2.mp4",
                    "enable_track_safety": True,
                    "enable_luggage": True,
                    "loop": True,
                    "seg_refresh_sec": 0.5,
                },
            )
            assert start_resp.status_code == 200, start_resp.text
            print("[Smoke] Camera started (Track Safety + Luggage unified on GPU 0)")

            frames_seen = await _read_mjpeg_frames(client, min_frames=3)
            assert frames_seen >= 3, f"Only received {frames_seen} JPEG frames"
            print(f"[Smoke] MJPEG stream verified ({frames_seen} valid JPEG frames received)")

            print("[Smoke] Streaming for 7.5s to verify 1 Hz telemetry, alerts, and 5s Path B DB flush...")
            await asyncio.sleep(7.5)

            health1 = (await client.get(f"{BASE_HTTP}/api/v1/health")).json()
            vram_used = float(health1["gpu"]["vram_used_mb"])
            vram_total = float(health1["gpu"]["vram_total_mb"])
            assert vram_used < 6144.0, f"VRAM exceeded 6 GB limit: {vram_used} MB"
            print(f"[Smoke] Peak/Active VRAM: {vram_used:.1f} / {vram_total:.1f} MB")

            summary = (await client.get(f"{BASE_HTTP}/api/v1/analytics/summary?hours=1")).json()
            assert summary["telemetry_samples"] >= 1, f"Expected Path B telemetry rows, got {summary}"
            assert summary["mean_path_a_ms"] < 500.0, f"Path A exceeded 500 ms SLA: {summary['mean_path_a_ms']}"
            print(
                f"[Smoke] Path B Analytics: samples={summary['telemetry_samples']} | "
                f"mean_path_a={summary['mean_path_a_ms']} ms | p95_path_a={summary['p95_path_a_ms']} ms | "
                f"mean_fps={summary['mean_fps']}"
            )

            events_resp = (await client.get(f"{BASE_HTTP}/api/v1/events?camera_id=cam_platform_1&limit=20")).json()
            print(f"[Smoke] Persisted events for cam_platform_1: {events_resp['count']}")
            for ev in events_resp["events"][:3]:
                snap = ev.get("snapshot_path")
                if snap:
                    snap_resp = await client.get(f"{BASE_HTTP}{snap}")
                    assert snap_resp.status_code == 200 and snap_resp.content.startswith(b"\xff\xd8"), (
                        f"Snapshot fetch failed for {snap}: {snap_resp.status_code}"
                    )
                    print(f"[Smoke] Snapshot verified at {snap} ({len(snap_resp.content)} bytes)")
                    break

            assert len(telemetry_msgs) >= 3, f"Expected >= 3 WS telemetry msgs, got {len(telemetry_msgs)}"
            print(f"[Smoke] WebSocket verified: telemetry_msgs={len(telemetry_msgs)}, alert_msgs={len(alert_msgs)}")

            stop_resp = await client.post(f"{BASE_HTTP}/api/v1/cameras/cam_platform_1/stop")
            assert stop_resp.status_code == 200
            print("[Smoke] Camera stopped cleanly. ALL STAGE 3 SMOKE CHECKS PASSED.")
    finally:
        ws_stop.set()
        if ws_task is not None:
            ws_task.cancel()
            await asyncio.gather(ws_task, return_exceptions=True)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    asyncio.run(main_async())
