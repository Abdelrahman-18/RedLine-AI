"""Path B Async Persistence Worker draining Redis queue into TimescaleDB every 5 seconds."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

import redis

from backend.config import Settings, get_settings
from backend.constants import PATH_B_QUEUE_KEY
from backend.db import batch_insert_path_b

logger = logging.getLogger("transitguard.path_b")


class PathBWorker:
    """Flushes Path A safety events, interlock logs, and 1 Hz telemetry into TimescaleDB."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._stop_event = asyncio.Event()
        self._redis = redis.Redis.from_url(self.settings.redis_url, decode_responses=True)
        self.total_flushed_events: int = 0
        self.total_flushed_interlocks: int = 0
        self.total_flushed_telemetry: int = 0

    def _flush_sync(self) -> dict[str, int]:
        raw_items = self._redis.lpop(PATH_B_QUEUE_KEY, count=self.settings.path_b_batch_size)
        if not raw_items:
            return {"events": 0, "interlocks": 0, "telemetry": 0}

        if isinstance(raw_items, str):
            raw_items = [raw_items]

        events: list[dict[str, Any]] = []
        interlocks: list[dict[str, Any]] = []
        telemetry: list[dict[str, Any]] = []
        for raw in raw_items:
            try:
                item = json.loads(raw)
            except json.JSONDecodeError:
                logger.warning("Skipping malformed JSON item in %s", PATH_B_QUEUE_KEY)
                continue
            kind = item.get("kind")
            payload = item.get("payload")
            if not isinstance(payload, dict):
                continue
            if kind == "safety_event":
                events.append(payload)
            elif kind == "interlock_log":
                interlocks.append(payload)
            elif kind == "telemetry":
                telemetry.append(payload)

        try:
            ev_n, il_n, tel_n = batch_insert_path_b(
                self.settings.database_url,
                events,
                interlocks,
                telemetry,
            )
            self.total_flushed_events += ev_n
            self.total_flushed_interlocks += il_n
            self.total_flushed_telemetry += tel_n
            return {"events": ev_n, "interlocks": il_n, "telemetry": tel_n}
        except Exception as exc:
            logger.error("Path B TimescaleDB batch insert failed; requeuing %d items: %s", len(raw_items), exc)
            try:
                self._redis.lpush(PATH_B_QUEUE_KEY, *reversed(raw_items))
            except Exception as req_exc:
                logger.error("Failed to requeue Path B items to Redis: %s", req_exc)
            return {"events": 0, "interlocks": 0, "telemetry": 0}

    async def flush_once(self) -> dict[str, int]:
        """Drain up to `path_b_batch_size` records and batch-insert into TimescaleDB."""
        return await asyncio.to_thread(self._flush_sync)

    async def run(self) -> None:
        """Continuously flush every `path_b_flush_interval_sec` or when queue >= batch size."""
        last_flush = time.monotonic()
        logger.info(
            "Path B worker started (interval=%.1fs, batch_size=%d)",
            self.settings.path_b_flush_interval_sec,
            self.settings.path_b_batch_size,
        )
        try:
            while not self._stop_event.is_set():
                try:
                    qlen = int(await asyncio.to_thread(self._redis.llen, PATH_B_QUEUE_KEY))
                except Exception as exc:
                    logger.warning("Path B Redis LLEN failed: %s", exc)
                    qlen = 0

                now = time.monotonic()
                if qlen >= self.settings.path_b_batch_size or (
                    qlen > 0 and (now - last_flush) >= self.settings.path_b_flush_interval_sec
                ):
                    await self.flush_once()
                    last_flush = time.monotonic()

                await asyncio.sleep(0.25)
        except asyncio.CancelledError:
            pass
        finally:
            try:
                await self.flush_once()
            except Exception:
                pass
            await self.close()

    async def stop(self) -> None:
        self._stop_event.set()

    async def close(self) -> None:
        try:
            self._redis.close()
        except Exception:
            pass


async def _main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
    worker = PathBWorker(get_settings())
    await worker.run()


if __name__ == "__main__":
    asyncio.run(_main())
