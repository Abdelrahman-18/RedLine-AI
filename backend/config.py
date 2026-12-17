"""Configuration loader for TransitGuard AI Stage 3 backend."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env", override=False)


@dataclass(frozen=True)
class Settings:
    repo_root: Path
    database_url: str
    redis_url: str
    mock_mode: bool
    path_b_flush_interval_sec: float
    path_b_batch_size: int
    snapshots_dir: Path
    gemini_api_key: str
    gemini_model: str


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    snapshots_dir = REPO_ROOT / "outputs" / "live_snapshots"
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    mock_raw = os.getenv("MOCK_MODE", "false").strip().lower()
    return Settings(
        repo_root=REPO_ROOT,
        database_url=os.getenv(
            "DATABASE_URL",
            "postgresql://transitguard:transitguard_dev@127.0.0.1:5432/transitguard",
        ),
        redis_url=os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0"),
        mock_mode=mock_raw in {"1", "true", "yes", "on"},
        path_b_flush_interval_sec=float(os.getenv("PATH_B_FLUSH_INTERVAL_SEC", "5.0")),
        path_b_batch_size=int(os.getenv("PATH_B_BATCH_SIZE", "50")),
        snapshots_dir=snapshots_dir,
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip() or "gemini-2.0-flash",
    )
