"""Shared lightweight constants and safe GPU probing (zero heavy vision imports)."""

from __future__ import annotations

import importlib.util
from typing import Any

ALERTS_CHANNEL = "transitguard:alerts"
TELEMETRY_CHANNEL = "transitguard:telemetry"
PATH_B_QUEUE_KEY = "transitguard:path_b_queue"


def interlock_key(camera_id: str) -> str:
    return f"transitguard:interlock:{camera_id}"


def is_gpu_vision_available() -> bool:
    """Safely check whether torch (with CUDA), ultralytics, and cv2 are importable."""
    for mod in ("torch", "ultralytics", "cv2"):
        if importlib.util.find_spec(mod) is None:
            return False
    try:
        import torch  # type: ignore[import-not-found]

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def get_gpu_stats() -> dict[str, Any]:
    """Probe GPU 0 memory cleanly without requiring PyTorch or CUDA drivers."""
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
        pass

    if importlib.util.find_spec("torch") is not None:
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                return {
                    "available": True,
                    "name": torch.cuda.get_device_name(0),
                    "vram_used_mb": round(float(torch.cuda.memory_reserved(0)) / (1024.0 * 1024.0), 1),
                    "vram_total_mb": round(float(props.total_memory) / (1024.0 * 1024.0), 1),
                }
        except Exception:
            pass

    return {
        "available": False,
        "name": "CPU / No-GPU",
        "vram_used_mb": 0.0,
        "vram_total_mb": 0.0,
    }
