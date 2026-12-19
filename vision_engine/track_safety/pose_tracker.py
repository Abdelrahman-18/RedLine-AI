"""YOLO26m-Pose FP16 + fixed-CCTV tracker wrapper extracting tracked 17-pt COCO skeletons."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT

from vision_engine.track_safety.schemas import PoseDetection, PoseTrackerConfig

logger = logging.getLogger("redline.pose_tracker")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_NO_REID_SUFFIXES = frozenset({".engine", ".onnx", ".openvino", ".tflite"})


def _resolve_repo_path(raw: str) -> str:
    p = Path(raw)
    if p.is_absolute() or p.exists():
        return str(p)
    repo_p = REPO_ROOT / p
    return str(repo_p) if repo_p.exists() else str(raw)


class PoseTracker:
    """Runs Ultralytics pose estimation + fixed-CCTV tracking on CUDA FP16 or TensorRT."""

    def __init__(self, config: PoseTrackerConfig) -> None:
        self.config = config
        env_model = os.getenv("REDLINE_POSE_MODEL", "").strip()
        chosen_raw = env_model or config.model_path
        chosen_path = Path(_resolve_repo_path(chosen_raw))

        if not chosen_path.exists() and not env_model and config.fallback_model_path:
            fb_path = Path(_resolve_repo_path(config.fallback_model_path))
            if fb_path.exists():
                logger.warning(
                    "Pose model %s not found; falling back to %s.",
                    chosen_path,
                    fb_path,
                )
                chosen_path = fb_path

        self.resolved_model_path = str(chosen_path)
        self._is_engine = chosen_path.suffix.lower() == ".engine"
        self._needs_fallback_tracker = chosen_path.suffix.lower() in _NO_REID_SUFFIXES

        primary_tracker = _resolve_repo_path(config.tracker)
        fallback_tracker = _resolve_repo_path(config.fallback_tracker)
        if self._needs_fallback_tracker:
            logger.info(
                "Exported pose backend (%s) lacks native ReID features; using fallback tracker %s.",
                chosen_path.suffix,
                fallback_tracker,
            )
            self.active_tracker = fallback_tracker
        else:
            self.active_tracker = primary_tracker
        self._fallback_tracker = fallback_tracker
        self._tracker_fallback_attempted = self._needs_fallback_tracker

        self.model = YOLO(self.resolved_model_path)

        cuda_ok = torch.cuda.is_available() and str(config.device).lower() != "cpu"
        self._use_half = bool(config.half and cuda_ok)
        self._supports_quantize = "quantize" in DEFAULT_CFG_DICT

        self.frame_count: int = 0
        self.total_infer_ms: float = 0.0
        self.inference_times_ms: list[float] = []

    @property
    def mean_latency_ms(self) -> float:
        return self.total_infer_ms / self.frame_count if self.frame_count > 0 else 0.0

    @property
    def p95_latency_ms(self) -> float:
        return float(np.percentile(self.inference_times_ms, 95)) if self.inference_times_ms else 0.0

    @property
    def avg_fps(self) -> float:
        return (self.frame_count * 1000.0) / self.total_infer_ms if self.total_infer_ms > 0.0 else 0.0

    def reset_tracker(self) -> None:
        """Reset Ultralytics tracker state and timing metrics between independent videos."""
        self.model.predictor = None
        self.frame_count = 0
        self.total_infer_ms = 0.0
        self.inference_times_ms.clear()

    def _build_track_kwargs(self, tracker_cfg: str) -> dict[str, object]:
        track_kwargs: dict[str, object] = {
            "persist": True,  # Always persist multi-person IDs across frames
            "tracker": tracker_cfg,
            "classes": [0],  # person class only
            "conf": self.config.conf,
            "iou": self.config.iou,
            "imgsz": self.config.imgsz,
            "device": self.config.device,
            "verbose": False,
        }
        if not self._is_engine:
            if self._supports_quantize:
                if self._use_half:
                    track_kwargs["quantize"] = 16
            else:
                track_kwargs["half"] = self._use_half
        return track_kwargs

    def track_frame(self, frame: np.ndarray) -> tuple[list[PoseDetection], float]:
        """Run pose tracking on a single BGR frame and return (PoseDetection list, ms)."""
        t0 = time.perf_counter()
        try:
            results = self.model.track(frame, **self._build_track_kwargs(self.active_tracker))
        except Exception as exc:
            if self._tracker_fallback_attempted:
                raise
            logger.warning(
                "Tracker '%s' failed (%s); switching to BoT-SORT fallback '%s'.",
                self.active_tracker,
                exc,
                self._fallback_tracker,
            )
            self._tracker_fallback_attempted = True
            self.active_tracker = self._fallback_tracker
            self.model.predictor = None
            results = self.model.track(frame, **self._build_track_kwargs(self.active_tracker))

        infer_ms = (time.perf_counter() - t0) * 1000.0
        self.frame_count += 1
        self.total_infer_ms += infer_ms
        self.inference_times_ms.append(infer_ms)

        detections: list[PoseDetection] = []
        if not results:
            return detections, infer_ms

        boxes = results[0].boxes
        kpts = results[0].keypoints
        if boxes is None or kpts is None or len(boxes) == 0 or boxes.id is None:
            return detections, infer_ms

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy().astype(float)
        track_ids = boxes.id.cpu().numpy().astype(int)
        kpt_data = kpts.data.cpu().numpy()  # (N, 17, 3)

        for box, conf, tid, sk in zip(xyxy, confs, track_ids, kpt_data):
            if sk.shape != (17, 3):
                continue
            kp_tuples = [
                (float(sk[j, 0]), float(sk[j, 1]), float(np.clip(sk[j, 2], 0.0, 1.0)))
                for j in range(17)
            ]
            detections.append(
                PoseDetection(
                    track_id=int(tid),
                    confidence=float(np.clip(conf, 0.0, 1.0)),
                    bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    keypoints=kp_tuples,
                )
            )
        return detections, infer_ms
