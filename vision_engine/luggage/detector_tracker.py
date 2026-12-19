"""Stage 1 & 2: YOLO26m (FP16 / TensorRT .engine) + fixed-CCTV ReID tracker wrapper."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT

from vision_engine.luggage.schemas import (
    COCO_CLASS_NAMES,
    Detection,
    DetectorConfig,
    TrackerConfig,
)

logger = logging.getLogger("redline.luggage_detector")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_NO_REID_SUFFIXES = frozenset({".engine", ".onnx", ".openvino", ".tflite"})


def _resolve_repo_path(raw: str, check_weights: bool = False) -> str:
    p = Path(raw)
    if p.is_absolute() or p.exists():
        return str(p)
    repo_p = REPO_ROOT / p
    if repo_p.exists():
        return str(repo_p)
    if check_weights:
        weights_p = REPO_ROOT / "weights" / p.name
        if weights_p.exists():
            return str(weights_p)
    return str(raw)


class DetectorTracker:
    """Runs Ultralytics detection + fixed-CCTV tracking on CUDA FP16 or TensorRT."""

    def __init__(self, detector_cfg: DetectorConfig, tracker_cfg: TrackerConfig) -> None:
        self.detector_cfg = detector_cfg
        self.tracker_cfg = tracker_cfg

        self.resolved_model_path = _resolve_repo_path(detector_cfg.model_path, check_weights=True)
        suffix = Path(self.resolved_model_path).suffix.lower()
        self._is_engine = suffix == ".engine"
        self._needs_fallback_tracker = suffix in _NO_REID_SUFFIXES

        primary_tracker = _resolve_repo_path(tracker_cfg.config)
        fallback_tracker = _resolve_repo_path(tracker_cfg.fallback_config)
        if self._needs_fallback_tracker:
            logger.info(
                "Exported luggage backend (%s) lacks native ReID features; using fallback tracker %s.",
                suffix,
                fallback_tracker,
            )
            self.active_tracker = fallback_tracker
        else:
            self.active_tracker = primary_tracker
        self._fallback_tracker = fallback_tracker
        self._tracker_fallback_attempted = self._needs_fallback_tracker

        self.model = YOLO(self.resolved_model_path)

        # Only enable FP16 when a CUDA device is active.
        cuda_ok = torch.cuda.is_available() and str(detector_cfg.device).lower() != "cpu"
        self._use_half = bool(detector_cfg.half and cuda_ok)
        self._supports_quantize = "quantize" in DEFAULT_CFG_DICT

        self.frame_count: int = 0
        self.total_infer_ms: float = 0.0
        self.inference_times_ms: list[float] = []

    @property
    def mean_latency_ms(self) -> float:
        if self.frame_count == 0:
            return 0.0
        return self.total_infer_ms / self.frame_count

    @property
    def p95_latency_ms(self) -> float:
        if not self.inference_times_ms:
            return 0.0
        return float(np.percentile(self.inference_times_ms, 95))

    @property
    def avg_fps(self) -> float:
        if self.total_infer_ms <= 0.0:
            return 0.0
        return (self.frame_count * 1000.0) / self.total_infer_ms

    def reset_tracker(self) -> None:
        """Reset Ultralytics tracker state and timing stats between independent videos."""
        self.model.predictor = None
        self.frame_count = 0
        self.total_infer_ms = 0.0
        self.inference_times_ms.clear()

    def _build_track_kwargs(
        self,
        tracker_cfg: str,
        classes_override: Optional[list[int]] = None,
    ) -> dict[str, object]:
        classes = (
            list(classes_override)
            if classes_override is not None
            else list(self.detector_cfg.target_classes)
        )
        track_kwargs: dict[str, object] = {
            "persist": self.tracker_cfg.persist,
            "tracker": tracker_cfg,
            "classes": classes,
            "conf": self.detector_cfg.conf,
            "iou": self.detector_cfg.iou,
            "imgsz": self.detector_cfg.imgsz,
            "device": self.detector_cfg.device,
            "verbose": False,
        }
        if not self._is_engine:
            if self._supports_quantize:
                if self._use_half:
                    track_kwargs["quantize"] = 16
            else:
                track_kwargs["half"] = self._use_half
        return track_kwargs

    def track_frame(
        self,
        frame: np.ndarray,
        classes_override: Optional[list[int]] = None,
    ) -> tuple[list[Detection], float]:
        """Run detection + tracking on a single BGR frame and return (detections, ms)."""
        t0 = time.perf_counter()
        try:
            results = self.model.track(
                frame,
                **self._build_track_kwargs(self.active_tracker, classes_override=classes_override),
            )
        except Exception as exc:
            if self._tracker_fallback_attempted:
                raise
            logger.warning(
                "Luggage tracker '%s' failed (%s); switching to BoT-SORT fallback '%s'.",
                self.active_tracker,
                exc,
                self._fallback_tracker,
            )
            self._tracker_fallback_attempted = True
            self.active_tracker = self._fallback_tracker
            self.model.predictor = None
            results = self.model.track(
                frame,
                **self._build_track_kwargs(self.active_tracker, classes_override=classes_override),
            )

        infer_ms = (time.perf_counter() - t0) * 1000.0

        self.frame_count += 1
        self.total_infer_ms += infer_ms
        self.inference_times_ms.append(infer_ms)

        detections: list[Detection] = []
        if not results:
            return detections, infer_ms

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0 or boxes.id is None:
            return detections, infer_ms

        xyxy = boxes.xyxy.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy().astype(float)
        track_ids = boxes.id.cpu().numpy().astype(int)

        for box, cls_id, conf, tid in zip(xyxy, cls_ids, confs, track_ids):
            detections.append(
                Detection(
                    track_id=int(tid),
                    class_id=int(cls_id),
                    class_name=COCO_CLASS_NAMES.get(int(cls_id), f"class_{int(cls_id)}"),
                    confidence=float(np.clip(conf, 0.0, 1.0)),
                    bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    source="yolo",
                )
            )
        return detections, infer_ms
