"""Stage 1 & 2: YOLO26m (FP16 / TensorRT .engine) + BoT-SORT detection & tracking wrapper."""

from __future__ import annotations

import time
from pathlib import Path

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


class DetectorTracker:
    """Runs Ultralytics detection + BoT-SORT tracking on CUDA FP16 or TensorRT."""

    def __init__(self, detector_cfg: DetectorConfig, tracker_cfg: TrackerConfig) -> None:
        self.detector_cfg = detector_cfg
        self.tracker_cfg = tracker_cfg
        self._is_engine = Path(detector_cfg.model_path).suffix.lower() == ".engine"
        self.model = YOLO(detector_cfg.model_path)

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

    def track_frame(self, frame: np.ndarray) -> tuple[list[Detection], float]:
        """Run detection + tracking on a single BGR frame and return (detections, ms)."""
        t0 = time.perf_counter()
        track_kwargs: dict[str, object] = {
            "persist": self.tracker_cfg.persist,
            "tracker": self.tracker_cfg.config,
            "classes": self.detector_cfg.target_classes,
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

        results = self.model.track(frame, **track_kwargs)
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
