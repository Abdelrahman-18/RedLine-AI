"""YOLO26n-Pose FP16 + BoT-SORT wrapper extracting tracked 17-point COCO skeletons."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT

from vision_engine.track_safety.schemas import PoseDetection, PoseTrackerConfig


class PoseTracker:
    """Runs Ultralytics pose estimation + BoT-SORT tracking on CUDA FP16 or TensorRT."""

    def __init__(self, config: PoseTrackerConfig) -> None:
        self.config = config
        self._is_engine = Path(config.model_path).suffix.lower() == ".engine"
        self.model = YOLO(config.model_path)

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

    def track_frame(self, frame: np.ndarray) -> tuple[list[PoseDetection], float]:
        """Run pose tracking on a single BGR frame and return (PoseDetection list, ms)."""
        t0 = time.perf_counter()
        track_kwargs: dict[str, object] = {
            "persist": self.config.persist,
            "tracker": self.config.tracker,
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

        results = self.model.track(frame, **track_kwargs)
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
