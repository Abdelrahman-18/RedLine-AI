"""Stage 3 (Optional Hybrid): Dual-rate MOG2 static non-COCO object detector."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from vision_engine.luggage.schemas import PERSON_CLASS_ID, Detection, DualBGConfig


@dataclass
class _StaticBlob:
    blob_id: int
    bbox: tuple[float, float, float, float]
    centroid: tuple[float, float]
    hits: int
    misses: int = 0


def _bbox_intersection_area(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    inter = _bbox_intersection_area(a, b)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _bbox_containment(
    blob_bbox: tuple[float, float, float, float],
    other_bbox: tuple[float, float, float, float],
) -> float:
    """Fraction of blob_bbox area covered by other_bbox."""
    blob_area = max(0.0, blob_bbox[2] - blob_bbox[0]) * max(0.0, blob_bbox[3] - blob_bbox[1])
    if blob_area <= 0.0:
        return 0.0
    return _bbox_intersection_area(blob_bbox, other_bbox) / blob_area


class DualRateBackgroundSubtractor:
    """Compares fast vs. slow MOG2 masks with illumination and person-overlap guards."""

    SYNTHETIC_ID_OFFSET: int = 100_000

    def __init__(self, config: DualBGConfig) -> None:
        self.config = config
        self._kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._next_blob_id = 1
        self._blobs: dict[int, _StaticBlob] = {}
        self._frame_idx = 0
        self._illum_adapt_remaining = 0
        self._fg_fast = self._create_mog2()
        self._fg_slow = self._create_mog2()

    def _create_mog2(self) -> cv2.BackgroundSubtractorMOG2:
        return cv2.createBackgroundSubtractorMOG2(
            history=self.config.history,
            varThreshold=self.config.var_threshold,
            detectShadows=True,
        )

    def reset(self) -> None:
        """Clear MOG2 models, candidate static blobs, and illumination state between videos."""
        self._fg_fast = self._create_mog2()
        self._fg_slow = self._create_mog2()
        self._blobs.clear()
        self._next_blob_id = 1
        self._frame_idx = 0
        self._illum_adapt_remaining = 0

    def _overlaps_person_or_yolo(
        self,
        blob_bbox: tuple[float, float, float, float],
        existing_detections: list[Detection],
    ) -> bool:
        for det in existing_detections:
            if det.class_id == PERSON_CLASS_ID:
                overlap = max(
                    _bbox_iou(blob_bbox, det.bbox),
                    _bbox_containment(blob_bbox, det.bbox),
                )
                if overlap >= self.config.person_overlap_threshold:
                    return True
            elif _bbox_iou(blob_bbox, det.bbox) >= self.config.iou_dedup_threshold:
                return True
        return False

    def update(
        self,
        frame: np.ndarray,
        existing_detections: list[Detection],
    ) -> list[Detection]:
        """Return persistent non-overlapping static unknown-object detections."""
        self._frame_idx += 1

        if self._illum_adapt_remaining > 0:
            self._fg_fast.apply(frame, learningRate=0.25)
            self._fg_slow.apply(frame, learningRate=0.25)
            self._blobs.clear()
            self._illum_adapt_remaining -= 1
            return []

        fast_mask = self._fg_fast.apply(frame, learningRate=self.config.fast_learning_rate)
        fast_fg_ratio = float(np.count_nonzero(fast_mask == 255)) / float(fast_mask.size)
        if self._frame_idx >= 5 and fast_fg_ratio > self.config.illumination_spike_ratio:
            # Global illumination / light-switch spike: suppress blobs and fast-adapt.
            self._fg_slow.apply(frame, learningRate=0.25)
            self._blobs.clear()
            self._illum_adapt_remaining = self.config.illumination_adapt_frames
            return []

        slow_mask = self._fg_slow.apply(frame, learningRate=self.config.slow_learning_rate)

        # Pixels present in slow foreground (255) that fast model already absorbed (!= 255).
        static_fg = np.where((slow_mask == 255) & (fast_mask != 255), 255, 0).astype(np.uint8)
        static_fg = cv2.morphologyEx(static_fg, cv2.MORPH_OPEN, self._kernel_open)
        static_fg = cv2.morphologyEx(static_fg, cv2.MORPH_CLOSE, self._kernel_close)

        contours, _ = cv2.findContours(static_fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates: list[tuple[tuple[float, float, float, float], tuple[float, float]]] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.config.min_area_px or area > self.config.max_area_px:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            bbox = (float(x), float(y), float(x + w), float(y + h))
            centroid = (x + w * 0.5, y + h * 0.5)
            candidates.append((bbox, centroid))

        matched_ids: set[int] = set()
        for bbox, centroid in candidates:
            best_id: int | None = None
            best_dist = 30.0
            for bid, blob in self._blobs.items():
                if bid in matched_ids:
                    continue
                d = math.hypot(centroid[0] - blob.centroid[0], centroid[1] - blob.centroid[1])
                if d < best_dist:
                    best_dist = d
                    best_id = bid

            if best_id is not None:
                blob = self._blobs[best_id]
                blob.bbox = bbox
                blob.centroid = centroid
                blob.hits += 1
                blob.misses = 0
                matched_ids.add(best_id)
            else:
                new_id = self._next_blob_id
                self._next_blob_id += 1
                self._blobs[new_id] = _StaticBlob(
                    blob_id=new_id, bbox=bbox, centroid=centroid, hits=1
                )
                matched_ids.add(new_id)

        expired = []
        for bid, blob in self._blobs.items():
            if bid not in matched_ids:
                blob.misses += 1
                if blob.misses > 10:
                    expired.append(bid)
        for bid in expired:
            del self._blobs[bid]

        synthetic: list[Detection] = []
        for bid, blob in self._blobs.items():
            if blob.hits < self.config.min_static_frames:
                continue
            if self._overlaps_person_or_yolo(blob.bbox, existing_detections):
                continue
            synthetic.append(
                Detection(
                    track_id=self.SYNTHETIC_ID_OFFSET + bid,
                    class_id=28,
                    class_name="unknown_object",
                    confidence=0.55,
                    bbox=blob.bbox,
                    source="dual_bg",
                )
            )
        return synthetic
