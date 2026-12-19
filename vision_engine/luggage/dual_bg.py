"""Stage 3 (Optional Hybrid): Hardened Dual-rate MOG2 static object detector & floor-patch verifier."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from vision_engine.luggage.roi import LuggageROIManager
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


class FloorPatchVerifier:
    """Lightweight masked EMA background reference for floor-patch pickup verification."""

    def __init__(self, target_width: int = 320, alpha: float = 0.015, warmup_frames: int = 10) -> None:
        self.target_width = max(64, int(target_width))
        self.alpha = float(alpha)
        self.warmup_frames = max(1, int(warmup_frames))
        self._bg_small: Optional[np.ndarray] = None
        self._frame_count: int = 0
        self._scale_x: float = 1.0
        self._scale_y: float = 1.0

    @property
    def is_warm(self) -> bool:
        return self._bg_small is not None and self._frame_count >= self.warmup_frames

    def reset(self) -> None:
        self._bg_small = None
        self._frame_count = 0

    def update(self, frame: np.ndarray, active_detections: list[Detection]) -> None:
        """Update clean background reference strictly outside active person & bag bboxes."""
        h, w = frame.shape[:2]
        if w <= 0 or h <= 0:
            return
        if w > self.target_width:
            new_w = self.target_width
            new_h = max(32, int(round(h * (new_w / float(w)))))
            small = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            new_w, new_h = w, h
            small = frame
        self._scale_x = new_w / float(w)
        self._scale_y = new_h / float(h)

        small_f = small.astype(np.float32)
        if self._bg_small is None or self._bg_small.shape != small_f.shape:
            self._bg_small = small_f.copy()
            self._frame_count = 1
            return

        # Mask out active detections so foreground objects never pollute the empty floor reference.
        update_mask = np.full((new_h, new_w), 255, dtype=np.uint8)
        for det in active_detections:
            x1 = max(0, int(math.floor(det.bbox[0] * self._scale_x)) - 2)
            y1 = max(0, int(math.floor(det.bbox[1] * self._scale_y)) - 2)
            x2 = min(new_w, int(math.ceil(det.bbox[2] * self._scale_x)) + 2)
            y2 = min(new_h, int(math.ceil(det.bbox[3] * self._scale_y)) + 2)
            if x2 > x1 and y2 > y1:
                update_mask[y1:y2, x1:x2] = 0

        # Fast-adapt during initial warmup or global lighting shifts.
        diff_global = float(np.mean(np.abs(small_f - self._bg_small))) / 255.0
        if diff_global > 0.25 and self._frame_count >= 5:
            cv2.accumulateWeighted(small_f, self._bg_small, 0.25)
        else:
            eff_alpha = 0.20 if self._frame_count < self.warmup_frames else self.alpha
            cv2.accumulateWeighted(small_f, self._bg_small, eff_alpha, mask=update_mask)
        self._frame_count += 1

    def patch_diff_score(
        self,
        frame: np.ndarray,
        bbox: tuple[float, float, float, float],
        bg_image: Optional[np.ndarray] = None,
    ) -> Optional[float]:
        """Return normalized [0..1] mean absolute pixel difference between frame & clean floor."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        if bw < 4.0 or bh < 4.0:
            return None

        # Inset 10% on each side to focus on the bag footprint rather than noisy border pixels.
        ix1 = max(0, int(round(x1 + 0.10 * bw)))
        iy1 = max(0, int(round(y1 + 0.10 * bh)))
        ix2 = min(w, int(round(x2 - 0.10 * bw)))
        iy2 = min(h, int(round(y2 - 0.10 * bh)))
        if ix2 <= ix1 or iy2 <= iy1:
            return None

        if bg_image is not None and bg_image.shape[:2] == frame.shape[:2]:
            curr_patch = frame[iy1:iy2, ix1:ix2].astype(np.float32)
            bg_patch = bg_image[iy1:iy2, ix1:ix2].astype(np.float32)
            return float(np.mean(np.abs(curr_patch - bg_patch)) / 255.0)

        if not self.is_warm or self._bg_small is None:
            return None

        bh_s, bw_s = self._bg_small.shape[:2]
        sx1 = max(0, int(round(ix1 * self._scale_x)))
        sy1 = max(0, int(round(iy1 * self._scale_y)))
        sx2 = min(bw_s, max(sx1 + 1, int(round(ix2 * self._scale_x))))
        sy2 = min(bh_s, max(sy1 + 1, int(round(iy2 * self._scale_y))))
        if sx2 <= sx1 or sy2 <= sy1:
            return None

        curr_crop = frame[iy1:iy2, ix1:ix2]
        curr_small = cv2.resize(
            curr_crop, (sx2 - sx1, sy2 - sy1), interpolation=cv2.INTER_AREA
        ).astype(np.float32)
        bg_patch = self._bg_small[sy1:sy2, sx1:sx2]
        return float(np.mean(np.abs(curr_small - bg_patch)) / 255.0)


class DualRateBackgroundSubtractor:
    """Dual-rate MOG2 with frozen static masks, shadow filtering, ROI masking & occlusion survival."""

    SYNTHETIC_ID_OFFSET: int = 100_000

    def __init__(
        self,
        config: DualBGConfig,
        roi_manager: Optional[LuggageROIManager] = None,
    ) -> None:
        self.config = config
        self.roi_manager = roi_manager or LuggageROIManager(
            monitored_polygon=config.monitored_roi_polygon,
            exclusion_polygons=config.exclusion_polygons,
            ref_size=config.roi_ref_size,
        )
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

    def get_background_image(self) -> Optional[np.ndarray]:
        """Return the slow background reference image for shadow & floor-patch verification."""
        bg_img = self._fg_slow.getBackgroundImage()
        if bg_img is not None and bg_img.size > 0:
            return bg_img
        return None

    def _overlaps_person(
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
        return False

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

    def _is_shadow_or_removed_ghost(
        self,
        frame: np.ndarray,
        bg_img: Optional[np.ndarray],
        bbox: tuple[float, float, float, float],
    ) -> bool:
        """Reject soft cast shadows AND removed-object ghosts (empty floor after Frame-0 departure)."""
        if (
            not (self.config.shadow_filter_enabled or self.config.ghost_filter_enabled)
            or bg_img is None
            or bg_img.shape[:2] != frame.shape[:2]
        ):
            return False

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = map(int, bbox)
        ix1, iy1 = max(0, x1), max(0, y1)
        ix2, iy2 = min(w, x2), min(h, y2)
        if ix2 - ix1 < 4 or iy2 - iy1 < 4:
            return False

        # Compute Sobel gradient magnitude on a 4px padded patch (captures sharp object boundaries).
        pad = 4
        px1, py1 = max(0, x1 - pad), max(0, y1 - pad)
        px2, py2 = min(w, x2 + pad), min(h, y2 + pad)
        curr_gray = cv2.cvtColor(frame[py1:py2, px1:px2], cv2.COLOR_BGR2GRAY)
        bg_gray = cv2.cvtColor(bg_img[py1:py2, px1:px2], cv2.COLOR_BGR2GRAY)

        gx_c = cv2.Sobel(curr_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy_c = cv2.Sobel(curr_gray, cv2.CV_32F, 0, 1, ksize=3)
        mag_c = cv2.magnitude(gx_c, gy_c)

        gx_b = cv2.Sobel(bg_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy_b = cv2.Sobel(bg_gray, cv2.CV_32F, 0, 1, ksize=3)
        mag_b = cv2.magnitude(gx_b, gy_b)

        # 1. Removed-object ghost check: if a Frame-0 person/vehicle left, background had strong
        # object edges while the current empty floor has noticeably lower gradient energy.
        if self.config.ghost_filter_enabled:
            mean_mag_c = float(np.mean(mag_c))
            mean_mag_b = float(np.mean(mag_b))
            if mean_mag_b > 12.0 and mean_mag_c < (self.config.ghost_min_curr_edge_ratio * mean_mag_b):
                return True

        # 2. Soft cast-shadow check: moderate darkening + minimal chroma shift + soft edges.
        if self.config.shadow_filter_enabled:
            curr_in = frame[iy1:iy2, ix1:ix2]
            bg_in = bg_img[iy1:iy2, ix1:ix2]

            curr_lab = cv2.cvtColor(curr_in, cv2.COLOR_BGR2LAB).astype(np.float32)
            bg_lab = cv2.cvtColor(bg_in, cv2.COLOR_BGR2LAB).astype(np.float32)

            mean_l_curr = float(np.mean(curr_lab[:, :, 0]))
            mean_l_bg = float(np.mean(bg_lab[:, :, 0]))
            if mean_l_bg >= 10.0:
                l_ratio = mean_l_curr / mean_l_bg
                if 0.35 <= l_ratio <= 0.96:
                    ab_diff = np.sqrt(
                        (curr_lab[:, :, 1] - bg_lab[:, :, 1]) ** 2
                        + (curr_lab[:, :, 2] - bg_lab[:, :, 2]) ** 2
                    )
                    if float(np.mean(ab_diff)) < self.config.shadow_min_chroma_diff:
                        edge_diff = np.abs(mag_c - mag_b)
                        new_edge_ratio = float(np.mean(edge_diff > 40.0))
                        p97_edge = float(np.percentile(edge_diff, 97))
                        if new_edge_ratio < self.config.shadow_min_edge_ratio and p97_edge < 55.0:
                            return True
        return False

    def update(
        self,
        frame: np.ndarray,
        existing_detections: list[Detection],
    ) -> list[Detection]:
        """Return persistent non-overlapping static unknown-object detections."""
        self._frame_idx += 1
        h, w = frame.shape[:2]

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

        # Freeze _fg_slow inside confirmed static blob regions (capped to prevent scene lockup).
        confirmed_blobs = sorted(
            (
                b
                for b in self._blobs.values()
                if b.hits >= self.config.min_static_frames
                and b.misses == 0
                and not self._overlaps_person(b.bbox, existing_detections)
            ),
            key=lambda b: b.hits,
            reverse=True,
        )[: self.config.max_frozen_blobs]
        bg_img: Optional[np.ndarray] = None
        if self.config.freeze_confirmed_static_masks and confirmed_blobs:
            # Step 1: Evaluate foreground against frozen slow Gaussians (zero adaptation).
            slow_mask = self._fg_slow.apply(frame, learningRate=0.0)
            # Step 2: Adapt _fg_slow outside confirmed static bboxes every 4th frame at 4x rate.
            if (self._frame_idx % 4) == 0:
                bg_img = self.get_background_image()
                if bg_img is not None and bg_img.shape == frame.shape:
                    slow_update_frame = frame.copy()
                    for b in confirmed_blobs:
                        fx1 = max(0, int(b.bbox[0]) - 6)
                        fy1 = max(0, int(b.bbox[1]) - 6)
                        fx2 = min(w, int(b.bbox[2]) + 6)
                        fy2 = min(h, int(b.bbox[3]) + 6)
                        if fx2 > fx1 and fy2 > fy1:
                            slow_update_frame[fy1:fy2, fx1:fx2] = bg_img[fy1:fy2, fx1:fx2]
                    self._fg_slow.apply(
                        slow_update_frame,
                        learningRate=min(1.0, self.config.slow_learning_rate * 4.0),
                    )
        else:
            slow_mask = self._fg_slow.apply(frame, learningRate=self.config.slow_learning_rate)

        # Pixels present in slow foreground (255) that fast model already absorbed (!= 255).
        static_fg = np.where((slow_mask == 255) & (fast_mask != 255), 255, 0).astype(np.uint8)

        # Restrict to monitored ROI and exclude tracks/benches/escalators when configured.
        roi_mask = self.roi_manager.get_valid_mask((h, w))
        if roi_mask is not None:
            static_fg = cv2.bitwise_and(static_fg, roi_mask)

        static_fg = cv2.morphologyEx(static_fg, cv2.MORPH_OPEN, self._kernel_open)
        static_fg = cv2.morphologyEx(static_fg, cv2.MORPH_CLOSE, self._kernel_close)

        contours, _ = cv2.findContours(static_fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if (
            contours
            and (self.config.shadow_filter_enabled or self.config.ghost_filter_enabled)
            and bg_img is None
        ):
            bg_img = self.get_background_image()
        max_allowed_area = min(
            float(self.config.max_area_px), float(h * w) * self.config.max_area_ratio
        )
        candidates: list[tuple[tuple[float, float, float, float], tuple[float, float]]] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.config.min_area_px or area > max_allowed_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw <= 0 or bh <= 0:
                continue
            if float(bw * bh) > max_allowed_area * 1.4:
                continue
            aspect = float(bw) / float(bh)
            if aspect > 4.0 or aspect < 0.25:
                continue
            bbox = (float(x), float(y), float(x + bw), float(y + bh))
            centroid = (x + bw * 0.5, y + bh * 0.5)
            # Exclude burned-in OSD timestamp/fps blobs inside the top/bottom border strip.
            if self.config.osd_border_margin_frac > 0.0:
                margin_y = float(h) * self.config.osd_border_margin_frac
                if (
                    centroid[1] < margin_y
                    or centroid[1] > (h - margin_y)
                    or (y + bh) <= margin_y
                    or y >= (h - margin_y)
                ):
                    continue
            if self._is_shadow_or_removed_ghost(frame, bg_img, bbox):
                continue
            candidates.append((bbox, centroid))

        matched_ids: set[int] = set()
        for bbox, centroid in candidates:
            best_id: int | None = None
            best_dist = 35.0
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
                # If a commuter is standing directly over a confirmed static blob, pause miss decay.
                if (
                    blob.hits >= self.config.min_static_frames
                    and self._overlaps_person(blob.bbox, existing_detections)
                ):
                    continue
                blob.misses += 1
                max_miss = (
                    self.config.max_miss_frames
                    if blob.hits >= self.config.min_static_frames
                    else min(15, self.config.max_miss_frames)
                )
                if blob.misses > max_miss:
                    expired.append(bid)
        for bid in expired:
            del self._blobs[bid]

        synthetic: list[Detection] = []
        for bid, blob in self._blobs.items():
            if blob.hits < self.config.min_static_frames:
                continue
            if blob.misses > 0:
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
