"""Ground-plane distance estimation via homography, online perspective px_per_m(y), or pixel scale."""

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
from typing import Literal, Optional, Sequence

import cv2
import numpy as np

from vision_engine.luggage.schemas import PERSON_CLASS_ID, Detection, DistanceConfig


class DistanceEstimator:
    """Computes real-world ground-plane distances in meters between image points."""

    def __init__(
        self,
        homography_matrix: Optional[np.ndarray] = None,
        pixels_per_meter: float = 45.0,
        scale_mode: Literal["fixed", "person_height", "perspective"] = "fixed",
        person_height_m: float = 1.70,
        perspective_min_samples: int = 8,
        perspective_max_samples: int = 300,
        perspective_min_ppm: float = 10.0,
        perspective_max_ppm: float = 350.0,
    ) -> None:
        if pixels_per_meter <= 0:
            raise ValueError(f"pixels_per_meter must be > 0, got {pixels_per_meter}")
        if person_height_m <= 0:
            raise ValueError(f"person_height_m must be > 0, got {person_height_m}")
        if scale_mode not in {"fixed", "person_height", "perspective"}:
            raise ValueError(f"Unsupported scale_mode: {scale_mode}")
        self.pixels_per_meter = float(pixels_per_meter)
        self.scale_mode = scale_mode
        self.person_height_m = float(person_height_m)
        self.perspective_min_samples = max(2, int(perspective_min_samples))
        self.perspective_max_samples = max(10, int(perspective_max_samples))
        self.perspective_min_ppm = float(perspective_min_ppm)
        self.perspective_max_ppm = float(perspective_max_ppm)

        self._homography: Optional[np.ndarray] = None
        if homography_matrix is not None:
            mat = np.asarray(homography_matrix, dtype=np.float64)
            if mat.shape != (3, 3):
                raise ValueError(f"homography_matrix must have shape (3, 3), got {mat.shape}")
            self._homography = mat

        # Rolling (foot_y_px, local_ppm) observations for online perspective curve ppm(y)
        self._persp_samples: deque[tuple[float, float]] = deque(maxlen=self.perspective_max_samples)
        self._persp_slope: Optional[float] = None
        self._persp_intercept: Optional[float] = None
        self._persp_median_ppm: Optional[float] = None
        self._samples_since_fit: int = 0

    @property
    def uses_homography(self) -> bool:
        """Return True when a 3x3 homography calibration matrix is active."""
        return self._homography is not None

    @property
    def has_perspective_curve(self) -> bool:
        """Return True when the linear perspective depth curve px_per_m(y) is fitted."""
        return self._persp_slope is not None and self._persp_intercept is not None

    def reset_calibration(self) -> None:
        """Clear online perspective samples between independent video sequences."""
        self._persp_samples.clear()
        self._persp_slope = None
        self._persp_intercept = None
        self._persp_median_ppm = None
        self._samples_since_fit = 0

    @classmethod
    def from_config(cls, config: DistanceConfig) -> "DistanceEstimator":
        """Instantiate from DistanceConfig, loading homography JSON if configured."""
        homography: Optional[np.ndarray] = None
        if config.homography_path:
            homography = cls.load_homography_json(config.homography_path)
        return cls(
            homography_matrix=homography,
            pixels_per_meter=config.pixels_per_meter,
            scale_mode=config.scale_mode,
            person_height_m=config.person_height_m,
            perspective_min_samples=config.perspective_min_samples,
            perspective_max_samples=config.perspective_max_samples,
            perspective_min_ppm=config.perspective_min_ppm,
            perspective_max_ppm=config.perspective_max_ppm,
        )

    @staticmethod
    def load_homography_json(path: str | Path) -> np.ndarray:
        """Load a 3x3 homography matrix from a camera calibration JSON file."""
        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        if "matrix" in data:
            return np.asarray(data["matrix"], dtype=np.float64)
        if "image_points" in data and "world_points_m" in data:
            return DistanceEstimator.compute_homography(
                data["image_points"], data["world_points_m"]
            )
        raise ValueError(
            f"Homography JSON {path} must define 'matrix' or ('image_points' and 'world_points_m')."
        )

    @staticmethod
    def compute_homography(
        image_points: Sequence[Sequence[float]],
        world_points_m: Sequence[Sequence[float]],
    ) -> np.ndarray:
        """Compute a 3x3 pixel-to-meter homography from >=4 ground-plane point pairs."""
        src = np.asarray(image_points, dtype=np.float32)
        dst = np.asarray(world_points_m, dtype=np.float32)
        if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or len(src) < 4:
            raise ValueError("Need at least 4 matching 2D (x, y) point pairs for homography.")
        if len(src) == 4:
            return cv2.getPerspectiveTransform(src, dst).astype(np.float64)
        matrix, _ = cv2.findHomography(src, dst, method=cv2.RANSAC)
        if matrix is None:
            raise ValueError("cv2.findHomography failed to solve perspective matrix.")
        return matrix.astype(np.float64)

    @staticmethod
    def save_homography_json(
        path: str | Path,
        camera_id: str,
        matrix: np.ndarray,
        image_points: Optional[Sequence[Sequence[float]]] = None,
        world_points_m: Optional[Sequence[Sequence[float]]] = None,
    ) -> None:
        """Persist a camera homography matrix to disk."""
        payload: dict[str, object] = {
            "camera_id": camera_id,
            "matrix": np.asarray(matrix, dtype=np.float64).tolist(),
        }
        if image_points is not None:
            payload["image_points"] = [list(map(float, p)) for p in image_points]
        if world_points_m is not None:
            payload["world_points_m"] = [list(map(float, p)) for p in world_points_m]
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def observe_persons(self, persons: Sequence[Detection]) -> None:
        """Update online perspective depth curve px_per_m(y) from upright person bboxes."""
        if self._homography is not None or self.scale_mode != "perspective":
            return

        added = 0
        for det in persons:
            if det.class_id != PERSON_CLASS_ID:
                continue
            x1, y1, x2, y2 = det.bbox
            w = max(0.0, float(x2 - x1))
            h = max(0.0, float(y2 - y1))
            # Filter out tiny detections and crouched/lying postures so standing height stays clean.
            if h < 18.0 or w <= 1.0 or (w / h) > 0.85:
                continue
            local_ppm = h / self.person_height_m
            local_ppm = float(
                np.clip(local_ppm, self.perspective_min_ppm, self.perspective_max_ppm)
            )
            foot_y = float(det.foot_ground_point()[1])
            self._persp_samples.append((foot_y, local_ppm))
            added += 1

        if added == 0:
            return
        self._samples_since_fit += added
        if len(self._persp_samples) >= self.perspective_min_samples and (
            self._persp_median_ppm is None or self._samples_since_fit >= 4
        ):
            self._fit_perspective_curve()
            self._samples_since_fit = 0
        elif self._persp_samples:
            ppms = [p for _, p in self._persp_samples]
            self._persp_median_ppm = float(np.median(ppms))

    def _fit_perspective_curve(self) -> None:
        arr = np.asarray(self._persp_samples, dtype=np.float64)
        ys = arr[:, 0]
        ppms = arr[:, 1]
        self._persp_median_ppm = float(np.median(ppms))

        # Need meaningful vertical depth spread across the camera plane to fit slope reliably.
        if float(np.std(ys)) < 15.0:
            self._persp_slope = None
            self._persp_intercept = None
            return

        # Two-pass robust (MAD-trimmed) linear fit: ppm(y) = slope * y + intercept
        slope, intercept = np.polyfit(ys, ppms, 1)
        preds = slope * ys + intercept
        resid = np.abs(ppms - preds)
        mad = float(np.median(resid))
        if mad > 1e-6:
            inliers = resid <= max(2.5 * mad, 4.0)
            if int(np.count_nonzero(inliers)) >= self.perspective_min_samples:
                ys_in = ys[inliers]
                ppms_in = ppms[inliers]
                if float(np.std(ys_in)) >= 12.0:
                    slope, intercept = np.polyfit(ys_in, ppms_in, 1)

        # In fixed overhead CCTV, larger y (closer to bottom of frame) is closer -> slope >= 0.
        if slope < 0.0:
            self._persp_slope = 0.0
            self._persp_intercept = float(np.median(ppms))
        else:
            self._persp_slope = float(slope)
            self._persp_intercept = float(intercept)

    def estimate_ppm(
        self,
        y_px: float,
        reference_person_bbox: Optional[tuple[float, float, float, float]] = None,
    ) -> float:
        """Return effective local pixels-per-meter at image row y_px."""
        if self.scale_mode == "fixed":
            return self.pixels_per_meter

        if self.scale_mode == "person_height":
            if reference_person_bbox is not None:
                person_h_px = max(
                    0.0, float(reference_person_bbox[3]) - float(reference_person_bbox[1])
                )
                if person_h_px > 1.0:
                    return person_h_px / self.person_height_m
            return self.pixels_per_meter

        # scale_mode == "perspective"
        if self._persp_slope is not None and self._persp_intercept is not None:
            curve_ppm = self._persp_slope * float(y_px) + self._persp_intercept
            return float(np.clip(curve_ppm, self.perspective_min_ppm, self.perspective_max_ppm))

        if reference_person_bbox is not None:
            person_h_px = max(
                0.0, float(reference_person_bbox[3]) - float(reference_person_bbox[1])
            )
            if person_h_px > 1.0:
                return float(
                    np.clip(
                        person_h_px / self.person_height_m,
                        self.perspective_min_ppm,
                        self.perspective_max_ppm,
                    )
                )

        if self._persp_median_ppm is not None:
            return self._persp_median_ppm

        return self.pixels_per_meter

    def pixel_to_world(self, point_px: tuple[float, float]) -> tuple[float, float]:
        """Project a pixel (x, y) point onto the ground plane in meters."""
        x, y = float(point_px[0]), float(point_px[1])
        if self._homography is None:
            ppm = self.estimate_ppm(y)
            return (x / ppm, y / ppm)
        pts = np.array([[[x, y]]], dtype=np.float64)
        warped = cv2.perspectiveTransform(pts, self._homography)
        return (float(warped[0, 0, 0]), float(warped[0, 0, 1]))

    def distance_meters(
        self,
        pt1_px: tuple[float, float],
        pt2_px: tuple[float, float],
        reference_person_bbox: Optional[tuple[float, float, float, float]] = None,
    ) -> float:
        """Return Euclidean ground-plane distance in meters between two pixel points."""
        if self._homography is not None:
            w1 = self.pixel_to_world(pt1_px)
            w2 = self.pixel_to_world(pt2_px)
            return math.hypot(w1[0] - w2[0], w1[1] - w2[1])

        px_dist = math.hypot(
            float(pt1_px[0]) - float(pt2_px[0]), float(pt1_px[1]) - float(pt2_px[1])
        )
        y_mid = 0.5 * (float(pt1_px[1]) + float(pt2_px[1]))
        local_ppm = self.estimate_ppm(y_mid, reference_person_bbox=reference_person_bbox)
        return px_dist / local_ppm
