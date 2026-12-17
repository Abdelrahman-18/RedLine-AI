"""Ground-plane distance estimation via homography matrix or pixel-scale fallback."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal, Optional, Sequence

import cv2
import numpy as np

from vision_engine.luggage.schemas import DistanceConfig


class DistanceEstimator:
    """Computes real-world ground-plane distances in meters between image points."""

    def __init__(
        self,
        homography_matrix: Optional[np.ndarray] = None,
        pixels_per_meter: float = 45.0,
        scale_mode: Literal["fixed", "person_height"] = "fixed",
        person_height_m: float = 1.70,
    ) -> None:
        if pixels_per_meter <= 0:
            raise ValueError(f"pixels_per_meter must be > 0, got {pixels_per_meter}")
        if person_height_m <= 0:
            raise ValueError(f"person_height_m must be > 0, got {person_height_m}")
        if scale_mode not in {"fixed", "person_height"}:
            raise ValueError(f"Unsupported scale_mode: {scale_mode}")
        self.pixels_per_meter = float(pixels_per_meter)
        self.scale_mode = scale_mode
        self.person_height_m = float(person_height_m)

        self._homography: Optional[np.ndarray] = None
        if homography_matrix is not None:
            mat = np.asarray(homography_matrix, dtype=np.float64)
            if mat.shape != (3, 3):
                raise ValueError(f"homography_matrix must have shape (3, 3), got {mat.shape}")
            self._homography = mat

    @property
    def uses_homography(self) -> bool:
        """Return True when a 3x3 homography calibration matrix is active."""
        return self._homography is not None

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

    def pixel_to_world(self, point_px: tuple[float, float]) -> tuple[float, float]:
        """Project a pixel (x, y) point onto the ground plane in meters."""
        x, y = float(point_px[0]), float(point_px[1])
        if self._homography is None:
            return (x / self.pixels_per_meter, y / self.pixels_per_meter)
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

        px_dist = math.hypot(float(pt1_px[0]) - float(pt2_px[0]), float(pt1_px[1]) - float(pt2_px[1]))
        if self.scale_mode == "person_height" and reference_person_bbox is not None:
            person_h_px = max(0.0, float(reference_person_bbox[3]) - float(reference_person_bbox[1]))
            if person_h_px > 1.0:
                local_ppm = person_h_px / self.person_height_m
                return px_dist / local_ppm

        return px_dist / self.pixels_per_meter
