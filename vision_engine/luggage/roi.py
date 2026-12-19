"""Resolution-safe Monitored Platform ROI & Exclusion Polygon Manager for Abandoned Luggage."""

from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.validation import make_valid


def _coords_are_normalized(pts: Sequence[Sequence[float]]) -> bool:
    if not pts:
        return False
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    return min(xs) >= 0.0 and min(ys) >= 0.0 and max(xs) <= 1.0 and max(ys) <= 1.0


def _scale_ring(
    raw_pts: Sequence[Sequence[float]],
    frame_shape: tuple[int, int],
    ref_size: Optional[tuple[int, int]] = None,
) -> list[tuple[float, float]]:
    h, w = int(frame_shape[0]), int(frame_shape[1])
    if _coords_are_normalized(raw_pts):
        return [(float(p[0]) * w, float(p[1]) * h) for p in raw_pts]
    if ref_size is not None and ref_size[0] > 0 and ref_size[1] > 0:
        sx = w / float(ref_size[0])
        sy = h / float(ref_size[1])
        return [(float(p[0]) * sx, float(p[1]) * sy) for p in raw_pts]
    return [(float(p[0]), float(p[1])) for p in raw_pts]


def _build_valid_polygon(
    raw_pts: Sequence[Sequence[float]],
    frame_shape: tuple[int, int],
    ref_size: Optional[tuple[int, int]] = None,
) -> Optional[Polygon | MultiPolygon]:
    if len(raw_pts) < 3:
        return None
    scaled = _scale_ring(raw_pts, frame_shape=frame_shape, ref_size=ref_size)
    poly = Polygon(scaled)
    if not poly.is_valid:
        repaired = make_valid(poly)
        if isinstance(repaired, (Polygon, MultiPolygon)):
            poly = repaired
        else:
            geoms = [
                g for g in getattr(repaired, "geoms", [])
                if isinstance(g, (Polygon, MultiPolygon)) and not g.is_empty
            ]
            if not geoms:
                return None
            poly = geoms[0]
            for g in geoms[1:]:
                poly = poly.union(g)
    if poly.is_empty or poly.area <= 1.0:
        return None
    return poly


def _rasterize_geom(geom: Polygon | MultiPolygon, frame_shape: tuple[int, int]) -> np.ndarray:
    h, w = int(frame_shape[0]), int(frame_shape[1])
    mask = np.zeros((h, w), dtype=np.uint8)
    polys = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
    for p in polys:
        if p.is_empty:
            continue
        ext = np.round(np.asarray(p.exterior.coords, dtype=np.float64)).astype(np.int32)
        if len(ext) >= 3:
            cv2.fillPoly(mask, [ext], 255)
        for interior in p.interiors:
            hole = np.round(np.asarray(interior.coords, dtype=np.float64)).astype(np.int32)
            if len(hole) >= 3:
                cv2.fillPoly(mask, [hole], 0)
    return mask


class LuggageROIManager:
    """Manages resolution-safe monitored concourse/platform ROI and exclusion zones."""

    def __init__(
        self,
        monitored_polygon: Optional[Sequence[Sequence[float]]] = None,
        exclusion_polygons: Optional[Sequence[Sequence[Sequence[float]]]] = None,
        ref_size: Optional[tuple[int, int]] = None,
    ) -> None:
        self._raw_monitored: Optional[list[list[float]]] = (
            [[float(p[0]), float(p[1])] for p in monitored_polygon]
            if monitored_polygon
            else None
        )
        self._raw_exclusions: list[list[list[float]]] = (
            [
                [[float(p[0]), float(p[1])] for p in poly]
                for poly in exclusion_polygons
                if len(poly) >= 3
            ]
            if exclusion_polygons
            else []
        )
        self._ref_size: Optional[tuple[int, int]] = (
            (int(ref_size[0]), int(ref_size[1])) if ref_size is not None else None
        )
        self._cache_shape: Optional[tuple[int, int]] = None
        self._cached_monitored: Optional[Polygon | MultiPolygon] = None
        self._cached_exclusions: list[Polygon | MultiPolygon] = []
        self._cached_mask: Optional[np.ndarray] = None

    @property
    def has_zones(self) -> bool:
        return bool(self._raw_monitored or self._raw_exclusions)

    def _invalidate_cache(self) -> None:
        self._cache_shape = None
        self._cached_monitored = None
        self._cached_exclusions = []
        self._cached_mask = None

    def set_monitored_polygon(
        self,
        points: Optional[Sequence[Sequence[float]]],
        ref_size: Optional[tuple[int, int]] = None,
    ) -> None:
        self._raw_monitored = (
            [[float(p[0]), float(p[1])] for p in points] if points and len(points) >= 3 else None
        )
        if ref_size is not None:
            self._ref_size = (int(ref_size[0]), int(ref_size[1]))
        self._invalidate_cache()

    def set_exclusion_polygons(
        self,
        polygons: Sequence[Sequence[Sequence[float]]],
        ref_size: Optional[tuple[int, int]] = None,
    ) -> None:
        self._raw_exclusions = [
            [[float(p[0]), float(p[1])] for p in poly]
            for poly in polygons
            if len(poly) >= 3
        ]
        if ref_size is not None:
            self._ref_size = (int(ref_size[0]), int(ref_size[1]))
        self._invalidate_cache()

    def _ensure_resolved(self, frame_shape: tuple[int, int]) -> None:
        shape = (int(frame_shape[0]), int(frame_shape[1]))
        if self._cache_shape == shape:
            return
        self._cache_shape = shape
        self._cached_monitored = (
            _build_valid_polygon(self._raw_monitored, shape, self._ref_size)
            if self._raw_monitored
            else None
        )
        self._cached_exclusions = []
        for raw_ex in self._raw_exclusions:
            poly = _build_valid_polygon(raw_ex, shape, self._ref_size)
            if poly is not None:
                self._cached_exclusions.append(poly)

        if self._cached_monitored is None and not self._cached_exclusions:
            self._cached_mask = None
            return

        h, w = shape
        if self._cached_monitored is not None:
            mask = _rasterize_geom(self._cached_monitored, shape)
        else:
            mask = np.full((h, w), 255, dtype=np.uint8)

        for ex_poly in self._cached_exclusions:
            ex_mask = _rasterize_geom(ex_poly, shape)
            mask[ex_mask > 0] = 0
        self._cached_mask = mask

    def get_valid_mask(self, frame_shape: tuple[int, int]) -> Optional[np.ndarray]:
        """Return uint8 255/0 valid monitoring mask for frame_shape, or None if unrestricted."""
        if not self.has_zones:
            return None
        self._ensure_resolved(frame_shape)
        return self._cached_mask

    def get_polygons(
        self, frame_shape: tuple[int, int]
    ) -> tuple[Optional[Polygon | MultiPolygon], list[Polygon | MultiPolygon]]:
        """Return resolved (monitored_polygon, exclusion_polygons) for rendering."""
        if not self.has_zones:
            return None, []
        self._ensure_resolved(frame_shape)
        return self._cached_monitored, list(self._cached_exclusions)

    def is_point_monitored(
        self, point_px: tuple[float, float], frame_shape: tuple[int, int]
    ) -> bool:
        """Return True if point is inside monitored ROI (if set) and outside all exclusions."""
        if not self.has_zones:
            return True
        self._ensure_resolved(frame_shape)
        pt = Point(float(point_px[0]), float(point_px[1]))
        if self._cached_monitored is not None and not self._cached_monitored.covers(pt):
            return False
        for ex_poly in self._cached_exclusions:
            if ex_poly.covers(pt):
                return False
        return True
