"""Cached RailRakshak YOLO-Seg track polygon manager with Shapely safety margin."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from shapely import make_valid
from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT

from vision_engine.track_safety.schemas import TrackPolygonConfig


class TrackPolygonManager:
    """Extracts, caches (60s), buffers, and queries railway track hazard Shapely polygons."""

    def __init__(
        self,
        config: TrackPolygonConfig,
        seg_model: object | None = None,
    ) -> None:
        self.config = config
        self._manual_mode = False
        self._cached_polygon: Optional[BaseGeometry] = None
        self._cached_caution_polygon: Optional[BaseGeometry] = None
        self._cached_size: Optional[tuple[int, int]] = None  # (width, height)
        self._raw_manual_rings: Optional[list[list[tuple[float, float]]]] = None
        self._raw_manual_normalized: bool = False
        self._ref_size: Optional[tuple[int, int]] = None  # (ref_w, ref_h)
        self._manual_safety_margin_px: Optional[float] = None
        self._last_refresh_ts: Optional[float] = None
        self._first_refresh_ts: Optional[float] = None
        self._warmup_count: int = 0
        self._warmup_raw_mask: Optional[np.ndarray] = None
        self.last_raw_rail_mask: Optional[np.ndarray] = None
        self.refresh_count: int = 0
        self.blocked_refresh_count: int = 0
        self._lock = threading.RLock()
        self._supports_quantize = "quantize" in DEFAULT_CFG_DICT

        if config.manual_polygon_path:
            self.load_manual_polygon_json(config.manual_polygon_path)
            self._seg_model = None
            self._is_engine = False
            self._use_half = False
        else:
            self._is_engine = Path(config.seg_model_path).suffix.lower() == ".engine"
            cuda_ok = torch.cuda.is_available() and str(config.device).lower() != "cpu"
            self._use_half = bool(config.half and cuda_ok)
            if seg_model is not None:
                self._seg_model = seg_model
            else:
                weights = Path(config.seg_model_path)
                if not weights.exists():
                    raise FileNotFoundError(
                        f"Track segmentation weights not found at {weights}. "
                        "Run scripts/train_railrakshak_seg.py or set manual_polygon_path."
                    )
                self._seg_model = YOLO(str(weights))

    @property
    def cached_polygon(self) -> Optional[BaseGeometry]:
        with self._lock:
            return self._cached_polygon

    @property
    def caution_polygon(self) -> Optional[BaseGeometry]:
        with self._lock:
            return self._cached_caution_polygon

    @staticmethod
    def _extract_polygonal(geom: BaseGeometry) -> list[Polygon]:
        if geom.is_empty:
            return []
        if isinstance(geom, Polygon):
            return [geom] if geom.area > 0.0 else []
        if isinstance(geom, (MultiPolygon, GeometryCollection)):
            out: list[Polygon] = []
            for sub in geom.geoms:
                out.extend(TrackPolygonManager._extract_polygonal(sub))
            return out
        return []

    def _build_manual_geometries(
        self,
        rings: list[list[tuple[float, float]]],
        scale_x: float,
        scale_y: float,
        margin_px: float,
    ) -> tuple[BaseGeometry, Optional[BaseGeometry]]:
        polys: list[Polygon] = []
        for ring in rings:
            scaled = [(x * scale_x, y * scale_y) for x, y in ring]
            poly = Polygon(scaled)
            if not poly.is_valid:
                poly_repaired = make_valid(poly)
                polys.extend(self._extract_polygonal(poly_repaired))
            elif not poly.is_empty and poly.area > 0.0:
                polys.append(poly)

        if not polys:
            raise ValueError("Provided coordinates produced an empty or degenerate polygon.")

        geom: BaseGeometry = unary_union(polys)
        if not geom.is_valid:
            repaired_parts = self._extract_polygonal(make_valid(geom))
            if not repaired_parts:
                raise ValueError("Repaired polygon geometry is empty.")
            geom = unary_union(repaired_parts)

        if margin_px > 0.0:
            geom = geom.buffer(margin_px)
        caution_geom: Optional[BaseGeometry] = (
            geom.buffer(self.config.caution_margin_px)
            if self.config.caution_margin_px > 0.0
            else None
        )
        return geom, caution_geom

    def reset(self) -> None:
        """Reset cached segmentation polygon and refresh timer between independent videos."""
        with self._lock:
            if not self._manual_mode:
                self._cached_polygon = None
                self._cached_caution_polygon = None
                self._cached_size = None
                self._last_refresh_ts = None
                self._first_refresh_ts = None
                self._warmup_count = 0
                self._warmup_raw_mask = None
                self.last_raw_rail_mask = None
                self.refresh_count = 0
                self.blocked_refresh_count = 0

    def set_manual_polygon(
        self,
        points: list[list[float]] | list[tuple[float, float]] | list[list[list[float]]],
        safety_margin_px: float | None = None,
        ref_size: tuple[int, int] | None = None,
        normalized: bool | None = None,
    ) -> Optional[BaseGeometry]:
        """Set or hot-reload a manual Track_Polygon override (pixel or normalized [0..1])."""
        if not points:
            raise ValueError("Polygon points must not be empty.")

        first = points[0]
        if first and isinstance(first[0], (list, tuple)):
            raw_polys = points  # Multi-polygon list of rings
        else:
            raw_polys = [points]  # Single polygon ring

        rings: list[list[tuple[float, float]]] = []
        all_coords: list[tuple[float, float]] = []
        for ring in raw_polys:
            if len(ring) < 3:
                raise ValueError("Each polygon must contain at least 3 coordinate points.")
            parsed = [(float(p[0]), float(p[1])) for p in ring]
            rings.append(parsed)
            all_coords.extend(parsed)

        if normalized is None:
            is_norm = all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in all_coords)
        else:
            is_norm = bool(normalized)

        margin = self.config.safety_margin_px if safety_margin_px is None else float(safety_margin_px)

        # Validate geometry immediately (raises ValueError on degenerate/empty shapes).
        valid_scale = 1000.0 if is_norm else 1.0
        geom_preview, caution_preview = self._build_manual_geometries(
            rings=rings,
            scale_x=valid_scale,
            scale_y=valid_scale,
            margin_px=0.0 if is_norm else margin,
        )

        with self._lock:
            self._raw_manual_rings = rings
            self._raw_manual_normalized = is_norm
            self._ref_size = (int(ref_size[0]), int(ref_size[1])) if ref_size is not None else None
            self._manual_safety_margin_px = margin
            self._manual_mode = True
            self._last_refresh_ts = 0.0
            if is_norm:
                self._cached_polygon = None
                self._cached_caution_polygon = None
                self._cached_size = None
                return geom_preview
            self._cached_polygon = geom_preview
            self._cached_caution_polygon = caution_preview
            self._cached_size = self._ref_size
            return geom_preview

    def ensure_resolution(self, frame_h: int, frame_w: int) -> Optional[BaseGeometry]:
        """Scale manual/normalized polygons to exact runtime (frame_h, frame_w)."""
        with self._lock:
            target = (int(frame_w), int(frame_h))
            if not self._manual_mode or self._raw_manual_rings is None:
                return self._cached_polygon
            if self._cached_polygon is not None and self._cached_size == target:
                return self._cached_polygon

            margin = (
                self.config.safety_margin_px
                if self._manual_safety_margin_px is None
                else self._manual_safety_margin_px
            )
            if self._raw_manual_normalized:
                sx, sy = float(frame_w), float(frame_h)
            elif self._ref_size is not None and self._ref_size[0] > 0 and self._ref_size[1] > 0:
                sx = float(frame_w) / float(self._ref_size[0])
                sy = float(frame_h) / float(self._ref_size[1])
            else:
                sx, sy = 1.0, 1.0

            geom, caution_geom = self._build_manual_geometries(
                rings=self._raw_manual_rings,
                scale_x=sx,
                scale_y=sy,
                margin_px=margin,
            )
            self._cached_polygon = geom
            self._cached_caution_polygon = caution_geom
            self._cached_size = target
            return geom

    def load_manual_polygon_json(self, path: str | Path) -> Optional[BaseGeometry]:
        """Load a manual polygon calibration JSON (supports ref_w/ref_h and normalized coords)."""
        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)

        if "polygons" in data:
            raw_polys = data["polygons"]
        elif "polygon" in data:
            raw_polys = [data["polygon"]]
        else:
            raise ValueError(f"Manual polygon JSON {path} must define 'polygon' or 'polygons'.")

        margin = float(data.get("safety_margin_px", self.config.safety_margin_px))
        ref_size: tuple[int, int] | None = None
        if data.get("ref_w") and data.get("ref_h"):
            ref_size = (int(data["ref_w"]), int(data["ref_h"]))
        normalized = data.get("normalized") if "normalized" in data else None
        return self.set_manual_polygon(
            raw_polys,
            safety_margin_px=margin,
            ref_size=ref_size,
            normalized=normalized,
        )

    def save_polygon_json(
        self,
        path: str | Path,
        camera_id: str,
        frame_size: tuple[int, int] | None = None,
    ) -> None:
        """Save the currently cached polygon exterior rings to a calibration JSON."""
        with self._lock:
            cached = self._cached_polygon
            size = frame_size or self._cached_size
        if cached is None or cached.is_empty:
            raise RuntimeError("No cached track polygon available to save.")

        geoms = list(cached.geoms) if isinstance(cached, MultiPolygon) else [cached]
        polygons = [
            [[round(float(x), 2), round(float(y), 2)] for x, y in g.exterior.coords]
            for g in geoms
            if isinstance(g, Polygon)
        ]
        payload: dict[str, object] = {
            "camera_id": camera_id,
            "safety_margin_px": 0.0,  # Already buffered in saved geometry
            "polygons": polygons,
        }
        if size is not None:
            payload["ref_w"] = int(size[0])
            payload["ref_h"] = int(size[1])
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def _extract_raw_rail_mask(self, results: list[object], frame_h: int, frame_w: int) -> np.ndarray:
        """Rasterize filtered native YOLO-Seg track masks using retina_masks / masks.xy."""
        raw_mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
        if not results:
            return raw_mask

        res0 = results[0]
        masks_obj = getattr(res0, "masks", None)
        boxes_obj = getattr(res0, "boxes", None)
        if masks_obj is None or boxes_obj is None:
            return raw_mask

        cls_ids = boxes_obj.cls.cpu().numpy().astype(int)
        conf_tensor = getattr(boxes_obj, "conf", None)
        confs = (
            conf_tensor.cpu().numpy().astype(float)
            if conf_tensor is not None
            else np.ones(len(cls_ids), dtype=float)
        )
        xy_list = getattr(masks_obj, "xy", None)
        raw_data_tensor = getattr(masks_obj, "data", None)
        raw_data = raw_data_tensor.cpu().numpy() if raw_data_tensor is not None else None

        allowed_classes = set(self.config.track_class_ids)
        selected_indices = [
            i for i, (cid, c) in enumerate(zip(cls_ids, confs))
            if int(cid) in allowed_classes and float(c) >= self.config.conf
        ]
        # Startup fallback when uncached so dim/distant frame-0 rails (e.g. conf ~0.30) still initialize.
        if (
            not selected_indices
            and self._cached_polygon is None
            and self.config.fallback_conf < self.config.conf
        ):
            selected_indices = [
                i for i, (cid, c) in enumerate(zip(cls_ids, confs))
                if int(cid) in allowed_classes and float(c) >= self.config.fallback_conf
            ]

        for idx in selected_indices:
            drawn = False
            if xy_list is not None and idx < len(xy_list):
                poly_xy = np.asarray(xy_list[idx])
                if poly_xy.ndim == 2 and len(poly_xy) >= 3:
                    pts = np.round(poly_xy).astype(np.int32)
                    cv2.fillPoly(raw_mask, [pts], 1)
                    drawn = True
            if not drawn and raw_data is not None and idx < len(raw_data):
                m = raw_data[idx]
                if m.shape != (frame_h, frame_w):
                    m = cv2.resize(m.astype(np.uint8), (frame_w, frame_h), interpolation=cv2.INTER_NEAREST)
                raw_mask[m > 0.5] = 1

        return self._filter_rail_components(raw_mask, frame_h=frame_h, frame_w=frame_w)

    def _filter_rail_components(self, raw_mask: np.ndarray, frame_h: int, frame_w: int) -> np.ndarray:
        """Drop tiny noise fragments and isolated upper-frame blobs disconnected from the ground track."""
        if not np.any(raw_mask):
            return raw_mask

        min_area = max(
            float(self.config.min_contour_area_px),
            float(frame_h * frame_w) * float(self.config.min_mask_area_ratio),
        )
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_mask, connectivity=8)
        valid_comps: list[tuple[int, int, int, int, int, int]] = []
        for lbl in range(1, num_labels):
            x, y, w, h, area = [int(v) for v in stats[lbl]]
            if float(area) >= min_area:
                valid_comps.append((lbl, x, y, w, h, area))

        if not valid_comps:
            return np.zeros((frame_h, frame_w), dtype=np.uint8)

        ground_comps = [c for c in valid_comps if (c[2] + c[4]) >= int(0.50 * frame_h)]
        kept_labels: set[int] = set()
        if not ground_comps:
            kept_labels = {c[0] for c in valid_comps}
        else:
            x_tol = int(0.08 * frame_w)
            y_tol = int(0.04 * frame_h)
            for lbl, x, y, w, h, _area in valid_comps:
                y_max = y + h
                if y_max >= int(0.50 * frame_h):
                    kept_labels.add(lbl)
                    continue
                # Keep upper fragments only if closely continuing just above a ground-plane rail.
                aligned_continuation = False
                for _gl, gx, gy, gw, _gh, _ga in ground_comps:
                    gap_y = gy - y_max
                    horiz_overlap = min(x + w, gx + gw) - max(x, gx)
                    if -y_tol <= gap_y <= y_tol and horiz_overlap >= -x_tol:
                        aligned_continuation = True
                        break
                if aligned_continuation:
                    kept_labels.add(lbl)

        filtered = np.zeros((frame_h, frame_w), dtype=np.uint8)
        for lbl in kept_labels:
            filtered[labels == lbl] = 1
        return filtered

    def _extrapolate_occluded_lower_rail(self, mask: np.ndarray, frame_h: int, frame_w: int) -> np.ndarray:
        """Linearly extend an occluded lower rail edge down to match the visible rail's bottom row."""
        active_rows = np.flatnonzero(mask.any(axis=1))
        if len(active_rows) < 20:
            return mask

        y_top = int(active_rows[0])
        y_bottom = int(active_rows[-1])
        x_left = np.full(frame_h, -1.0, dtype=np.float64)
        x_right = np.full(frame_h, -1.0, dtype=np.float64)
        widths = np.zeros(frame_h, dtype=np.float64)

        for y in active_rows:
            xs = np.flatnonzero(mask[y])
            xl, xr = float(xs[0]), float(xs[-1])
            x_left[y] = xl
            x_right[y] = xr
            widths[y] = xr - xl

        running_max_w = 0.0
        wide_rows: list[int] = []
        for y in active_rows:
            w = float(widths[y])
            if w > running_max_w:
                running_max_w = w
            if running_max_w > 0.0 and w >= 0.55 * running_max_w:
                wide_rows.append(int(y))

        if len(wide_rows) < 15:
            return mask

        y_last_wide = wide_rows[-1]
        if (y_bottom - y_last_wide) < 10:
            return mask

        narrow_below = [int(y) for y in active_rows if y > y_last_wide and widths[y] < 0.55 * widths[y_last_wide]]
        if len(narrow_below) < 10:
            return mask

        fit_rows = np.asarray(wide_rows[-min(60, len(wide_rows)) :], dtype=np.float64)
        a_l, b_l = np.polyfit(fit_rows, x_left[fit_rows.astype(int)], 1)
        a_r, b_r = np.polyfit(fit_rows, x_right[fit_rows.astype(int)], 1)

        med_y_below = float(np.median(narrow_below))
        med_x_below = float(np.median((x_left[narrow_below] + x_right[narrow_below]) * 0.5))
        pred_l_at_med = a_l * med_y_below + b_l
        pred_r_at_med = a_r * med_y_below + b_r
        extrapolate_left = abs(med_x_below - pred_r_at_med) <= abs(med_x_below - pred_l_at_med)

        out = mask.copy()
        max_corridor_w = self.config.max_corridor_width_ratio * float(frame_w)
        for y in range(y_last_wide + 1, y_bottom + 1):
            if extrapolate_left:
                px = int(round(a_l * y + b_l))
                xr_cur = x_right[y] if x_right[y] >= 0 else (a_r * y + b_r)
                if 0 <= px < frame_w and 10.0 <= (xr_cur - px) < max_corridor_w:
                    out[y, max(0, px - 4) : min(frame_w, px + 5)] = 1
            else:
                px = int(round(a_r * y + b_r))
                xl_cur = x_left[y] if x_left[y] >= 0 else (a_l * y + b_l)
                if 0 <= px < frame_w and 10.0 <= (px - xl_cur) < max_corridor_w:
                    out[y, max(0, px - 4) : min(frame_w, px + 5)] = 1

        return out

    def _masks_to_shapely(
        self,
        masks_bin: list[np.ndarray],
        frame_h: int,
        frame_w: int,
    ) -> Optional[BaseGeometry]:
        combined = np.zeros((frame_h, frame_w), dtype=np.uint8)
        for mask in masks_bin:
            if mask.shape != (frame_h, frame_w):
                mask = cv2.resize(
                    mask.astype(np.uint8),
                    (frame_w, frame_h),
                    interpolation=cv2.INTER_NEAREST,
                )
            else:
                mask = (mask > 0).astype(np.uint8)
            combined = np.maximum(combined, mask)

        if not np.any(combined):
            return None

        if self.config.enable_lower_rail_extrapolation and self.config.fill_corridor_hull:
            combined = self._extrapolate_occluded_lower_rail(combined, frame_h=frame_h, frame_w=frame_w)

        if self.config.fill_corridor_hull and self.config.enable_scanline_bridging:
            max_corridor_w = self.config.max_corridor_width_ratio * float(frame_w)
            for y in np.flatnonzero(combined.any(axis=1)):
                xs = np.flatnonzero(combined[y])
                x_min, x_max = int(xs[0]), int(xs[-1])
                if 0 < (x_max - x_min) < max_corridor_w:
                    combined[y, x_min : x_max + 1] = 1
            combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))

        min_area = max(
            float(self.config.min_contour_area_px),
            float(frame_h * frame_w) * float(self.config.min_mask_area_ratio),
        )
        polys: list[Polygon] = []
        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            eps = (
                self.config.simplify_perimeter_ratio * cv2.arcLength(cnt, True)
                if self.config.simplify_perimeter_ratio > 0.0
                else self.config.simplify_epsilon_px
            )
            if eps > 0.0:
                cnt = cv2.approxPolyDP(cnt, eps, True)
            if len(cnt) < 3:
                continue
            coords = [(float(pt[0][0]), float(pt[0][1])) for pt in cnt]
            poly = Polygon(coords)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if not poly.is_empty and poly.area >= min_area * 0.5:
                polys.append(poly)

        if not polys:
            return None

        geom: BaseGeometry = unary_union(polys)
        if self.config.safety_margin_px > 0.0:
            geom = geom.buffer(self.config.safety_margin_px)
        return geom

    def maybe_refresh(
        self,
        frame: np.ndarray,
        timestamp: float,
        person_bboxes: list[tuple[float, float, float, float]] | None = None,
    ) -> tuple[Optional[BaseGeometry], float]:
        """Return cached track Shapely polygon; refresh with warmup + person-protected 60s guard."""
        with self._lock:
            if self._manual_mode:
                frame_h, frame_w = frame.shape[:2]
                return self.ensure_resolution(frame_h, frame_w), 0.0

            in_warmup = (
                self._first_refresh_ts is not None
                and self._warmup_count < self.config.warmup_frames
                and (timestamp - self._first_refresh_ts) < min(2.0, self.config.refresh_interval_sec * 0.25)
            )
            needs_periodic = (
                self._last_refresh_ts is None
                or (timestamp - self._last_refresh_ts) >= self.config.refresh_interval_sec
            )
            if not in_warmup and not needs_periodic:
                return self._cached_polygon, 0.0

            # Person-Protected Refresh Guard: block/defer periodic overwrite if a person is inside track zone.
            if (
                self.config.protect_person_refresh
                and not in_warmup
                and self._cached_polygon is not None
                and not self._cached_polygon.is_empty
                and person_bboxes
            ):
                for x1, y1, x2, y2 in person_bboxes:
                    if self._cached_polygon.intersects(box(float(x1), float(y1), float(x2), float(y2))):
                        self.blocked_refresh_count += 1
                        return self._cached_polygon, 0.0

        assert self._seg_model is not None
        t0 = time.perf_counter()
        predict_kwargs: dict[str, object] = {
            "conf": min(self.config.conf, self.config.fallback_conf),
            "imgsz": self.config.imgsz,
            "device": self.config.device,
            "classes": self.config.track_class_ids,
            "retina_masks": True,
            "verbose": False,
        }
        if not self._is_engine:
            if self._supports_quantize:
                if self._use_half:
                    predict_kwargs["quantize"] = 16
            else:
                predict_kwargs["half"] = self._use_half

        results = self._seg_model.predict(frame, **predict_kwargs)  # type: ignore[attr-defined]
        seg_ms = (time.perf_counter() - t0) * 1000.0

        frame_h, frame_w = frame.shape[:2]
        raw_mask = self._extract_raw_rail_mask(results, frame_h=frame_h, frame_w=frame_w)

        with self._lock:
            if self._manual_mode:
                frame_h, frame_w = frame.shape[:2]
                return self.ensure_resolution(frame_h, frame_w), 0.0
            if in_warmup or self._first_refresh_ts is None:
                if self._warmup_raw_mask is None or self._warmup_raw_mask.shape != raw_mask.shape:
                    self._warmup_raw_mask = raw_mask.copy()
                else:
                    self._warmup_raw_mask = np.maximum(self._warmup_raw_mask, raw_mask)
                mask_for_geom = self._warmup_raw_mask
            else:
                mask_for_geom = raw_mask

            geom = self._masks_to_shapely([mask_for_geom], frame_h=frame_h, frame_w=frame_w)
            # Keep existing polygon and raw rail mask if a momentary frame fails to detect a track mask.
            if geom is not None or self._cached_polygon is None:
                self._cached_polygon = geom
                self._cached_size = (frame_w, frame_h)
                self._cached_caution_polygon = (
                    geom.buffer(self.config.caution_margin_px)
                    if (geom is not None and self.config.caution_margin_px > 0.0)
                    else None
                )
            if np.any(mask_for_geom) or self.last_raw_rail_mask is None:
                self.last_raw_rail_mask = mask_for_geom.copy()
            if self._first_refresh_ts is None:
                self._first_refresh_ts = timestamp
            self._last_refresh_ts = timestamp
            self._warmup_count += 1
            self.refresh_count += 1
            return self._cached_polygon, seg_ms

    def get_polygon(
        self,
        frame: np.ndarray,
        timestamp: float,
        person_bboxes: list[tuple[float, float, float, float]] | None = None,
    ) -> tuple[Optional[BaseGeometry], float]:
        """Backwards-compatible alias delegating to maybe_refresh."""
        return self.maybe_refresh(frame, timestamp=timestamp, person_bboxes=person_bboxes)

    def get_caution_polygon(self, frame_shape: tuple[int, int] | None = None) -> Optional[BaseGeometry]:
        """Return outer dashed amber caution polygon buffered by caution_margin_px."""
        if frame_shape is not None:
            self.ensure_resolution(frame_shape[0], frame_shape[1])
        with self._lock:
            return self._cached_caution_polygon

    def intersects_point(
        self,
        x: float,
        y: float,
        frame_shape: tuple[int, int] | None = None,
    ) -> bool:
        """Deterministic Shapely check testing whether point (x, y) lies inside Track_Polygon."""
        if frame_shape is not None:
            self.ensure_resolution(frame_shape[0], frame_shape[1])
        with self._lock:
            if self._cached_polygon is None or self._cached_polygon.is_empty:
                return False
            return bool(self._cached_polygon.intersects(Point(float(x), float(y))))

    def intersects_segment(
        self,
        p0: tuple[float, float],
        p1: tuple[float, float],
        frame_shape: tuple[int, int] | None = None,
    ) -> bool:
        """Return True if the trajectory segment from p0 to p1 crosses/touches Track_Polygon."""
        if frame_shape is not None:
            self.ensure_resolution(frame_shape[0], frame_shape[1])
        with self._lock:
            if self._cached_polygon is None or self._cached_polygon.is_empty:
                return False
            seg = LineString([(float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))])
            return bool(self._cached_polygon.intersects(seg))

    def point_depth_inside(
        self,
        x: float,
        y: float,
        frame_shape: tuple[int, int] | None = None,
    ) -> float:
        """Return inward distance (px) from polygon boundary if point is inside, else 0.0."""
        if frame_shape is not None:
            self.ensure_resolution(frame_shape[0], frame_shape[1])
        with self._lock:
            if self._cached_polygon is None or self._cached_polygon.is_empty:
                return 0.0
            pt = Point(float(x), float(y))
            if not self._cached_polygon.intersects(pt):
                return 0.0
            return float(pt.distance(self._cached_polygon.boundary))

    def intersects_caution_point(
        self,
        x: float,
        y: float,
        frame_shape: tuple[int, int] | None = None,
    ) -> bool:
        """Return True if point lies inside the outer caution margin but outside Track_Polygon."""
        if frame_shape is not None:
            self.ensure_resolution(frame_shape[0], frame_shape[1])
        with self._lock:
            if self._cached_caution_polygon is None or self._cached_caution_polygon.is_empty:
                return False
            pt = Point(float(x), float(y))
            if self._cached_polygon is not None and self._cached_polygon.intersects(pt):
                return False
            return bool(self._cached_caution_polygon.intersects(pt))
