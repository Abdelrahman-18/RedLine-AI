"""Pydantic schemas and YAML config models for the Abandoned Luggage module."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field

PERSON_CLASS_ID: int = 0
BAG_CLASS_IDS: frozenset[int] = frozenset({24, 26, 28})
COCO_CLASS_NAMES: dict[int, str] = {
    0: "person",
    24: "backpack",
    26: "handbag",
    28: "suitcase",
}


LEFT_WRIST_IDX: int = 9
RIGHT_WRIST_IDX: int = 10
LEFT_KNEE_IDX: int = 13
RIGHT_KNEE_IDX: int = 14
LEFT_ANKLE_IDX: int = 15
RIGHT_ANKLE_IDX: int = 16


class BagState(str, Enum):
    """Deterministic spatio-temporal luggage lifecycle states."""

    CARRIED = "CARRIED"
    MOVING = "MOVING"
    STATIC_ATTENDED = "STATIC_ATTENDED"
    UNATTENDED_COUNTDOWN = "UNATTENDED_COUNTDOWN"
    TIER_2_ABANDONED_ALERT = "TIER_2_ABANDONED_ALERT"


class Detection(BaseModel):
    """Single tracked person or bag detection in pixel coordinates."""

    track_id: int
    class_id: int
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    source: Literal["yolo", "dual_bg"] = "yolo"
    keypoints: Optional[list[tuple[float, float, float]]] = None

    @property
    def centroid(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

    @property
    def ground_point(self) -> tuple[float, float]:
        """Bottom-center pixel coordinate approximating floor contact."""
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, y2)

    def ankle_points(self, min_conf: float = 0.25) -> list[tuple[float, float]]:
        """Return confident COCO ankle (x, y) keypoints when pose data is attached."""
        if not self.keypoints or len(self.keypoints) < 17:
            return []
        pts: list[tuple[float, float]] = []
        for idx in (LEFT_ANKLE_IDX, RIGHT_ANKLE_IDX):
            kx, ky, kc = self.keypoints[idx]
            if kc >= min_conf and (kx > 0.0 or ky > 0.0):
                pts.append((float(kx), float(ky)))
        return pts

    def wrist_points(self, min_conf: float = 0.25) -> list[tuple[float, float]]:
        """Return confident COCO wrist (x, y) keypoints when pose data is attached."""
        if not self.keypoints or len(self.keypoints) < 17:
            return []
        pts: list[tuple[float, float]] = []
        for idx in (LEFT_WRIST_IDX, RIGHT_WRIST_IDX):
            kx, ky, kc = self.keypoints[idx]
            if kc >= min_conf and (kx > 0.0 or ky > 0.0):
                pts.append((float(kx), float(ky)))
        return pts

    def knee_y(self, min_conf: float = 0.25) -> Optional[float]:
        """Return average y coordinate of confident COCO knee keypoints, if available."""
        if not self.keypoints or len(self.keypoints) < 17:
            return None
        ys: list[float] = []
        for idx in (LEFT_KNEE_IDX, RIGHT_KNEE_IDX):
            kx, ky, kc = self.keypoints[idx]
            if kc >= min_conf and (kx > 0.0 or ky > 0.0):
                ys.append(float(ky))
        return (sum(ys) / len(ys)) if ys else None

    def foot_ground_point(self, min_conf: float = 0.25) -> tuple[float, float]:
        """Return midpoint of confident ankles when pose data exists, else bbox bottom-center."""
        ankles = self.ankle_points(min_conf=min_conf)
        if ankles:
            ax = sum(p[0] for p in ankles) / len(ankles)
            ay = sum(p[1] for p in ankles) / len(ankles)
            return (ax, ay)
        return self.ground_point


class BagTrackSnapshot(BaseModel):
    """Per-frame state snapshot for rendering, logging, and telemetry."""

    bag_id: int
    owner_id: Optional[int] = None
    state: BagState
    dwell_sec: float = Field(ge=0.0)
    owner_distance_m: Optional[float] = None
    bbox: tuple[float, float, float, float]
    owner_bbox: Optional[tuple[float, float, float, float]] = None
    confidence: float = Field(ge=0.0, le=1.0)
    occluded: bool = False
    alert_emitted: bool = False
    class_name: str = "suitcase"
    owner_score: float = 0.0
    bg_diff_score: Optional[float] = None
    local_px_per_m: Optional[float] = None
    source: Literal["yolo", "dual_bg"] = "yolo"


class AbandonedLuggageEvent(BaseModel):
    """Future-proof Tier-2 alert schema compatible with Redis Pub/Sub & FastAPI."""

    camera_id: str
    event_type: Literal["ABANDONED_LUGGAGE"] = "ABANDONED_LUGGAGE"
    tier: Literal[2] = 2
    bag_id: int
    owner_id: Optional[int] = None
    dwell_sec: float = Field(ge=0.0)
    owner_distance_m: Optional[float] = None
    bbox: list[float] = Field(min_length=4, max_length=4)
    timestamp: float
    confidence: float = Field(ge=0.0, le=1.0)


class DetectorConfig(BaseModel):
    model_path: str = "yolo26m.pt"
    device: int | str = 0
    half: bool = True
    conf: float = Field(default=0.20, ge=0.0, le=1.0)
    iou: float = Field(default=0.45, ge=0.0, le=1.0)
    imgsz: int = Field(default=960, gt=0)
    target_classes: list[int] = Field(default_factory=lambda: [0, 24, 26, 28])
    bag_detect_stride: int = Field(default=2, ge=1)


class TrackerConfig(BaseModel):
    config: str = "vision_engine/configs/redline_luggage_tracker.yaml"
    fallback_config: str = "vision_engine/configs/redline_botsort_fallback.yaml"
    persist: bool = True


class DualBGConfig(BaseModel):
    enable_dual_bg_hybrid: bool = False
    fast_learning_rate: float = Field(default=0.01, gt=0.0, le=1.0)
    slow_learning_rate: float = Field(default=0.00005, gt=0.0, le=1.0)
    history: int = Field(default=500, gt=0)
    var_threshold: float = Field(default=25.0, gt=0.0)
    min_area_px: int = Field(default=400, gt=0)
    max_area_px: int = Field(default=15000, gt=0)
    max_area_ratio: float = Field(default=0.06, gt=0.0, le=1.0)
    min_static_frames: int = Field(default=45, ge=1)
    max_miss_frames: int = Field(default=20, ge=1)
    iou_dedup_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    illumination_spike_ratio: float = Field(default=0.25, gt=0.0, le=1.0)
    illumination_adapt_frames: int = Field(default=60, ge=0)
    person_overlap_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    freeze_confirmed_static_masks: bool = True
    max_frozen_blobs: int = Field(default=4, ge=1)
    shadow_filter_enabled: bool = True
    shadow_min_chroma_diff: float = Field(default=8.0, ge=0.0)
    shadow_min_edge_ratio: float = Field(default=0.04, ge=0.0, le=1.0)
    ghost_filter_enabled: bool = True
    ghost_min_curr_edge_ratio: float = Field(default=0.85, ge=0.0)
    osd_border_margin_frac: float = Field(default=0.05, ge=0.0, le=0.25)
    monitored_roi_polygon: Optional[list[list[float]]] = None
    exclusion_polygons: list[list[list[float]]] = Field(default_factory=list)
    roi_ref_size: Optional[tuple[int, int]] = None


class DistanceConfig(BaseModel):
    homography_path: Optional[str] = None
    pixels_per_meter: float = Field(default=45.0, gt=0.0)
    scale_mode: Literal["fixed", "person_height", "perspective"] = "perspective"
    person_height_m: float = Field(default=1.70, gt=0.0)
    perspective_min_samples: int = Field(default=8, ge=2)
    perspective_max_samples: int = Field(default=300, ge=10)
    perspective_min_ppm: float = Field(default=10.0, gt=0.0)
    perspective_max_ppm: float = Field(default=350.0, gt=0.0)


class StateMachineConfig(BaseModel):
    owner_bind_radius_m: float = Field(default=3.5, gt=0.0)
    owner_bind_confirm_sec: float = Field(default=0.0, ge=0.0)
    max_drift_px: float = Field(default=15.0, ge=0.0)
    static_confirm_sec: float = Field(default=2.0, ge=0.0)
    owner_proximity_radius_m: float = Field(default=5.0, gt=0.0)
    unowned_attend_radius_m: float = Field(default=2.0, ge=0.0)
    abandon_threshold_sec: float = Field(default=30.0, gt=0.0)
    occlusion_grace_sec: float = Field(default=12.0, ge=0.0)
    reassoc_max_dist_px: float = Field(default=55.0, ge=0.0)
    reassoc_min_iou: float = Field(default=0.15, ge=0.0, le=1.0)
    reassoc_min_hist_corr: float = Field(default=0.35, ge=-1.0, le=1.0)
    max_track_lost_sec: float = Field(default=10.0, ge=0.0)
    duplicate_alert_radius_px: float = Field(default=65.0, ge=0.0)
    duplicate_alert_cooldown_sec: float = Field(default=45.0, ge=0.0)
    # Tier 1: Co-movement owner scoring & safe CARRIED state
    enable_carried_state: bool = True
    carried_containment_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    carried_elevated_y_ratio: float = Field(default=0.78, gt=0.0, le=1.0)
    carried_floor_clearance_ratio: float = Field(default=0.08, ge=0.0, le=0.5)
    carried_comove_min_px: float = Field(default=4.0, ge=0.0)
    carried_comove_cos_min: float = Field(default=0.5, ge=-1.0, le=1.0)
    carried_comove_speed_ratio_max: float = Field(default=2.5, ge=1.0)
    enable_comove_owner_binding: bool = True
    owner_rebind_interact_sec: float = Field(default=1.5, ge=0.0)
    # Tier 2: Floor-patch pickup check & confirmed-occlusion ticking
    enable_floor_pickup_check: bool = True
    pickup_bg_diff_threshold: float = Field(default=0.075, ge=0.0, le=1.0)
    pickup_confirm_frames: int = Field(default=3, ge=1)
    tick_during_confirmed_occlusion: bool = True


class VisualizerConfig(BaseModel):
    show_person_boxes: bool = True
    show_tether_line: bool = True
    show_hud: bool = True
    show_roi: bool = True
    debug_overlay: bool = False


class LuggagePipelineConfig(BaseModel):
    camera_id: str = "aboda_default"
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    dual_bg_hybrid: DualBGConfig = Field(default_factory=DualBGConfig)
    distance: DistanceConfig = Field(default_factory=DistanceConfig)
    state_machine: StateMachineConfig = Field(default_factory=StateMachineConfig)
    visualizer: VisualizerConfig = Field(default_factory=VisualizerConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "LuggagePipelineConfig":
        """Load and validate pipeline configuration from a YAML file."""
        with Path(path).open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.model_validate(raw)
