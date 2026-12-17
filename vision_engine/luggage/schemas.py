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


class BagState(str, Enum):
    """Deterministic spatio-temporal luggage lifecycle states."""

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

    @property
    def centroid(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

    @property
    def ground_point(self) -> tuple[float, float]:
        """Bottom-center pixel coordinate approximating floor contact."""
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, y2)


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
    conf: float = Field(default=0.30, ge=0.0, le=1.0)
    iou: float = Field(default=0.45, ge=0.0, le=1.0)
    imgsz: int = Field(default=640, gt=0)
    target_classes: list[int] = Field(default_factory=lambda: [0, 24, 26, 28])


class TrackerConfig(BaseModel):
    config: str = "botsort.yaml"
    persist: bool = True


class DualBGConfig(BaseModel):
    enable_dual_bg_hybrid: bool = False
    fast_learning_rate: float = Field(default=0.01, gt=0.0, le=1.0)
    slow_learning_rate: float = Field(default=0.00005, gt=0.0, le=1.0)
    history: int = Field(default=500, gt=0)
    var_threshold: float = Field(default=25.0, gt=0.0)
    min_area_px: int = Field(default=400, gt=0)
    max_area_px: int = Field(default=45000, gt=0)
    min_static_frames: int = Field(default=45, ge=1)
    iou_dedup_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    illumination_spike_ratio: float = Field(default=0.25, gt=0.0, le=1.0)
    illumination_adapt_frames: int = Field(default=60, ge=0)
    person_overlap_threshold: float = Field(default=0.35, ge=0.0, le=1.0)


class DistanceConfig(BaseModel):
    homography_path: Optional[str] = None
    pixels_per_meter: float = Field(default=45.0, gt=0.0)
    scale_mode: Literal["fixed", "person_height"] = "fixed"
    person_height_m: float = Field(default=1.70, gt=0.0)


class StateMachineConfig(BaseModel):
    owner_bind_radius_m: float = Field(default=3.5, gt=0.0)
    owner_bind_confirm_sec: float = Field(default=0.0, ge=0.0)
    max_drift_px: float = Field(default=15.0, ge=0.0)
    static_confirm_sec: float = Field(default=2.0, ge=0.0)
    owner_proximity_radius_m: float = Field(default=5.0, gt=0.0)
    abandon_threshold_sec: float = Field(default=30.0, gt=0.0)
    occlusion_grace_sec: float = Field(default=5.0, ge=0.0)
    reassoc_max_dist_px: float = Field(default=55.0, ge=0.0)
    max_track_lost_sec: float = Field(default=10.0, ge=0.0)
    duplicate_alert_radius_px: float = Field(default=65.0, ge=0.0)
    duplicate_alert_cooldown_sec: float = Field(default=45.0, ge=0.0)


class VisualizerConfig(BaseModel):
    show_person_boxes: bool = True
    show_tether_line: bool = True
    show_hud: bool = True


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
