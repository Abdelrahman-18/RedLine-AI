"""End-to-end 4-stage Abandoned Luggage pipeline orchestrator (v2)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from vision_engine.luggage.detector_tracker import DetectorTracker
from vision_engine.luggage.distance_estimator import DistanceEstimator
from vision_engine.luggage.dual_bg import DualRateBackgroundSubtractor, FloorPatchVerifier
from vision_engine.luggage.roi import LuggageROIManager
from vision_engine.luggage.schemas import (
    BAG_CLASS_IDS,
    PERSON_CLASS_ID,
    AbandonedLuggageEvent,
    BagTrackSnapshot,
    Detection,
    LuggagePipelineConfig,
)
from vision_engine.luggage.state_machine import LuggageStateMachine
from vision_engine.luggage.visualizer import LuggageVisualizer


def pose_detections_to_luggage_persons(pose_detections: Sequence[object]) -> list[Detection]:
    """Convert TrackSafety PoseDetection objects into luggage person Detections with keypoints."""
    persons: list[Detection] = []
    for pd in pose_detections:
        persons.append(
            Detection(
                track_id=int(getattr(pd, "track_id")),
                class_id=PERSON_CLASS_ID,
                class_name="person",
                confidence=float(getattr(pd, "confidence")),
                bbox=tuple(getattr(pd, "bbox")),  # type: ignore[arg-type]
                source="yolo",
                keypoints=list(getattr(pd, "keypoints")),
            )
        )
    return persons


@dataclass
class PipelineFrameResult:
    annotated_frame: Optional[np.ndarray]
    detections: list[Detection]
    snapshots: list[BagTrackSnapshot]
    events: list[AbandonedLuggageEvent]
    inference_ms: float
    total_ms: float


class AbandonedLuggagePipeline:
    """Orchestrates detection/tracking, optional dual-BG hybrid, 5m state machine, and overlays."""

    def __init__(self, config: LuggagePipelineConfig) -> None:
        self.config = config
        self.detector_tracker = DetectorTracker(config.detector, config.tracker)
        self.distance_estimator = DistanceEstimator.from_config(config.distance)
        self.roi_manager = LuggageROIManager(
            monitored_polygon=config.dual_bg_hybrid.monitored_roi_polygon,
            exclusion_polygons=config.dual_bg_hybrid.exclusion_polygons,
            ref_size=config.dual_bg_hybrid.roi_ref_size,
        )
        self.dual_bg: Optional[DualRateBackgroundSubtractor] = (
            DualRateBackgroundSubtractor(config.dual_bg_hybrid, roi_manager=self.roi_manager)
            if config.dual_bg_hybrid.enable_dual_bg_hybrid
            else None
        )
        self.floor_verifier = FloorPatchVerifier()
        self.state_machine = LuggageStateMachine(
            config=config.state_machine,
            distance_estimator=self.distance_estimator,
            camera_id=config.camera_id,
        )
        self.visualizer = LuggageVisualizer(
            config=config.visualizer,
            abandon_threshold_sec=config.state_machine.abandon_threshold_sec,
        )
        self._last_yolo_bags: list[Detection] = []

    def reset(self, camera_id: Optional[str] = None) -> None:
        """Strictly reset tracker, perspective calibration, dual-BG, and state machine."""
        if camera_id is not None:
            self.config.camera_id = camera_id
        self.detector_tracker.reset_tracker()
        self.distance_estimator.reset_calibration()
        if self.dual_bg is not None:
            self.dual_bg.reset()
        self.floor_verifier.reset()
        self.state_machine.reset(camera_id=self.config.camera_id)
        self._last_yolo_bags.clear()

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp: float,
        draw: bool = True,
        external_persons: Optional[list[Detection]] = None,
        run_bag_detector: bool = True,
    ) -> PipelineFrameResult:
        """Process a single BGR frame through all enabled stages.

        When ``external_persons`` is provided (e.g. from ``TrackSafetyPipeline``),
        redundant person detection is skipped and ``DetectorTracker`` runs strictly
        on bag classes ``[24, 26, 28]`` (optionally frame-strided via ``run_bag_detector``).
        """
        t0 = time.perf_counter()
        frame_shape = (int(frame.shape[0]), int(frame.shape[1]))

        if external_persons is not None:
            # Shared-person concurrent mode: skip person inference, stride bag detector cleanly.
            if run_bag_detector:
                raw_bags, infer_ms = self.detector_tracker.track_frame(
                    frame, classes_override=sorted(BAG_CLASS_IDS)
                )
                self._last_yolo_bags = [d for d in raw_bags if d.class_id in BAG_CLASS_IDS]
            else:
                infer_ms = 0.0
            detections = list(external_persons) + list(self._last_yolo_bags)
            persons = external_persons
        else:
            # Standalone mode (ABODA / verify_luggage_clip / luggage-only camera)
            if run_bag_detector:
                detections, infer_ms = self.detector_tracker.track_frame(frame)
                self._last_yolo_bags = [d for d in detections if d.class_id in BAG_CLASS_IDS]
            else:
                detections, infer_ms = list(self._last_yolo_bags), 0.0
            persons = [d for d in detections if d.class_id == PERSON_CLASS_ID]

        # Update online perspective depth curve px_per_m(y) from upright commuters every frame.
        self.distance_estimator.observe_persons(persons)

        if self.dual_bg is not None:
            hybrid_dets = self.dual_bg.update(frame, detections)
            if hybrid_dets:
                detections = detections + hybrid_dets
        elif self.config.state_machine.enable_floor_pickup_check:
            self.floor_verifier.update(frame, detections)

        cached_bg_img: list[Optional[np.ndarray]] = []

        def _lazy_bg_diff(bbox: tuple[float, float, float, float]) -> Optional[float]:
            bg_img: Optional[np.ndarray] = None
            if self.dual_bg is not None:
                if not cached_bg_img:
                    cached_bg_img.append(self.dual_bg.get_background_image())
                bg_img = cached_bg_img[0]
            return self.floor_verifier.patch_diff_score(frame, bbox, bg_image=bg_img)

        bg_diff_fn = _lazy_bg_diff if self.config.state_machine.enable_floor_pickup_check else None
        roi_check_fn = (
            (lambda pt: self.roi_manager.is_point_monitored(pt, frame_shape))
            if self.roi_manager.has_zones
            else None
        )

        snapshots, events = self.state_machine.update(
            detections,
            timestamp=timestamp,
            frame=frame,
            bg_diff_fn=bg_diff_fn,
            roi_check_fn=roi_check_fn,
        )

        annotated = None
        if draw:
            mon_poly, ex_polys = self.roi_manager.get_polygons(frame_shape)
            annotated = self.visualizer.draw(
                frame=frame,
                detections=detections,
                snapshots=snapshots,
                camera_id=self.config.camera_id,
                inference_ms=infer_ms,
                avg_fps=self.detector_tracker.avg_fps,
                owner_proximity_radius_m=self.config.state_machine.owner_proximity_radius_m,
                monitored_polygon=mon_poly,
                exclusion_polygons=ex_polys,
            )

        total_ms = (time.perf_counter() - t0) * 1000.0
        return PipelineFrameResult(
            annotated_frame=annotated,
            detections=detections,
            snapshots=snapshots,
            events=events,
            inference_ms=infer_ms,
            total_ms=total_ms,
        )
