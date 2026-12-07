"""
ByteTrack Tracker + Zone Risk Scoring + TTC Proxy.

Integrates ByteTrack for persistent track IDs, configurable polygon danger zones,
and a deterministic Time-to-Collision (TTC) proxy computed from bounding-box
area expansion rate + zone proximity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import cv2
import numpy as np

from visioncore.config import settings
from visioncore.perception.detector import Detection, FrameDetections


class RiskSeverity(str, Enum):
    """Risk severity levels."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

    def value_index(self) -> int:
        """Numeric index for comparison."""
        order = {
            RiskSeverity.LOW: 0,
            RiskSeverity.MEDIUM: 1,
            RiskSeverity.HIGH: 2,
            RiskSeverity.CRITICAL: 3,
        }
        return order[self]


@dataclass(frozen=True, slots=True)
class TrackState:
    """Kalman-filter-like track state (simplified)."""

    track_id: int
    bbox_xywh: tuple[float, float, float, float]  # x, y, w, h (center)
    velocity: tuple[float, float] = (0.0, 0.0)  # vx, vy in pixels/frame
    age: int = 0
    hits: int = 0
    time_since_update: int = 0
    history: tuple[tuple[float, float, float, float], ...] = field(default_factory=tuple)
    max_history: int = 30

    def __post_init__(self):
        # Ensure hits is at least 1 if we have history
        if self.history and self.hits == 0:
            object.__setattr__(self, "hits", 1)

    def predicted_bbox(self) -> tuple[float, float, float, float]:
        """Get predicted bbox for next frame."""
        x, y, w, h = self.bbox_xywh
        vx, vy = self.velocity
        return (x + vx, y + vy, w, h)

    def add_observation(self, bbox_xywh: tuple[float, float, float, float]) -> TrackState:
        """Create new state with observation."""
        x, y, w, h = self.bbox_xywh
        new_x, new_y, new_w, new_h = bbox_xywh

        vx = new_x - x
        vy = new_y - y

        new_history = self.history + (bbox_xywh,)
        if len(new_history) > self.max_history:
            new_history = new_history[-self.max_history :]

        return TrackState(
            track_id=self.track_id,
            bbox_xywh=bbox_xywh,
            velocity=(vx, vy),
            age=self.age + 1,
            hits=self.hits + 1,
            time_since_update=0,
            history=new_history,
            max_history=self.max_history,
        )

    def mark_missed(self) -> TrackState:
        """Create new state for missed detection."""
        return TrackState(
            track_id=self.track_id,
            bbox_xywh=self.predicted_bbox(),
            velocity=self.velocity,
            age=self.age + 1,
            hits=self.hits,
            time_since_update=self.time_since_update + 1,
            history=self.history,
            max_history=self.max_history,
        )


def iou_xywh(
    box1: tuple[float, float, float, float],
    box2: tuple[float, float, float, float],
) -> float:
    """Calculate IoU between two boxes in xywh format."""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    # Convert to xyxy
    b1_x1, b1_y1 = x1 - w1 / 2, y1 - h1 / 2
    b1_x2, b1_y2 = x1 + w1 / 2, y1 + h1 / 2
    b2_x1, b2_y1 = x2 - w2 / 2, y2 - h2 / 2
    b2_x2, b2_y2 = x2 + w2 / 2, y2 + h2 / 2

    # Intersection
    inter_x1 = max(b1_x1, b2_x1)
    inter_y1 = max(b1_y1, b2_y1)
    inter_x2 = min(b1_x2, b2_x2)
    inter_y2 = min(b1_y2, b2_y2)

    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0

    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area1 = w1 * h1
    area2 = w2 * h2
    union = area1 + area2 - inter_area

    return inter_area / union if union > 0 else 0.0


def point_in_polygon(point: tuple[float, float], polygon: list[tuple[float, float]]) -> bool:
    """Check if point is inside polygon using ray casting."""
    x, y = point
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        # Handle edge case: point on horizontal edge
        if y1 == y2 == y and min(x1, x2) <= x <= max(x1, x2):
            return True
        # Handle edge case: point on vertical edge
        if x1 == x2 == x and min(y1, y2) <= y <= max(y1, y2):
            return True
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1):
            inside = not inside
    return inside


def bbox_polygon_overlap(
    bbox_xywh: tuple[float, float, float, float],
    polygon: list[tuple[float, float]],
    image_shape: tuple[int, int],
) -> float:
    """Calculate overlap ratio between bbox and polygon (0-1)."""
    x, y, w, h = bbox_xywh
    h_img, w_img = image_shape

    # Convert normalized polygon to pixel coordinates
    poly_pixels = [(px * w_img, py * h_img) for px, py in polygon]

    # Sample points from bbox (corners + center)
    points = [
        (x - w / 2, y - h / 2),
        (x + w / 2, y - h / 2),
        (x - w / 2, y + h / 2),
        (x + w / 2, y + h / 2),
        (x, y),
    ]

    inside_count = sum(1 for p in points if point_in_polygon(p, poly_pixels))
    return inside_count / len(points)


class ByteTracker:
    """
    ByteTrack-inspired tracker for persistent VRU tracking.

    Uses two-stage association:
    1. High-confidence detections matched with tracks via IoU
    2. Low-confidence detections matched with unmatched tracks
    """

    def __init__(
        self,
        high_thresh: float = 0.6,
        low_thresh: float = 0.1,
        match_thresh: float = 0.8,
        track_buffer: int = 30,
        frame_rate: int = 30,
    ):
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.match_thresh = match_thresh
        self.track_buffer = track_buffer
        self.frame_rate = frame_rate

        self.tracks: dict[int, TrackState] = {}
        self.next_track_id = 1

    def update(self, detections: FrameDetections) -> dict[int, TrackState]:
        """Update tracker with new frame detections."""
        # Separate high/low confidence detections
        high_conf = [d for d in detections.detections if d.confidence >= self.high_thresh]
        low_conf = [d for d in detections.detections if d.confidence < self.high_thresh]

        # Get active tracks (time_since_update == 0)
        active_tracks = {tid: t for tid, t in self.tracks.items() if t.time_since_update == 0}

        # Stage 1: Match high-confidence detections with active tracks
        matched_tracks, unmatched_dets, unmatched_tracks = self._match(high_conf, active_tracks)

        # Update matched tracks
        for track_id, det in matched_tracks:
            self.tracks[track_id] = self.tracks[track_id].add_observation(det.bbox_xywh)

        # Stage 2: Match low-confidence to unmatched active tracks
        if low_conf and unmatched_tracks:
            low_active = {tid: self.tracks[tid] for tid in unmatched_tracks}
            matched_low, _, _ = self._match(low_conf, low_active)
            for track_id, det in matched_low:
                self.tracks[track_id] = self.tracks[track_id].add_observation(det.bbox_xywh)

        # Mark unmatched ACTIVE tracks as missed
        for track_id in unmatched_tracks:
            self.tracks[track_id] = self.tracks[track_id].mark_missed()

        # ALSO mark all previously missed tracks as missed again (increment time_since_update)
        for track_id, track in self.tracks.items():
            if track.time_since_update > 0:
                self.tracks[track_id] = track.mark_missed()

        # Create new tracks for unmatched high-conf detections
        for det in unmatched_dets:
            if det.confidence >= self.high_thresh:
                new_track = TrackState(
                    track_id=self.next_track_id,
                    bbox_xywh=det.bbox_xywh,
                    hits=1,  # First observation counts as hit
                )
                self.tracks[self.next_track_id] = new_track
                self.next_track_id += 1

        # Remove dead tracks
        dead_ids = [
            tid for tid, t in self.tracks.items() if t.time_since_update >= self.track_buffer
        ]
        for tid in dead_ids:
            del self.tracks[tid]

        return self.tracks

    def _match(
        self,
        detections: list[Detection],
        tracks: dict[int, TrackState],
    ) -> tuple[list[tuple[int, Detection]], list[Detection], list[int]]:
        """Hungarian matching via IoU (greedy approximation)."""
        if not detections or not tracks:
            return [], detections, list(tracks.keys())

        track_ids = list(tracks.keys())
        track_boxes = [tracks[tid].predicted_bbox() for tid in track_ids]
        det_boxes = [d.bbox_xywh for d in detections]

        # Build IoU matrix
        iou_matrix = np.zeros((len(detections), len(tracks)))
        for i, det_box in enumerate(det_boxes):
            for j, trk_box in enumerate(track_boxes):
                iou_matrix[i, j] = iou_xywh(det_box, trk_box)

        # Greedy matching
        matched_pairs = []
        matched_dets = set()
        matched_trks = set()

        # ByteTrack's match_thresh is a cost threshold, so acceptable IoU is 1 - cost.
        min_iou = 1.0 - self.match_thresh

        # Sort by IoU descending
        flat = [
            (iou_matrix[i, j], i, j) for i in range(len(detections)) for j in range(len(tracks))
        ]
        flat.sort(reverse=True)

        for iou, i, j in flat:
            if iou < min_iou:
                break
            if i in matched_dets or j in matched_trks:
                continue
            matched_pairs.append((track_ids[j], detections[i]))
            matched_dets.add(i)
            matched_trks.add(j)

        unmatched_dets = [detections[i] for i in range(len(detections)) if i not in matched_dets]
        unmatched_trks = [track_ids[j] for j in range(len(tracks)) if j not in matched_trks]

        return matched_pairs, unmatched_dets, unmatched_trks


def calculate_ttc_proxy(
    track: TrackState,
    image_shape: tuple[int, int],
    fps: float = 30.0,
) -> float | None:
    """
    Calculate TTC proxy from bounding box area expansion rate.

    TTC ≈ current_area / (d(area)/dt) = area / (area_change_per_frame * fps)
    """
    if len(track.history) < 3:
        return None

    # Use last N frames for robust estimate
    recent = track.history[-5:]
    areas = [w * h for _, _, w, h in recent]

    # Linear regression on area growth
    frames = np.arange(len(areas))
    if len(areas) < 2:
        return None

    slope = np.polyfit(frames, areas, 1)[0]  # area change per frame

    if slope <= 0:
        return float("inf")  # Not approaching

    current_area = areas[-1]
    ttc_frames = current_area / slope
    ttc_seconds = ttc_frames / fps

    # Cap at reasonable maximum
    return min(ttc_seconds, 30.0)


def classify_risk(
    ttc_sec: float | None,
    zone_overlap: float,
    danger_zone_polygon: list[tuple[float, float]] | None = None,
) -> RiskSeverity:
    """Classify risk severity based on TTC and zone overlap."""
    if ttc_sec is None or ttc_sec == float("inf"):
        ttc_sec = 100.0

    # Base risk from TTC
    if ttc_sec <= settings.risk.ttc_critical_sec:
        base_risk = RiskSeverity.CRITICAL
    elif ttc_sec <= settings.risk.ttc_high_sec:
        base_risk = RiskSeverity.HIGH
    elif ttc_sec <= settings.risk.ttc_medium_sec:
        base_risk = RiskSeverity.MEDIUM
    else:
        base_risk = RiskSeverity.LOW

    # Escalate if in danger zone
    if zone_overlap > 0.5:  # >50% overlap
        if base_risk == RiskSeverity.LOW:
            return RiskSeverity.MEDIUM
        elif base_risk == RiskSeverity.MEDIUM:
            return RiskSeverity.HIGH
        elif base_risk == RiskSeverity.HIGH:
            return RiskSeverity.CRITICAL

    return base_risk


@dataclass(frozen=True, slots=True)
class TrackRisk:
    """Risk assessment for a single track."""

    track_id: int
    vru_class: str
    ttc_sec: float | None
    zone_overlap: float
    severity: RiskSeverity
    bbox_xyxy: tuple[float, float, float, float]
    is_in_zone: bool


class RiskEngine:
    """Compute risk metrics for all active tracks."""

    def __init__(
        self,
        danger_zone: list[list[float]] | None = None,
        fps: float = 30.0,
    ):
        zone = danger_zone or settings.risk.danger_zone_polygon
        self.danger_zone = [(p[0], p[1]) for p in zone]
        self.fps = fps

    def assess_tracks(
        self,
        tracks: dict[int, TrackState],
        detections: FrameDetections,
        image_shape: tuple[int, int],
    ) -> list[TrackRisk]:
        """Assess risk for all active tracks."""
        # Build detection lookup
        det_by_class = {}
        for det in detections.detections:
            if det.class_id not in det_by_class:
                det_by_class[det.class_id] = []
            det_by_class[det.class_id].append(det)

        risks = []
        for track_id, track in tracks.items():
            if track.time_since_update > 0:
                continue  # Skip lost tracks

            # Find matching detection for class
            vru_class = "unknown"
            matched_det = None
            for class_id, dets in det_by_class.items():
                for det in dets:
                    if iou_xywh(det.bbox_xywh, track.bbox_xywh) > 0.3:
                        vru_class = (
                            settings.yolo.vru_class_names[
                                settings.yolo.vru_class_ids.index(class_id)
                            ]
                            if class_id in settings.yolo.vru_class_ids
                            else f"class_{class_id}"
                        )
                        matched_det = det
                        break
                if matched_det:
                    break

            # Calculate metrics
            ttc = calculate_ttc_proxy(track, image_shape, self.fps)
            overlap = bbox_polygon_overlap(track.bbox_xywh, self.danger_zone, image_shape)
            in_zone = overlap > 0.1
            severity = classify_risk(ttc, overlap, self.danger_zone)

            bbox = matched_det.bbox_xyxy if matched_det else self._xywh_to_xyxy(track.bbox_xywh)

            risks.append(
                TrackRisk(
                    track_id=track_id,
                    vru_class=vru_class,
                    ttc_sec=ttc,
                    zone_overlap=overlap,
                    severity=severity,
                    bbox_xyxy=bbox,
                    is_in_zone=in_zone,
                )
            )

        return risks

    @staticmethod
    def _xywh_to_xyxy(bbox: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        x, y, w, h = bbox
        return (x - w / 2, y - h / 2, x + w / 2, y + h / 2)


def draw_risk_annotations(
    frame: np.ndarray,
    risks: list[TrackRisk],
    danger_zone: list[tuple[float, float]] | None = None,
) -> np.ndarray:
    """Draw risk annotations on frame for visualization."""
    annotated = frame.copy()
    h, w = frame.shape[:2]

    # Draw danger zone
    zone = danger_zone or [(p[0], p[1]) for p in settings.risk.danger_zone_polygon]
    zone_pixels = np.array([(int(px * w), int(py * h)) for px, py in zone], dtype=np.int32)
    cv2.polylines(annotated, [zone_pixels], True, (0, 255, 255), 2)
    cv2.fillPoly(annotated, [zone_pixels], (0, 255, 255, 30))

    # Color map for severity
    colors = {
        RiskSeverity.LOW: (0, 255, 0),
        RiskSeverity.MEDIUM: (0, 255, 255),
        RiskSeverity.HIGH: (0, 165, 255),
        RiskSeverity.CRITICAL: (0, 0, 255),
    }

    for risk in risks:
        x1, y1, x2, y2 = map(int, risk.bbox_xyxy)
        color = colors[risk.severity]

        # Draw bbox
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        # Label
        ttc_str = f"{risk.ttc_sec:.1f}s" if risk.ttc_sec and risk.ttc_sec != float("inf") else "N/A"
        label = f"ID:{risk.track_id} {risk.vru_class} {risk.severity.value} TTC:{ttc_str}"
        cv2.putText(annotated, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    return annotated
