"""
Lightweight Pure-NumPy Multi-Object Tracker, Two-Tier Accident & Near-Miss Engine,
and 30-Frame Ring-Buffer Evidence Capture for VisionCore Portable Viva Mode.

Tier 1 (AMBER): NEAR_MISS — converging trajectories with TTC < threshold, OR
    rapid bounding-box expansion inside the forward roadway danger zone.
Tier 2 (RED):   ACCIDENT  — pairwise IoU overlap >= threshold PLUS at least one
    impact confirmation signal (velocity drop / deflection, fallen VRU aspect flip,
    or sustained stationary roadway overlap).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from uuid import uuid4

import cv2
import numpy as np

from visioncore.viva.onnx_detector import Detection, FrameDetections
from visioncore.viva.telemetry_analytics import (
    FaultAnalyzer,
    FaultAssessment,
    SpeedEstimator,
    TrackSpeedSnapshot,
)

SensitivityName = Literal["Strict", "Balanced", "High Sensitivity"]
AlertStatus = Literal["SAFE", "NEAR_MISS", "ACCIDENT"]
EventType = Literal["NEAR_MISS", "ACCIDENT"]
SeverityLevel = Literal["MEDIUM", "HIGH", "CRITICAL"]
LightingLevel = Literal["day", "dusk", "night"]


@dataclass(frozen=True, slots=True)
class RiskPreset:
    """Tunable threshold preset for sensitivity control in the UI."""

    name: SensitivityName
    conf_threshold: float
    ttc_threshold_sec: float
    near_miss_dist_factor: float
    expansion_rate_thresh: float
    collision_iou_thresh: float
    speed_drop_pct_thresh: float
    deflection_deg_thresh: float
    stationary_overlap_sec: float


SENSITIVITY_PRESETS: dict[str, RiskPreset] = {
    "Strict": RiskPreset(
        name="Strict",
        conf_threshold=0.42,
        ttc_threshold_sec=1.1,
        near_miss_dist_factor=1.15,
        expansion_rate_thresh=0.35,
        collision_iou_thresh=0.18,
        speed_drop_pct_thresh=0.58,
        deflection_deg_thresh=48.0,
        stationary_overlap_sec=1.2,
    ),
    "Balanced": RiskPreset(
        name="Balanced",
        conf_threshold=0.32,
        ttc_threshold_sec=1.5,
        near_miss_dist_factor=1.40,
        expansion_rate_thresh=0.22,
        collision_iou_thresh=0.12,
        speed_drop_pct_thresh=0.50,
        deflection_deg_thresh=40.0,
        stationary_overlap_sec=1.0,
    ),
    "High Sensitivity": RiskPreset(
        name="High Sensitivity",
        conf_threshold=0.24,
        ttc_threshold_sec=2.0,
        near_miss_dist_factor=1.75,
        expansion_rate_thresh=0.14,
        collision_iou_thresh=0.08,
        speed_drop_pct_thresh=0.40,
        deflection_deg_thresh=32.0,
        stationary_overlap_sec=0.7,
    ),
}

# Alias for convenience if caller passes "High"
SENSITIVITY_ALIASES: dict[str, SensitivityName] = {
    "strict": "Strict",
    "balanced": "Balanced",
    "high": "High Sensitivity",
    "high sensitivity": "High Sensitivity",
}


def resolve_preset(name: str) -> RiskPreset:
    """Resolve preset name (case-insensitive, supports 'High' alias)."""
    canonical = SENSITIVITY_ALIASES.get(name.strip().lower(), "Balanced")
    return SENSITIVITY_PRESETS[canonical]


# Normalized forward roadway / intersection danger corridor
DEFAULT_DANGER_ZONE_NORM: tuple[tuple[float, float], ...] = (
    (0.18, 0.45),
    (0.82, 0.45),
    (0.96, 0.98),
    (0.04, 0.98),
)


def bbox_iou_xyxy(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    """Compute Intersection-over-Union for two (x1, y1, x2, y2) boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 1e-6 else 0.0


def point_in_polygon(point: tuple[float, float], polygon: list[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon check."""
    x, y = point
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_inter = (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1
            if x < x_inter:
                inside = not inside
    return inside


def classify_lighting(frame_bgr: np.ndarray) -> tuple[LightingLevel, float]:
    """Classify frame lighting into day / dusk / night from mean luminance."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    lum = float(np.mean(gray))
    if lum >= 120.0:
        return "day", lum
    if lum >= 60.0:
        return "dusk", lum
    return "night", lum


@dataclass(frozen=True, slots=True)
class TrackPoint:
    """Single historical observation of a tracked object."""

    frame_idx: int
    timestamp_sec: float
    cx: float
    cy: float
    w: float
    h: float
    bbox_xyxy: tuple[float, float, float, float]
    vx: float
    vy: float


@dataclass
class Track:
    """Persistent multi-object track with 15-frame motion history."""

    track_id: int
    class_id: int
    class_name: str
    category: Literal["VRU", "VEHICLE"]
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    bbox_xywh: tuple[float, float, float, float]
    last_timestamp_sec: float
    vx: float = 0.0  # pixels/sec
    vy: float = 0.0  # pixels/sec
    hits: int = 1
    missed: int = 0
    max_speed_seen: float = 0.0
    history: deque[TrackPoint] = field(default_factory=lambda: deque(maxlen=15))

    @property
    def center(self) -> tuple[float, float]:
        return (self.bbox_xywh[0], self.bbox_xywh[1])

    @property
    def bottom_center(self) -> tuple[float, float]:
        return (self.bbox_xywh[0], self.bbox_xyxy[3])

    @property
    def area(self) -> float:
        return max(0.0, self.bbox_xywh[2]) * max(0.0, self.bbox_xywh[3])

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    @property
    def tag(self) -> str:
        return f"{self.class_name} #{self.track_id}"


class LightweightTracker:
    """Pure-NumPy IoU + centroid-velocity multi-object tracker with 15-frame history."""

    def __init__(self, max_missed: int = 8, ema_alpha: float = 0.45) -> None:
        self.max_missed = max_missed
        self.ema_alpha = ema_alpha
        self._next_id = 1
        self._tracks: dict[int, Track] = {}

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()

    def update(
        self,
        detections: tuple[Detection, ...] | list[Detection],
        frame_idx: int,
        timestamp_sec: float,
        default_dt: float = 1.0 / 30.0,
    ) -> list[Track]:
        """Match detections to active tracks and return currently visible tracks."""
        active_ids = list(self._tracks.keys())

        # Predict track centers at current timestamp
        predicted_boxes: dict[int, tuple[float, float, float, float]] = {}
        for tid in active_ids:
            tr = self._tracks[tid]
            dt = min(max(timestamp_sec - tr.last_timestamp_sec, default_dt), 0.5)
            pcx = tr.bbox_xywh[0] + tr.vx * dt
            pcy = tr.bbox_xywh[1] + tr.vy * dt
            pw, ph = tr.bbox_xywh[2], tr.bbox_xywh[3]
            predicted_boxes[tid] = (
                pcx - pw / 2.0,
                pcy - ph / 2.0,
                pcx + pw / 2.0,
                pcy + ph / 2.0,
            )

        # Build candidate association pairs sorted by score descending
        pairs: list[tuple[float, int, int]] = []
        for tid in active_ids:
            tr = self._tracks[tid]
            pbox = predicted_boxes[tid]
            pcx = (pbox[0] + pbox[2]) * 0.5
            pcy = (pbox[1] + pbox[3]) * 0.5
            diag = math.hypot(tr.bbox_xywh[2], tr.bbox_xywh[3])

            for di, det in enumerate(detections):
                if det.category != tr.category:
                    continue
                iou = bbox_iou_xyxy(pbox, det.bbox_xyxy)
                dist = math.hypot(det.center[0] - pcx, det.center[1] - pcy)
                max_dist = max(diag * 0.90, 55.0)
                if iou < 0.14 and not (det.class_id == tr.class_id and dist <= max_dist):
                    continue
                # For cross-class vehicle wobble (e.g. car vs truck), require solid IoU
                if det.class_id != tr.class_id and iou < 0.40:
                    continue

                dist_score = max(0.0, 1.0 - dist / max_dist)
                class_bonus = 0.08 if det.class_id == tr.class_id else 0.0
                score = iou + 0.35 * dist_score + class_bonus
                pairs.append((score, tid, di))

        pairs.sort(key=lambda item: item[0], reverse=True)
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        for _, tid, di in pairs:
            if tid in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets.add(di)
            self._update_track(
                self._tracks[tid], detections[di], frame_idx, timestamp_sec, default_dt
            )

        # Age unmatched tracks
        to_delete: list[int] = []
        for tid in active_ids:
            if tid not in matched_tracks:
                tr = self._tracks[tid]
                tr.missed += 1
                if tr.missed > self.max_missed:
                    to_delete.append(tid)
        for tid in to_delete:
            del self._tracks[tid]

        # Spawn tracks for unmatched detections
        for di, det in enumerate(detections):
            if di in matched_dets:
                continue
            tid = self._next_id
            self._next_id += 1
            tr = Track(
                track_id=tid,
                class_id=det.class_id,
                class_name=det.class_name,
                category=det.category,
                confidence=det.confidence,
                bbox_xyxy=det.bbox_xyxy,
                bbox_xywh=det.bbox_xywh,
                last_timestamp_sec=timestamp_sec,
            )
            tr.history.append(
                TrackPoint(
                    frame_idx=frame_idx,
                    timestamp_sec=timestamp_sec,
                    cx=det.center[0],
                    cy=det.center[1],
                    w=det.bbox_xywh[2],
                    h=det.bbox_xywh[3],
                    bbox_xyxy=det.bbox_xyxy,
                    vx=0.0,
                    vy=0.0,
                )
            )
            self._tracks[tid] = tr

        return [tr for tr in self._tracks.values() if tr.missed == 0]

    def _update_track(
        self,
        tr: Track,
        det: Detection,
        frame_idx: int,
        timestamp_sec: float,
        default_dt: float,
    ) -> None:
        dt = timestamp_sec - tr.last_timestamp_sec
        if dt <= 1e-4:
            dt = default_dt

        raw_vx = (det.center[0] - tr.bbox_xywh[0]) / dt
        raw_vy = (det.center[1] - tr.bbox_xywh[1]) / dt

        if tr.hits == 1:
            vx, vy = raw_vx, raw_vy
        else:
            a = self.ema_alpha
            vx = a * raw_vx + (1.0 - a) * tr.vx
            vy = a * raw_vy + (1.0 - a) * tr.vy

        # Keep class label of higher-confidence observation when car/truck flickers
        if det.class_id == tr.class_id or det.confidence > tr.confidence + 0.08:
            tr.class_id = det.class_id
            tr.class_name = det.class_name

        tr.confidence = det.confidence
        tr.bbox_xyxy = det.bbox_xyxy
        tr.bbox_xywh = det.bbox_xywh
        tr.last_timestamp_sec = timestamp_sec
        tr.vx = vx
        tr.vy = vy
        tr.hits += 1
        tr.missed = 0
        tr.max_speed_seen = max(tr.max_speed_seen, math.hypot(vx, vy))

        tr.history.append(
            TrackPoint(
                frame_idx=frame_idx,
                timestamp_sec=timestamp_sec,
                cx=det.center[0],
                cy=det.center[1],
                w=det.bbox_xywh[2],
                h=det.bbox_xywh[3],
                bbox_xyxy=det.bbox_xyxy,
                vx=vx,
                vy=vy,
            )
        )


@dataclass(frozen=True, slots=True)
class PairAlert:
    """Detected near-miss or collision alert for one or two tracks."""

    event_type: EventType
    severity: SeverityLevel
    pair_key: str
    track_ids: tuple[int, ...]
    involved_objects: tuple[str, ...]
    min_ttc_sec: float | None
    overlap_iou: float
    speed_drop_pct: float
    deflection_deg: float
    risk_score: int
    reason: str


@dataclass(frozen=True, slots=True)
class PendingIncident:
    """Newly triggered incident waiting for screenshot persistence."""

    event_id: str
    event_type: EventType
    severity: SeverityLevel
    video_timestamp_sec: float
    frame_idx: int
    pair_key: str
    involved_objects: list[str]
    min_ttc_sec: float | None
    overlap_iou: float
    speed_drop_pct: float
    risk_score: int
    lighting: LightingLevel
    summary_text: str
    involved_speeds_kmh: dict[str, float] = field(default_factory=dict)
    max_impact_speed_kmh: float = 0.0
    faulty_party: str = ""
    affected_party: str = ""
    fault_confidence: str = ""
    fault_score: int = 0
    fault_reason: str = ""
    fault_disclaimer: str = (
        "Preliminary computer-vision heuristic estimate based on monocular trajectory & speed."
    )


@dataclass(frozen=True, slots=True)
class FrameSafetyAssessment:
    """Complete per-frame output from RiskEngine for HUD overlay and evidence capture."""

    frame_idx: int
    timestamp_sec: float
    status: AlertStatus
    risk_score: int
    lighting: LightingLevel
    mean_luminance: float
    vru_count: int
    vehicle_count: int
    tracks: tuple[Track, ...]
    danger_zone_px: tuple[tuple[int, int], ...]
    near_misses: tuple[PairAlert, ...]
    accidents: tuple[PairAlert, ...]
    triggered_incidents: tuple[PendingIncident, ...]
    track_speeds_kmh: dict[int, float] = field(default_factory=dict)
    max_scene_speed_kmh: float = 0.0
    px_per_meter: float = 12.0
    active_fault: FaultAssessment | None = None


@dataclass
class _OverlapTrackerState:
    first_overlap_t: float
    last_overlap_t: float
    max_speed_before_or_during: float


class RiskEngine:
    """
    Two-tier accident and near-miss risk engine with per-pair cooldown deduplication.
    """

    def __init__(
        self,
        preset_name: str = "Balanced",
        fps: float = 30.0,
        near_miss_cooldown_sec: float = 7.0,
        accident_cooldown_sec: float = 8.0,
        manual_px_per_meter: float | None = None,
    ) -> None:
        self.preset: RiskPreset = resolve_preset(preset_name)
        self.fps = max(float(fps), 1.0)
        self.near_miss_cooldown_sec = near_miss_cooldown_sec
        self.accident_cooldown_sec = accident_cooldown_sec
        self.tracker = LightweightTracker()
        self.speed_estimator = SpeedEstimator(manual_px_per_meter=manual_px_per_meter)
        self.fault_analyzer = FaultAnalyzer()
        self._pair_overlap_state: dict[str, _OverlapTrackerState] = {}
        self._last_alert_time: dict[tuple[str, EventType], float] = {}
        self._near_miss_streak: dict[str, int] = {}

    def set_preset(self, preset_name: str) -> None:
        self.preset = resolve_preset(preset_name)

    def set_manual_calibration(self, px_per_meter: float | None) -> None:
        self.speed_estimator.set_manual_calibration(px_per_meter)

    def reset(self, fps: float | None = None) -> None:
        if fps is not None:
            self.fps = max(float(fps), 1.0)
        self.tracker.reset()
        self.speed_estimator.reset()
        self._pair_overlap_state.clear()
        self._last_alert_time.clear()
        self._near_miss_streak.clear()

    def _assess_alert_fault(
        self,
        alert: PairAlert,
        track_map: dict[int, Track],
        speed_snaps: dict[int, TrackSpeedSnapshot],
    ) -> FaultAssessment | None:
        if len(alert.track_ids) == 2:
            t1 = track_map.get(alert.track_ids[0])
            t2 = track_map.get(alert.track_ids[1])
            if t1 is not None and t2 is not None:
                return self.fault_analyzer.assess_pair(
                    t1, t2, speeds=speed_snaps, event_type=alert.event_type
                )
        elif len(alert.track_ids) == 1:
            t1 = track_map.get(alert.track_ids[0])
            if t1 is not None:
                return self.fault_analyzer.assess_single_zone_hazard(t1, speeds=speed_snaps)
        return None

    @staticmethod
    def _danger_zone_points(frame_shape: tuple[int, ...]) -> list[tuple[int, int]]:
        h, w = frame_shape[:2]
        return [(int(round(px * w)), int(round(py * h))) for px, py in DEFAULT_DANGER_ZONE_NORM]

    @staticmethod
    def _motion_impact_metrics(track: Track, frame_h: int) -> tuple[float, float]:
        """Return (speed_drop_pct [0..1], deflection_deg [0..180]) from net displacement."""
        pts = list(track.history)
        if len(pts) < 6:
            return 0.0, 0.0

        prev_slice = pts[-10:-3] if len(pts) >= 7 else pts[:-3]
        curr_slice = pts[-3:]
        if len(prev_slice) < 2 or len(curr_slice) < 2:
            return 0.0, 0.0

        dt_prev = max(prev_slice[-1].timestamp_sec - prev_slice[0].timestamp_sec, 1e-3)
        dt_curr = max(curr_slice[-1].timestamp_sec - curr_slice[0].timestamp_sec, 1e-3)

        pvx = (prev_slice[-1].cx - prev_slice[0].cx) / dt_prev
        pvy = (prev_slice[-1].cy - prev_slice[0].cy) / dt_prev
        cvx = (curr_slice[-1].cx - curr_slice[0].cx) / dt_curr
        cvy = (curr_slice[-1].cy - curr_slice[0].cy) / dt_curr

        prev_speed = math.hypot(pvx, pvy)
        curr_speed = math.hypot(cvx, cvy)

        min_moving = max(45.0, 0.07 * frame_h)
        if prev_speed < min_moving:
            return 0.0, 0.0

        speed_drop = max(0.0, (prev_speed - curr_speed) / prev_speed)

        deflection_deg = 0.0
        if curr_speed >= max(15.0, 0.025 * frame_h):
            cos_theta = (pvx * cvx + pvy * cvy) / (prev_speed * curr_speed)
            cos_theta = max(-1.0, min(1.0, cos_theta))
            deflection_deg = math.degrees(math.acos(cos_theta))

        return speed_drop, deflection_deg

    @staticmethod
    def _vru_fallen_horizontal(track: Track) -> bool:
        """Check whether a pedestrian or rider box flipped horizontal (width > height * 1.15)."""
        if track.category != "VRU":
            return False
        _, _, w, h = track.bbox_xywh
        if h <= 1e-6 or w <= h * 1.15:
            return False
        if track.class_name == "person":
            return True
        if len(track.history) >= 4:
            early = track.history[0]
            early_ratio = early.w / max(early.h, 1.0)
            curr_ratio = w / h
            return early_ratio <= 1.05 or curr_ratio >= early_ratio * 1.35
        return False

    def _projected_collision_check(
        self,
        t1: Track,
        t2: Track,
        frame_area: float,
        frame_h: int,
    ) -> PairAlert | None:
        """Tier 1 check: converging trajectories with TTC < preset threshold."""
        if t1.hits < 4 or t2.hits < 4:
            return None
        is_vru_pair = t1.category == "VRU" or t2.category == "VRU"
        min_area_frac = 0.0012 if is_vru_pair else 0.0025
        if min(t1.area, t2.area) < min_area_frac * frame_area:
            return None

        dp_x = t2.center[0] - t1.center[0]
        dp_y = t2.center[1] - t1.center[1]
        dist_now = math.hypot(dp_x, dp_y)
        dv_x = t2.vx - t1.vx
        dv_y = t2.vy - t1.vy

        rel_speed_sq = dv_x * dv_x + dv_y * dv_y
        rel_speed = math.sqrt(rel_speed_sq)
        min_rel_speed = max(32.0, 0.05 * frame_h)
        if rel_speed < min_rel_speed:
            return None

        dot = dp_x * dv_x + dp_y * dv_y
        if dot >= 0.0:
            return None  # Moving apart or parallel

        # Radial closing speed along line connecting centers
        radial_closing = -dot / max(dist_now, 1.0)
        if radial_closing < min_rel_speed * 0.7:
            return None

        t_cpa = -dot / rel_speed_sq
        horizon = self.preset.ttc_threshold_sec
        if t_cpa > horizon or t_cpa < 0.0:
            return None

        cpa_dx = dp_x + dv_x * t_cpa
        cpa_dy = dp_y + dv_y * t_cpa
        d_cpa = math.hypot(cpa_dx, cpa_dy)

        size1 = max(t1.bbox_xywh[2], t1.bbox_xywh[3])
        size2 = max(t2.bbox_xywh[2], t2.bbox_xywh[3])
        d_thresh = 0.5 * (size1 * 0.55 + size2 * 0.55) * self.preset.near_miss_dist_factor

        projected_overlap = False
        earliest_ttc = t_cpa
        for step_frac in (0.25, 0.5, 0.75, 1.0):
            dt = max(0.05, t_cpa * step_frac)
            b1 = (
                t1.bbox_xyxy[0] + t1.vx * dt,
                t1.bbox_xyxy[1] + t1.vy * dt,
                t1.bbox_xyxy[2] + t1.vx * dt,
                t1.bbox_xyxy[3] + t1.vy * dt,
            )
            b2 = (
                t2.bbox_xyxy[0] + t2.vx * dt,
                t2.bbox_xyxy[1] + t2.vy * dt,
                t2.bbox_xyxy[2] + t2.vx * dt,
                t2.bbox_xyxy[3] + t2.vy * dt,
            )
            if bbox_iou_xyxy(b1, b2) > 0.03:
                projected_overlap = True
                earliest_ttc = min(earliest_ttc, dt)
                break

        if not projected_overlap and d_cpa > d_thresh:
            return None

        ttc = max(0.05, round(earliest_ttc, 2))
        closeness = max(0.0, 1.0 - ttc / horizon)
        risk_score = int(min(79, max(48, round(48 + closeness * 30))))
        severity: SeverityLevel = "HIGH" if ttc <= 1.0 else "MEDIUM"
        pair_key = f"pair:{min(t1.track_id, t2.track_id)}:{max(t1.track_id, t2.track_id)}"
        iou_now = bbox_iou_xyxy(t1.bbox_xyxy, t2.bbox_xyxy)

        return PairAlert(
            event_type="NEAR_MISS",
            severity=severity,
            pair_key=pair_key,
            track_ids=(t1.track_id, t2.track_id),
            involved_objects=(t1.tag, t2.tag),
            min_ttc_sec=ttc,
            overlap_iou=round(iou_now, 3),
            speed_drop_pct=0.0,
            deflection_deg=0.0,
            risk_score=risk_score,
            reason=f"Converging trajectories (TTC {ttc:.2f}s)",
        )

    def _danger_zone_expansion_check(
        self,
        tr: Track,
        danger_poly: list[tuple[float, float]],
        frame_area: float,
    ) -> PairAlert | None:
        """Tier 1 check: object in forward danger zone closing fast via area expansion."""
        if len(tr.history) < 4 or tr.area < 0.004 * frame_area:
            return None

        in_zone = point_in_polygon(tr.bottom_center, danger_poly) or point_in_polygon(
            tr.center, danger_poly
        )
        if not in_zone:
            return None

        pts = list(tr.history)
        ref = pts[max(0, len(pts) - 5)]
        dt = tr.last_timestamp_sec - ref.timestamp_sec
        if dt <= 0.05:
            return None

        ref_area = max(ref.w * ref.h, 1.0)
        area_ratio = tr.area / ref_area
        expansion_pct = area_ratio - 1.0
        if expansion_pct < self.preset.expansion_rate_thresh:
            return None

        scale_ratio = math.sqrt(area_ratio)
        if scale_ratio <= 1.02:
            return None

        ttc_expand = dt / (scale_ratio - 1.0)
        if ttc_expand >= self.preset.ttc_threshold_sec:
            return None

        ttc = max(0.05, round(ttc_expand, 2))
        risk_score = int(min(78, max(50, round(50 + min(expansion_pct, 0.8) * 35))))
        severity: SeverityLevel = "HIGH" if ttc <= 1.0 else "MEDIUM"

        return PairAlert(
            event_type="NEAR_MISS",
            severity=severity,
            pair_key=f"zone:{tr.track_id}",
            track_ids=(tr.track_id,),
            involved_objects=(tr.tag,),
            min_ttc_sec=ttc,
            overlap_iou=0.0,
            speed_drop_pct=0.0,
            deflection_deg=0.0,
            risk_score=risk_score,
            reason=f"Rapid dashcam closing in danger zone (+{expansion_pct:.0%} area, TTC {ttc:.2f}s)",
        )

    def _collision_check(
        self,
        t1: Track,
        t2: Track,
        timestamp_sec: float,
        danger_poly: list[tuple[float, float]],
        frame_area: float,
        frame_h: int,
    ) -> PairAlert | None:
        """Tier 2 check: pairwise overlap IoU >= thresh PLUS >=1 physical impact signal."""
        pair_key = f"pair:{min(t1.track_id, t2.track_id)}:{max(t1.track_id, t2.track_id)}"
        iou = bbox_iou_xyxy(t1.bbox_xyxy, t2.bbox_xyxy)

        is_vru_pair = t1.category == "VRU" or t2.category == "VRU"
        min_area_frac = 0.0010 if is_vru_pair else 0.0020
        if (
            iou < self.preset.collision_iou_thresh
            or min(t1.area, t2.area) < min_area_frac * frame_area
        ):
            self._pair_overlap_state.pop(pair_key, None)
            return None

        # Require established tracks unless VRU fall aspect flip is evident
        if min(t1.hits, t2.hits) < 5 and not (
            self._vru_fallen_horizontal(t1) or self._vru_fallen_horizontal(t2)
        ):
            return None

        # Update persistent overlap timer for Signal 3
        state = self._pair_overlap_state.get(pair_key)
        curr_max_speed = max(t1.speed, t2.speed, t1.max_speed_seen, t2.max_speed_seen)
        if state is None:
            state = _OverlapTrackerState(
                first_overlap_t=timestamp_sec,
                last_overlap_t=timestamp_sec,
                max_speed_before_or_during=curr_max_speed,
            )
            self._pair_overlap_state[pair_key] = state
        else:
            state.last_overlap_t = timestamp_sec
            state.max_speed_before_or_during = max(state.max_speed_before_or_during, curr_max_speed)

        overlap_dur = timestamp_sec - state.first_overlap_t

        # Signal 1: sudden velocity drop (>=50%) or sharp trajectory deflection (>=40 deg)
        drop1, defl1 = self._motion_impact_metrics(t1, frame_h)
        drop2, defl2 = self._motion_impact_metrics(t2, frame_h)
        max_drop = max(drop1, drop2)
        max_defl = max(defl1, defl2)
        sig_kinematic = (
            max_drop >= self.preset.speed_drop_pct_thresh
            or max_defl >= self.preset.deflection_deg_thresh
        )

        # Signal 2: pedestrian/rider box aspect ratio flips horizontal (width > height * 1.15)
        sig_fall = self._vru_fallen_horizontal(t1) or self._vru_fallen_horizontal(t2)

        # Signal 3: colliding pair stays overlapped & stationary in roadway >= 1.0s
        in_roadway = point_in_polygon(t1.bottom_center, danger_poly) or point_in_polygon(
            t2.bottom_center, danger_poly
        )
        both_slow = max(t1.speed, t2.speed) <= max(25.0, 0.035 * frame_h)
        had_prior_motion = state.max_speed_before_or_during >= max(42.0, 0.06 * frame_h)
        sig_stationary = (
            in_roadway
            and both_slow
            and had_prior_motion
            and overlap_dur >= self.preset.stationary_overlap_sec
        )

        signals: list[str] = []
        if max_drop >= self.preset.speed_drop_pct_thresh:
            signals.append(f"deceleration {max_drop:.0%}")
        if max_defl >= self.preset.deflection_deg_thresh:
            signals.append(f"deflection {max_defl:.0f}deg")
        if sig_fall:
            signals.append("VRU fall aspect flip")
        if sig_stationary:
            signals.append(f"stationary roadway overlap {overlap_dur:.1f}s")

        if not (sig_kinematic or sig_fall or sig_stationary):
            return None

        sig_count = int(sig_kinematic) + int(sig_fall) + int(sig_stationary)
        risk_score = int(min(100, round(80 + min(iou, 0.5) * 20 + sig_count * 5)))
        severity: SeverityLevel = (
            "CRITICAL"
            if (t1.category == "VRU" or t2.category == "VRU" or sig_count >= 2)
            else "HIGH"
        )

        return PairAlert(
            event_type="ACCIDENT",
            severity=severity,
            pair_key=pair_key,
            track_ids=(t1.track_id, t2.track_id),
            involved_objects=(t1.tag, t2.tag),
            min_ttc_sec=0.0,
            overlap_iou=round(iou, 3),
            speed_drop_pct=round(max_drop * 100.0, 1),
            deflection_deg=round(max_defl, 1),
            risk_score=risk_score,
            reason=f"Overlap IoU {iou:.2f} + {', '.join(signals)}",
        )

    def _should_emit_incident(self, pair_key: str, event_type: EventType, t_sec: float) -> bool:
        """Per-pair cooldown deduplication; ACCIDENT overrides NEAR_MISS cooldown."""
        if event_type == "NEAR_MISS":
            acc_t = self._last_alert_time.get((pair_key, "ACCIDENT"))
            if acc_t is not None and (t_sec - acc_t) < self.accident_cooldown_sec:
                return False
            nm_t = self._last_alert_time.get((pair_key, "NEAR_MISS"))
            if nm_t is not None and (t_sec - nm_t) < self.near_miss_cooldown_sec:
                return False
            self._last_alert_time[(pair_key, "NEAR_MISS")] = t_sec
            return True

        acc_t = self._last_alert_time.get((pair_key, "ACCIDENT"))
        if acc_t is not None and (t_sec - acc_t) < self.accident_cooldown_sec:
            return False
        self._last_alert_time[(pair_key, "ACCIDENT")] = t_sec
        return True

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_detections: FrameDetections,
    ) -> FrameSafetyAssessment:
        """Update tracker and run two-tier accident & near-miss assessment."""
        h, w = frame_bgr.shape[:2]
        frame_area = float(max(1, h * w))
        danger_px = self._danger_zone_points(frame_bgr.shape)
        danger_poly = [(float(x), float(y)) for x, y in danger_px]

        lighting, mean_lum = classify_lighting(frame_bgr)
        tracks = self.tracker.update(
            frame_detections.detections,
            frame_idx=frame_detections.frame_idx,
            timestamp_sec=frame_detections.timestamp_sec,
            default_dt=1.0 / self.fps,
        )
        speed_snaps = self.speed_estimator.update(
            tracks, timestamp_sec=frame_detections.timestamp_sec
        )
        track_speeds_kmh = {tid: snap.current_speed_kmh for tid, snap in speed_snaps.items()}
        track_map = {tr.track_id: tr for tr in tracks}
        stable_speeds = [spd for tid, spd in track_speeds_kmh.items() if track_map[tid].hits >= 3]
        max_scene_speed_kmh = round(max(stable_speeds, default=0.0), 1)

        # Clean up overlap timers for disappeared tracks
        active_id_set = {tr.track_id for tr in tracks}
        stale_keys = []
        for pk in self._pair_overlap_state:
            parts = pk.split(":")
            if len(parts) == 3 and (
                int(parts[1]) not in active_id_set or int(parts[2]) not in active_id_set
            ):
                stale_keys.append(pk)
        for pk in stale_keys:
            self._pair_overlap_state.pop(pk, None)

        accidents: list[PairAlert] = []
        raw_near_misses: list[PairAlert] = []
        accident_pair_keys: set[str] = set()

        # Pairwise checks: Vehicle-VRU or Vehicle-Vehicle
        n = len(tracks)
        for i in range(n):
            for j in range(i + 1, n):
                t1, t2 = tracks[i], tracks[j]
                if t1.category == "VRU" and t2.category == "VRU":
                    continue  # VRU-VRU ignored unless vehicle involved

                acc = self._collision_check(
                    t1, t2, frame_detections.timestamp_sec, danger_poly, frame_area, h
                )
                if acc is not None:
                    accidents.append(acc)
                    accident_pair_keys.add(acc.pair_key)
                    continue

                nm = self._projected_collision_check(t1, t2, frame_area, h)
                if nm is not None:
                    raw_near_misses.append(nm)

        # Single-object danger-zone rapid expansion checks (dashcam closing fast)
        for tr in tracks:
            if any(tr.track_id in a.track_ids for a in accidents):
                continue
            zone_nm = self._danger_zone_expansion_check(tr, danger_poly, frame_area)
            if zone_nm is not None:
                raw_near_misses.append(zone_nm)

        # Persistence filter: require >=2 consecutive detections in Strict/Balanced to cut flicker
        min_streak = 1 if self.preset.name == "High Sensitivity" else 2
        active_nm_keys = {
            nm.pair_key for nm in raw_near_misses if nm.pair_key not in accident_pair_keys
        }
        for pk in list(self._near_miss_streak.keys()):
            if pk not in active_nm_keys:
                del self._near_miss_streak[pk]
        for pk in active_nm_keys:
            self._near_miss_streak[pk] = self._near_miss_streak.get(pk, 0) + 1

        near_misses = [
            nm
            for nm in raw_near_misses
            if nm.pair_key not in accident_pair_keys
            and self._near_miss_streak.get(nm.pair_key, 0) >= min_streak
        ]

        # Overall status & 0-100 risk score
        if accidents:
            status: AlertStatus = "ACCIDENT"
            risk_score = max(a.risk_score for a in accidents)
        elif near_misses:
            status = "NEAR_MISS"
            risk_score = max(nm.risk_score for nm in near_misses)
        else:
            status = "SAFE"
            zone_occupancy = sum(
                1
                for tr in tracks
                if point_in_polygon(tr.bottom_center, danger_poly)
                or point_in_polygon(tr.center, danger_poly)
            )
            risk_score = min(30, zone_occupancy * 8)

        primary_alert = accidents[0] if accidents else (near_misses[0] if near_misses else None)
        active_fault = (
            self._assess_alert_fault(primary_alert, track_map, speed_snaps)
            if primary_alert is not None
            else None
        )

        # Build deduplicated PendingIncident triggers
        triggered: list[PendingIncident] = []
        for alert in [*accidents, *near_misses]:
            if not self._should_emit_incident(
                alert.pair_key, alert.event_type, frame_detections.timestamp_sec
            ):
                continue
            prefix = "acc" if alert.event_type == "ACCIDENT" else "nm"
            event_id = f"viva_{prefix}_{frame_detections.frame_idx:05d}_{uuid4().hex[:6]}"
            objs_str = " and ".join(alert.involved_objects)
            ttc_part = (
                f" | Min TTC {alert.min_ttc_sec:.2f}s" if alert.min_ttc_sec is not None else ""
            )
            fault = self._assess_alert_fault(alert, track_map, speed_snaps)
            fault_part = (
                f" Likely faulty party: {fault.faulty_party} ({fault.confidence} confidence, "
                f"max est. speed {fault.max_impact_speed_kmh:.0f} km/h)."
                if fault is not None
                else ""
            )
            summary = (
                f"{'Collision detected' if alert.event_type == 'ACCIDENT' else 'Near-miss risk'} "
                f"involving {objs_str} at {frame_detections.timestamp_sec:.1f}s "
                f"({lighting} lighting). {alert.reason}{ttc_part}.{fault_part}"
            )
            triggered.append(
                PendingIncident(
                    event_id=event_id,
                    event_type=alert.event_type,
                    severity=alert.severity,
                    video_timestamp_sec=round(frame_detections.timestamp_sec, 2),
                    frame_idx=frame_detections.frame_idx,
                    pair_key=alert.pair_key,
                    involved_objects=list(alert.involved_objects),
                    min_ttc_sec=alert.min_ttc_sec,
                    overlap_iou=alert.overlap_iou,
                    speed_drop_pct=alert.speed_drop_pct,
                    risk_score=alert.risk_score,
                    lighting=lighting,
                    summary_text=summary,
                    involved_speeds_kmh=(fault.involved_speeds_kmh if fault is not None else {}),
                    max_impact_speed_kmh=(fault.max_impact_speed_kmh if fault is not None else 0.0),
                    faulty_party=(fault.faulty_party if fault is not None else ""),
                    affected_party=(fault.affected_party if fault is not None else ""),
                    fault_confidence=(fault.confidence if fault is not None else ""),
                    fault_score=(fault.fault_score if fault is not None else 0),
                    fault_reason=(fault.reason if fault is not None else ""),
                    fault_disclaimer=(
                        fault.disclaimer
                        if fault is not None
                        else "Preliminary computer-vision heuristic estimate based on monocular trajectory & speed."
                    ),
                )
            )

        vru_count = sum(1 for tr in tracks if tr.category == "VRU")
        vehicle_count = sum(1 for tr in tracks if tr.category == "VEHICLE")

        return FrameSafetyAssessment(
            frame_idx=frame_detections.frame_idx,
            timestamp_sec=frame_detections.timestamp_sec,
            status=status,
            risk_score=risk_score,
            lighting=lighting,
            mean_luminance=round(mean_lum, 1),
            vru_count=vru_count,
            vehicle_count=vehicle_count,
            tracks=tuple(tracks),
            danger_zone_px=tuple(danger_px),
            near_misses=tuple(near_misses),
            accidents=tuple(accidents),
            triggered_incidents=tuple(triggered),
            track_speeds_kmh=track_speeds_kmh,
            max_scene_speed_kmh=max_scene_speed_kmh,
            px_per_meter=round(self.speed_estimator.effective_px_per_meter, 2),
            active_fault=active_fault,
        )


@dataclass(frozen=True, slots=True)
class BufferedFrame:
    frame_idx: int
    timestamp_sec: float
    annotated_bgr: np.ndarray


@dataclass
class _PendingPostCapture:
    event_id: str
    peak_time_sec: float
    target_time_sec: float
    frames_remaining: int
    post_path: Path


class EvidenceRingBuffer:
    """
    30-frame ring buffer that saves pre-, peak-, and asynchronous post-impact
    annotated JPEG screenshots into artifacts/viva_evidence/<event_id>/.
    """

    def __init__(
        self,
        evidence_root: str | Path = "artifacts/viva_evidence",
        maxlen: int = 30,
    ) -> None:
        self.evidence_root = Path(evidence_root)
        self.evidence_root.mkdir(parents=True, exist_ok=True)
        self.ring: deque[BufferedFrame] = deque(maxlen=maxlen)
        self._pending_post: list[_PendingPostCapture] = []

    def reset(self) -> None:
        self.ring.clear()
        self._pending_post.clear()

    @staticmethod
    def _stamp_corner_badge(
        frame_bgr: np.ndarray, text: str, color: tuple[int, int, int]
    ) -> np.ndarray:
        out = frame_bgr.copy()
        h = out.shape[0]
        cv2.rectangle(out, (12, h - 42), (275, h - 10), (15, 18, 25), -1)
        cv2.rectangle(out, (12, h - 42), (275, h - 10), color, 2)
        cv2.putText(
            out,
            text,
            (22, h - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (245, 248, 255),
            2,
            cv2.LINE_AA,
        )
        return out

    def _select_pre_frame(self, peak_time_sec: float, fallback_frame: np.ndarray) -> np.ndarray:
        if not self.ring:
            return fallback_frame
        target_t = peak_time_sec - 0.5
        best = min(self.ring, key=lambda bf: abs(bf.timestamp_sec - target_t))
        return best.annotated_bgr

    def record_and_capture(
        self,
        frame_idx: int,
        timestamp_sec: float,
        annotated_bgr: np.ndarray,
        assessment: FrameSafetyAssessment,
        on_post_saved: Callable[[str, str], None] | None = None,
    ) -> dict[str, dict[str, str]]:
        """
        Push annotated frame into ring buffer, capture pre/peak for any triggered
        incidents, and resolve any due post-impact captures from earlier triggers.

        Returns mapping {event_id: {"pre": path, "peak": path, "post": path_or_empty}}.
        """
        # 1. Resolve due post-impact captures from earlier incidents
        still_pending: list[_PendingPostCapture] = []
        for req in self._pending_post:
            req.frames_remaining -= 1
            if timestamp_sec >= req.target_time_sec or req.frames_remaining <= 0:
                post_img = self._stamp_corner_badge(
                    annotated_bgr, "POST-IMPACT (+0.5s)", (80, 210, 255)
                )
                cv2.imwrite(str(req.post_path), post_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if on_post_saved is not None:
                    on_post_saved(req.event_id, str(req.post_path))
            else:
                still_pending.append(req)
        self._pending_post = still_pending

        # 2. Capture pre & peak for new incidents triggered on this frame
        captured_paths: dict[str, dict[str, str]] = {}
        for inc in assessment.triggered_incidents:
            ev_dir = self.evidence_root / inc.event_id
            ev_dir.mkdir(parents=True, exist_ok=True)

            pre_path = ev_dir / "01_pre_impact.jpg"
            peak_path = ev_dir / "02_peak_impact.jpg"
            post_path = ev_dir / "03_post_impact.jpg"

            pre_src = self._select_pre_frame(timestamp_sec, annotated_bgr)
            pre_img = self._stamp_corner_badge(pre_src, "PRE-IMPACT (~-0.5s)", (80, 220, 120))
            badge_col = (40, 40, 255) if inc.event_type == "ACCIDENT" else (0, 180, 255)
            peak_img = self._stamp_corner_badge(annotated_bgr, "PEAK TRIGGER FRAME", badge_col)

            cv2.imwrite(str(pre_path), pre_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(str(peak_path), peak_img, [cv2.IMWRITE_JPEG_QUALITY, 92])

            self._pending_post.append(
                _PendingPostCapture(
                    event_id=inc.event_id,
                    peak_time_sec=timestamp_sec,
                    target_time_sec=timestamp_sec + 0.5,
                    frames_remaining=6,
                    post_path=post_path,
                )
            )
            captured_paths[inc.event_id] = {
                "pre": str(pre_path),
                "peak": str(peak_path),
                "post": "",
            }

        # 3. Push current frame into the 30-frame ring buffer
        self.ring.append(
            BufferedFrame(
                frame_idx=frame_idx,
                timestamp_sec=timestamp_sec,
                annotated_bgr=annotated_bgr.copy(),
            )
        )
        return captured_paths

    def flush_pending(
        self,
        on_post_saved: Callable[[str, str], None] | None = None,
    ) -> None:
        """Flush any remaining post-impact screenshot at end of video or Stop."""
        if not self._pending_post or not self.ring:
            self._pending_post.clear()
            return

        latest = self.ring[-1].annotated_bgr
        for req in self._pending_post:
            post_img = self._stamp_corner_badge(latest, "POST-IMPACT (END)", (80, 210, 255))
            cv2.imwrite(str(req.post_path), post_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if on_post_saved is not None:
                on_post_saved(req.event_id, str(req.post_path))
        self._pending_post.clear()
