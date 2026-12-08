"""
Vehicle Speed Estimation & Deterministic Faulty Party Attribution
for VisionCore Portable Viva Mode.

Pure NumPy/math + Pydantic v2 — zero heavy runtime dependencies.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from visioncore.viva.risk_engine import Track

MOTORIZED_CLASSES = frozenset({"car", "bus", "truck", "motorcycle"})
PROTECTED_VRU_CLASSES = frozenset({"person", "bicycle"})

DEFAULT_CAR_LENGTH_METERS = 4.5
DEFAULT_PX_PER_METER = 12.0


@dataclass(frozen=True, slots=True)
class TrackSpeedSnapshot:
    """Current and rolling pre-impact peak speed for a tracked object."""

    track_id: int
    tag: str
    current_speed_kmh: float
    peak_speed_kmh: float
    px_per_meter: float


class SpeedEstimator:
    """
    Monocular pixel-displacement speed estimator with auto-calibrated or manual
    pixels-per-meter scaling, EMA smoothing (alpha=0.3), and 1.0s rolling peak tracking.
    """

    def __init__(
        self,
        manual_px_per_meter: float | None = None,
        ema_alpha: float = 0.30,
        max_speed_kmh: float = 160.0,
        peak_window_sec: float = 1.0,
    ) -> None:
        self.manual_px_per_meter = (
            float(manual_px_per_meter)
            if manual_px_per_meter is not None and manual_px_per_meter > 0.0
            else None
        )
        self.ema_alpha = float(ema_alpha)
        self.max_speed_kmh = float(max_speed_kmh)
        self.peak_window_sec = float(peak_window_sec)

        self._auto_px_per_meter: float = DEFAULT_PX_PER_METER
        self._car_span_samples: deque[float] = deque(maxlen=60)
        self._last_obs: dict[int, tuple[float, float, float]] = {}  # tid -> (t, cx, cy)
        self._ema_kmh: dict[int, float] = {}
        self._speed_window: dict[int, deque[tuple[float, float]]] = {}  # tid -> [(t, kmh)]
        self._sample_counts: dict[int, int] = {}

    def set_manual_calibration(self, manual_px_per_meter: float | None) -> None:
        """Update calibration live from UI ('Auto' passes None)."""
        self.manual_px_per_meter = (
            float(manual_px_per_meter)
            if manual_px_per_meter is not None and manual_px_per_meter > 0.0
            else None
        )

    @property
    def effective_px_per_meter(self) -> float:
        return (
            self.manual_px_per_meter
            if self.manual_px_per_meter is not None
            else self._auto_px_per_meter
        )

    def reset(self) -> None:
        self._auto_px_per_meter = DEFAULT_PX_PER_METER
        self._car_span_samples.clear()
        self._last_obs.clear()
        self._ema_kmh.clear()
        self._speed_window.clear()
        self._sample_counts.clear()

    def _calibrate_from_cars(self, tracks: Sequence[Track]) -> float:
        if self.manual_px_per_meter is not None:
            return self.manual_px_per_meter

        frame_spans: list[float] = []
        for tr in tracks:
            if tr.class_name != "car":
                continue
            _, _, w, h = tr.bbox_xywh
            if w < 18.0 or h < 14.0:
                continue
            span = max(float(w), float(h) * 1.15)
            frame_spans.append(span)
            self._car_span_samples.append(span)

        if self._car_span_samples:
            med_span = float(np.median(list(self._car_span_samples)))
            est = med_span / DEFAULT_CAR_LENGTH_METERS
            self._auto_px_per_meter = max(5.0, min(55.0, est))
        elif frame_spans:
            med_span = float(np.median(frame_spans))
            self._auto_px_per_meter = max(5.0, min(55.0, med_span / DEFAULT_CAR_LENGTH_METERS))

        return self._auto_px_per_meter

    def update(
        self,
        tracks: Sequence[Track],
        timestamp_sec: float | None = None,
    ) -> dict[int, TrackSpeedSnapshot]:
        """Update per-track smoothed speeds (km/h) and return snapshots keyed by track_id."""
        px_per_m = self._calibrate_from_cars(tracks)
        active_ids: set[int] = set()
        snapshots: dict[int, TrackSpeedSnapshot] = {}

        for tr in tracks:
            tid = tr.track_id
            active_ids.add(tid)
            t_now = float(timestamp_sec if timestamp_sec is not None else tr.last_timestamp_sec)
            cx, cy = tr.center

            prev = self._last_obs.get(tid)
            if prev is None:
                self._last_obs[tid] = (t_now, cx, cy)
                self._ema_kmh[tid] = 0.0
                self._sample_counts[tid] = 1
                win = self._speed_window.setdefault(tid, deque(maxlen=60))
                win.append((t_now, 0.0))
                snapshots[tid] = TrackSpeedSnapshot(
                    track_id=tid,
                    tag=tr.tag,
                    current_speed_kmh=0.0,
                    peak_speed_kmh=0.0,
                    px_per_meter=round(px_per_m, 2),
                )
                continue

            prev_t, prev_cx, prev_cy = prev
            dt = t_now - prev_t
            if dt <= 1e-4:
                curr = self._ema_kmh.get(tid, 0.0)
                peak = self.peak_speed_kmh(tid, t_now)
                snapshots[tid] = TrackSpeedSnapshot(
                    track_id=tid,
                    tag=tr.tag,
                    current_speed_kmh=round(curr, 1),
                    peak_speed_kmh=round(peak, 1),
                    px_per_meter=round(px_per_m, 2),
                )
                continue

            dist_px = math.hypot(cx - prev_cx, cy - prev_cy)
            speed_px_s = dist_px / dt
            raw_kmh = (speed_px_s / px_per_m) * 3.6
            raw_kmh = max(0.0, min(self.max_speed_kmh, raw_kmh))

            count = self._sample_counts.get(tid, 1) + 1
            self._sample_counts[tid] = count
            if count == 2:
                # Seed EMA directly on first real displacement sample to avoid slow 0-ramp
                smoothed = raw_kmh
            else:
                prev_ema = self._ema_kmh.get(tid, raw_kmh)
                smoothed = self.ema_alpha * raw_kmh + (1.0 - self.ema_alpha) * prev_ema
            smoothed = max(0.0, min(self.max_speed_kmh, smoothed))

            self._last_obs[tid] = (t_now, cx, cy)
            self._ema_kmh[tid] = smoothed

            win = self._speed_window.setdefault(tid, deque(maxlen=60))
            win.append((t_now, smoothed))
            while len(win) > 1 and (t_now - win[0][0]) > max(self.peak_window_sec, 1.5):
                win.popleft()

            peak = self.peak_speed_kmh(tid, t_now)
            snapshots[tid] = TrackSpeedSnapshot(
                track_id=tid,
                tag=tr.tag,
                current_speed_kmh=round(smoothed, 1),
                peak_speed_kmh=round(peak, 1),
                px_per_meter=round(px_per_m, 2),
            )

        # Clean stale state for dropped tracks
        for stale_tid in [k for k in self._last_obs if k not in active_ids]:
            self._last_obs.pop(stale_tid, None)
            self._ema_kmh.pop(stale_tid, None)
            self._speed_window.pop(stale_tid, None)
            self._sample_counts.pop(stale_tid, None)

        return snapshots

    def current_speed_kmh(self, track_id: int) -> float:
        return round(self._ema_kmh.get(track_id, 0.0), 1)

    def peak_speed_kmh(self, track_id: int, current_t: float | None = None) -> float:
        win = self._speed_window.get(track_id)
        if not win:
            return 0.0
        ref_t = win[-1][0] if current_t is None else current_t
        vals = [spd for ts, spd in win if (ref_t - ts) <= self.peak_window_sec]
        if not vals:
            vals = [spd for _, spd in win]
        return round(max(vals), 1)


class FaultAssessment(BaseModel):
    """Explainable preliminary faulty-party attribution for an incident."""

    faulty_party: str
    affected_party: str
    confidence: Literal["HIGH", "MEDIUM", "LOW"]
    fault_score: int = Field(ge=0, le=100)
    reason: str
    disclaimer: str = (
        "Preliminary computer-vision heuristic estimate based on monocular trajectory & speed."
    )
    involved_speeds_kmh: dict[str, float] = Field(default_factory=dict)
    max_impact_speed_kmh: float = 0.0


class FaultAnalyzer:
    """
    Deterministic, explainable faulty-party attribution engine using:
    1. Speed & kinetic dominance (+35 pts)
    2. VRU right-of-way priority (+30 pts)
    3. Rear-end / path intrusion vector (+25 pts)
    4. Stationary / yielding victim credit (-30 pts)
    """

    @staticmethod
    def _pre_impact_velocity(tr: Track) -> tuple[float, float]:
        pts = list(tr.history)
        if len(pts) >= 5:
            slice_pts = pts[-8:-2]
            if len(slice_pts) >= 2:
                dt = max(slice_pts[-1].timestamp_sec - slice_pts[0].timestamp_sec, 1e-3)
                vx = (slice_pts[-1].cx - slice_pts[0].cx) / dt
                vy = (slice_pts[-1].cy - slice_pts[0].cy) / dt
                if math.hypot(vx, vy) > 4.0:
                    return vx, vy
        return tr.vx, tr.vy

    @staticmethod
    def _recent_deceleration_ratio(tr: Track) -> float:
        pts = list(tr.history)
        if len(pts) < 5:
            return 0.0
        early = pts[: max(2, len(pts) // 2)]
        late = pts[-3:]
        s_early = float(np.mean([math.hypot(p.vx, p.vy) for p in early]))
        s_late = float(np.mean([math.hypot(p.vx, p.vy) for p in late]))
        if s_early < 10.0:
            return 0.0
        return max(0.0, (s_early - s_late) / s_early)

    @staticmethod
    def _cosine(ax: float, ay: float, bx: float, by: float) -> float:
        na = math.hypot(ax, ay)
        nb = math.hypot(bx, by)
        if na < 1e-4 or nb < 1e-4:
            return 0.0
        return max(-1.0, min(1.0, (ax * bx + ay * by) / (na * nb)))

    def assess_pair(
        self,
        track_a: Track,
        track_b: Track,
        speeds: dict[int, TrackSpeedSnapshot] | None = None,
        event_type: Literal["NEAR_MISS", "ACCIDENT"] = "ACCIDENT",
    ) -> FaultAssessment:
        """Attribute likely faulty party between two interacting tracks."""
        spd_a = (
            speeds[track_a.track_id].peak_speed_kmh
            if speeds and track_a.track_id in speeds
            else round(track_a.speed / DEFAULT_PX_PER_METER * 3.6, 1)
        )
        spd_b = (
            speeds[track_b.track_id].peak_speed_kmh
            if speeds and track_b.track_id in speeds
            else round(track_b.speed / DEFAULT_PX_PER_METER * 3.6, 1)
        )
        speed_map = {track_a.tag: round(spd_a, 1), track_b.tag: round(spd_b, 1)}
        max_spd = round(max(spd_a, spd_b), 1)

        score_a = 20
        score_b = 20
        reasons_a: list[str] = []
        reasons_b: list[str] = []

        # 1. Speed & Kinetic Dominance (+35 pts)
        if (spd_a >= spd_b * 1.35 and spd_a >= 12.0) or (spd_a >= 35.0 and spd_a > spd_b + 5.0):
            score_a += 35
            reasons_a.append(f"higher pre-impact speed ({spd_a:.0f} vs {spd_b:.0f} km/h)")
        if (spd_b >= spd_a * 1.35 and spd_b >= 12.0) or (spd_b >= 35.0 and spd_b > spd_a + 5.0):
            score_b += 35
            reasons_b.append(f"higher pre-impact speed ({spd_b:.0f} vs {spd_a:.0f} km/h)")

        # 2. VRU Right-of-Way Priority (+30 pts)
        if track_a.class_name in MOTORIZED_CLASSES and track_b.class_name in PROTECTED_VRU_CLASSES:
            vru_sprint = spd_b >= 18.0 and abs(track_b.vx) > abs(track_b.vy) * 1.3
            veh_braking = self._recent_deceleration_ratio(track_a) >= 0.25
            if not (vru_sprint and veh_braking):
                score_a += 30
                reasons_a.append(f"motorized vehicle encroaching on {track_b.class_name} VRU")
        elif (
            track_b.class_name in MOTORIZED_CLASSES and track_a.class_name in PROTECTED_VRU_CLASSES
        ):
            vru_sprint = spd_a >= 18.0 and abs(track_a.vx) > abs(track_a.vy) * 1.3
            veh_braking = self._recent_deceleration_ratio(track_b) >= 0.25
            if not (vru_sprint and veh_braking):
                score_b += 30
                reasons_b.append(f"motorized vehicle encroaching on {track_a.class_name} VRU")

        # 3. Rear-End / Path Intrusion Vector (+25 pts)
        vax, vay = self._pre_impact_velocity(track_a)
        vbx, vby = self._pre_impact_velocity(track_b)
        ab_x = track_b.center[0] - track_a.center[0]
        ab_y = track_b.center[1] - track_a.center[1]

        cos_a_toward_b = self._cosine(vax, vay, ab_x, ab_y)
        cos_b_toward_a = self._cosine(vbx, vby, -ab_x, -ab_y)
        cos_b_same_dir = self._cosine(vbx, vby, ab_x, ab_y)
        cos_a_same_dir = self._cosine(vax, vay, -ab_x, -ab_y)

        if (
            math.hypot(vax, vay) >= 12.0
            and cos_a_toward_b > 0.70
            and (spd_b < 10.0 or cos_b_same_dir > 0.50 or abs(cos_b_toward_a) < 0.40)
        ):
            score_a += 25
            reasons_a.append("direct closing/rear-end intrusion trajectory")
        if (
            math.hypot(vbx, vby) >= 12.0
            and cos_b_toward_a > 0.70
            and (spd_a < 10.0 or cos_a_same_dir > 0.50 or abs(cos_a_toward_b) < 0.40)
        ):
            score_b += 25
            reasons_b.append("direct closing/rear-end intrusion trajectory")

        # 4. Stationary / Yielding Victim (-30 pts)
        if spd_a < 5.0:
            score_a -= 30
            reasons_b.append(f"{track_a.tag} was nearly stationary ({spd_a:.0f} km/h)")
        if spd_b < 5.0:
            score_b -= 30
            reasons_a.append(f"{track_b.tag} was nearly stationary ({spd_b:.0f} km/h)")

        score_a = max(0, min(100, score_a))
        score_b = max(0, min(100, score_b))
        margin = abs(score_a - score_b)

        action = "collided with" if event_type == "ACCIDENT" else "threatened"
        if margin < 12:
            return FaultAssessment(
                faulty_party="Undetermined (Shared / Ambiguous)",
                affected_party=f"{track_a.tag} & {track_b.tag}",
                confidence="LOW",
                fault_score=max(score_a, score_b, 40),
                reason=(
                    f"Both {track_a.tag} (est. {spd_a:.0f} km/h) and {track_b.tag} "
                    f"(est. {spd_b:.0f} km/h) showed comparable pre-impact kinematics."
                ),
                involved_speeds_kmh=speed_map,
                max_impact_speed_kmh=max_spd,
            )

        if score_a > score_b:
            faulty_tr, victim_tr = track_a, track_b
            f_spd, v_spd = spd_a, spd_b
            win_score = score_a
            r_parts = reasons_a
        else:
            faulty_tr, victim_tr = track_b, track_a
            f_spd, v_spd = spd_b, spd_a
            win_score = score_b
            r_parts = reasons_b

        confidence: Literal["HIGH", "MEDIUM", "LOW"] = (
            "HIGH" if margin >= 35 else ("MEDIUM" if margin >= 18 else "LOW")
        )
        detail = "; ".join(r_parts) if r_parts else "dominant approach vector"
        reason = (
            f"{faulty_tr.tag} (est. {f_spd:.0f} km/h) {action} {victim_tr.tag} "
            f"(est. {v_spd:.0f} km/h) due to {detail}."
        )

        return FaultAssessment(
            faulty_party=faulty_tr.tag,
            affected_party=victim_tr.tag,
            confidence=confidence,
            fault_score=win_score,
            reason=reason,
            involved_speeds_kmh=speed_map,
            max_impact_speed_kmh=max_spd,
        )

    def assess_single_zone_hazard(
        self,
        track: Track,
        speeds: dict[int, TrackSpeedSnapshot] | None = None,
    ) -> FaultAssessment:
        """Attribution for single-object dashcam danger-zone rapid closing alert."""
        spd = (
            speeds[track.track_id].peak_speed_kmh
            if speeds and track.track_id in speeds
            else round(track.speed / DEFAULT_PX_PER_METER * 3.6, 1)
        )
        return FaultAssessment(
            faulty_party=track.tag,
            affected_party="Ego / Forward Danger Zone",
            confidence="MEDIUM",
            fault_score=70,
            reason=(
                f"{track.tag} (est. {spd:.0f} km/h) closed rapidly inside the forward roadway danger zone."
            ),
            involved_speeds_kmh={track.tag: round(spd, 1)},
            max_impact_speed_kmh=round(spd, 1),
        )
