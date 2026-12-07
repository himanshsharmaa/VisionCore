"""
Lighting Classification and Incident Aggregation.

Classifies frame lighting conditions (day/dusk/night) and aggregates
multi-frame track events into consolidated Incident JSON documents
with peak-risk annotated keyframes.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

import cv2
import numpy as np

from visioncore.config import settings
from visioncore.perception.tracker_risk import RiskSeverity, TrackRisk


class LightingCondition(str, Enum):
    """Lighting condition categories."""
    DAY = "day"
    DUSK = "dusk"
    NIGHT = "night"


@dataclass(frozen=True, slots=True)
class FrameMetrics:
    """Per-frame metrics for incident building."""
    frame_idx: int
    timestamp_ms: float
    mean_luminance: float
    lighting: LightingCondition
    risks: tuple[TrackRisk, ...]
    max_severity: RiskSeverity
    keyframe_candidate_score: float

    def to_dict(self) -> dict:
        return {
            "frame_idx": self.frame_idx,
            "timestamp_ms": self.timestamp_ms,
            "mean_luminance": self.mean_luminance,
            "lighting": self.lighting.value,
            "max_severity": self.max_severity.value,
            "keyframe_candidate_score": self.keyframe_candidate_score,
            "num_risks": len(self.risks),
        }


class LightingClassifier:
    """Classify frame lighting condition from luminance."""

    def __init__(
        self,
        day_threshold: int = 120,
        dusk_threshold: int = 60,
        night_threshold: int = 30,
    ):
        self.day_threshold = day_threshold
        self.dusk_threshold = dusk_threshold
        self.night_threshold = night_threshold

    def classify(self, frame: np.ndarray) -> tuple[LightingCondition, float]:
        """
        Classify lighting condition.

        Returns:
            (lighting_condition, mean_luminance)
        """
        # Convert to grayscale if needed
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame

        mean_lum = float(np.mean(gray))

        if mean_lum >= self.day_threshold:
            return LightingCondition.DAY, mean_lum
        elif mean_lum >= self.dusk_threshold:
            return LightingCondition.DUSK, mean_lum
        else:
            return LightingCondition.NIGHT, mean_lum


@dataclass
class IncidentBuilder:
    """
    Aggregate multi-frame track events into consolidated incidents.

    Collapses persistent track IDs across frames into a single
    Incident document when risk severity exceeds threshold.
    """

    min_severity: RiskSeverity = RiskSeverity.MEDIUM
    min_duration_frames: int = 5
    keyframe_dir: Path = Path("artifacts/keyframes")

    # Internal state
    _active_incidents: dict[int, IncidentState] = field(default_factory=dict)
    _completed_incidents: list[Incident] = field(default_factory=list)
    _frame_metrics: list[FrameMetrics] = field(default_factory=list)
    _camera_id: str = "cam_0"

    def __post_init__(self):
        self.keyframe_dir.mkdir(parents=True, exist_ok=True)

    def process_frame(
        self,
        frame_idx: int,
        timestamp_ms: float,
        frame: np.ndarray,
        risks: list[TrackRisk],
        lighting: LightingCondition,
        mean_luminance: float,
    ) -> list[Incident]:
        """Process a frame and return any completed incidents."""
        completed = []

        max_sev = RiskSeverity.LOW
        if risks:
            severities = [r.severity for r in risks]
            # Priority order
            if RiskSeverity.CRITICAL in severities:
                max_sev = RiskSeverity.CRITICAL
            elif RiskSeverity.HIGH in severities:
                max_sev = RiskSeverity.HIGH
            elif RiskSeverity.MEDIUM in severities:
                max_sev = RiskSeverity.MEDIUM

        # Keyframe candidate score: higher = better keyframe
        score = max_sev.value_index() * 10 + sum(r.zone_overlap for r in risks)

        metrics = FrameMetrics(
            frame_idx=frame_idx,
            timestamp_ms=timestamp_ms,
            mean_luminance=mean_luminance,
            lighting=lighting,
            risks=tuple(risks),
            max_severity=max_sev,
            keyframe_candidate_score=score,
        )
        self._frame_metrics.append(metrics)

        # Update or create incidents for each risk
        for risk in risks:
            if risk.severity.value_index() < self.min_severity.value_index():
                continue

            if risk.track_id in self._active_incidents:
                self._active_incidents[risk.track_id].update(risk, metrics, frame)
            else:
                self._active_incidents[risk.track_id] = IncidentState(
                    track_id=risk.track_id,
                    vru_class=risk.vru_class,
                    first_frame=metrics,
                    first_risk=risk,
                    first_frame_image=frame.copy(),
                    camera_id=self._camera_id,
                )

        # Check for completed incidents (tracks lost or max severity ended)
        completed_ids = []
        for track_id, state in self._active_incidents.items():
            # Check if track is still active in current risks
            active_risk = next((r for r in risks if r.track_id == track_id), None)

            if active_risk is None:
                # Track lost - finalize if duration sufficient
                if state.frame_count >= self.min_duration_frames:
                    incident = state.finalize(self.keyframe_dir)
                    self._completed_incidents.append(incident)
                    completed.append(incident)
                completed_ids.append(track_id)
            elif active_risk.severity.value_index() < self.min_severity.value_index():
                # Severity dropped below threshold
                if state.frame_count >= self.min_duration_frames:
                    incident = state.finalize(self.keyframe_dir)
                    self._completed_incidents.append(incident)
                    completed.append(incident)
                completed_ids.append(track_id)

        for tid in completed_ids:
            del self._active_incidents[tid]

        return completed

    def get_active_incidents(self) -> list[IncidentState]:
        """Get currently active incident states."""
        return list(self._active_incidents.values())

    def get_completed_incidents(self) -> list[Incident]:
        """Get all completed incidents."""
        return self._completed_incidents.copy()

    def force_finalize_all(self) -> list[Incident]:
        """Force finalize all active incidents (end of video)."""
        completed = []
        for track_id in list(self._active_incidents.keys()):
            state = self._active_incidents[track_id]
            if state.frame_count >= self.min_duration_frames:
                incident = state.finalize(self.keyframe_dir)
                self._completed_incidents.append(incident)
                completed.append(incident)
            del self._active_incidents[track_id]
        return completed


@dataclass
class IncidentState:
    """Building state for an incident."""
    track_id: int
    vru_class: str
    first_frame: FrameMetrics
    first_risk: TrackRisk
    first_frame_image: np.ndarray
    camera_id: str

    # Aggregated data
    peak_risk: TrackRisk = field(init=False)
    peak_frame: FrameMetrics = field(init=False)
    peak_frame_image: np.ndarray = field(init=False)
    max_severity: RiskSeverity = field(init=False)
    all_risks: list[TrackRisk] = field(default_factory=list)
    all_frames: list[FrameMetrics] = field(default_factory=list)
    frame_count: int = 0
    start_time_ms: float = field(init=False)
    end_time_ms: float = field(init=False)

    def __post_init__(self):
        self.peak_risk = self.first_risk
        self.peak_frame = self.first_frame
        self.peak_frame_image = self.first_frame_image
        self.max_severity = self.first_risk.severity
        self.all_risks.append(self.first_risk)
        self.all_frames.append(self.first_frame)
        self.frame_count = 1
        self.start_time_ms = self.first_frame.timestamp_ms
        self.end_time_ms = self.first_frame.timestamp_ms

    def update(self, risk: TrackRisk, metrics: FrameMetrics, frame: np.ndarray):
        """Update with new frame data."""
        self.all_risks.append(risk)
        self.all_frames.append(metrics)
        self.frame_count += 1
        self.end_time_ms = metrics.timestamp_ms

        # Update peak severity
        if risk.severity.value_index() > self.max_severity.value_index():
            self.max_severity = risk.severity
            self.peak_risk = risk
            self.peak_frame = metrics
            self.peak_frame_image = frame.copy()
        elif risk.severity == self.max_severity and risk.zone_overlap > self.peak_risk.zone_overlap:
            # Tie-break: higher zone overlap
                self.peak_risk = risk
                self.peak_frame = metrics
                self.peak_frame_image = frame.copy()

    def finalize(self, keyframe_dir: Path) -> Incident:
        """Finalize incident and save keyframe."""
        event_id = str(uuid.uuid4())[:8]

        # Save peak risk annotated keyframe
        keyframe_name = f"incident_{event_id}_track{self.track_id}_peak.jpg"
        keyframe_path = keyframe_dir / keyframe_name
        cv2.imwrite(str(keyframe_path), self.peak_frame_image)

        # Build bbox history for this track
        bbox_history = [r.bbox_xyxy for r in self.all_risks]
        confidence_history = [r.zone_overlap for r in self.all_risks]  # Using overlap as proxy

        # Determine dominant lighting
        lighting_counts: dict[LightingCondition, int] = {}
        for f in self.all_frames:
            lighting_counts[f.lighting] = lighting_counts.get(f.lighting, 0) + 1
        dominant_lighting = max(lighting_counts, key=lighting_counts.get)

        # Generate summary text for embedding
        ttc_str = f"{self.peak_risk.ttc_sec:.1f}s" if self.peak_risk.ttc_sec else "N/A"
        summary = (
            f"{self.vru_class} (track #{self.track_id}) "
            f"{self.max_severity.value} near-miss at {self.camera_id}: "
            f"TTC={ttc_str}, zone overlap={self.peak_risk.zone_overlap:.0%}, "
            f"{dominant_lighting.value} lighting, "
            f"duration={self.frame_count} frames"
        )

        incident = Incident(
            event_id=event_id,
            timestamp_utc=datetime.fromtimestamp(
                self.start_time_ms / 1000, tz=timezone.utc
            ).isoformat(),
            camera_id=self.camera_id,
            vru_class=self.vru_class,
            track_id=self.track_id,
            severity=self.max_severity,
            min_ttc_sec=self.peak_risk.ttc_sec,
            zone_overlap=self.peak_risk.zone_overlap,
            lighting=dominant_lighting,
            keyframe_path=str(keyframe_path.relative_to(keyframe_dir.parent)),
            bbox_history=bbox_history,
            confidence_history=confidence_history,
            duration_frames=self.frame_count,
            start_time_ms=self.start_time_ms,
            end_time_ms=self.end_time_ms,
            summary_text=summary,
        )

        return incident


@dataclass(frozen=True, slots=True)
class Incident:
    """Consolidated incident document for storage and RAG."""
    event_id: str
    timestamp_utc: str
    camera_id: str
    vru_class: str
    track_id: int
    severity: RiskSeverity
    min_ttc_sec: float | None
    zone_overlap: float
    lighting: LightingCondition
    keyframe_path: str
    bbox_history: list[tuple[float, float, float, float]]
    confidence_history: list[float]
    duration_frames: int
    start_time_ms: float
    end_time_ms: float
    summary_text: str

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        d = asdict(self)
        d["severity"] = self.severity.value
        d["lighting"] = self.lighting.value
        return d

    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> Incident:
        """Create from dictionary."""
        data = data.copy()
        data["severity"] = RiskSeverity(data["severity"])
        data["lighting"] = LightingCondition(data["lighting"])
        return cls(**data)


def classify_lighting(frame: np.ndarray) -> tuple[LightingCondition, float]:
    """Convenience function for quick lighting classification."""
    classifier = LightingClassifier(
        day_threshold=settings.lighting.day_threshold,
        dusk_threshold=settings.lighting.dusk_threshold,
        night_threshold=settings.lighting.night_threshold,
    )
    return classifier.classify(frame)


if __name__ == "__main__":
    """Quick test with synthetic data."""
    import tempfile

    # Create test frame
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:200, :] = [200, 200, 200]  # Bright top (day)
    frame[200:400, :] = [80, 80, 80]   # Medium middle (dusk)
    frame[400:, :] = [20, 20, 20]      # Dark bottom (night)

    classifier = LightingClassifier()
    lighting, lum = classifier.classify(frame)
    print(f"Full frame: {lighting.value} ({lum:.1f})")

    # Test regions
    for y, name in [(100, "top"), (300, "middle"), (450, "bottom")]:
        patch = frame[y:y+50, 300:350]
        lighting_cond, lum = classifier.classify(patch)
        print(f"  {name}: {lighting_cond.value} ({lum:.1f})")

    # Test IncidentBuilder
    builder = IncidentBuilder(
        min_severity=RiskSeverity.MEDIUM,
        keyframe_dir=Path(tempfile.gettempdir()) / "test_kf",
    )

    risk = TrackRisk(
        track_id=1,
        vru_class="person",
        ttc_sec=2.5,
        zone_overlap=0.7,
        severity=RiskSeverity.HIGH,
        bbox_xyxy=(100, 100, 200, 300),
        is_in_zone=True,
    )

    metrics = FrameMetrics(
        frame_idx=0,
        timestamp_ms=0,
        mean_luminance=100,
        lighting=LightingCondition.DAY,
        risks=(risk,),
        max_severity=RiskSeverity.HIGH,
        keyframe_candidate_score=100,
    )

    incidents = builder.process_frame(0, 0, frame, [risk], LightingCondition.DAY, 100)
    print(f"Incidents after frame 0: {len(incidents)}")

    # Simulate track continuing
    for i in range(10):
        incidents = builder.process_frame(
            i, i * 33, frame, [risk], LightingCondition.DAY, 100
        )

    # Finalize
    final = builder.force_finalize_all()
    print(f"Finalized incidents: {len(final)}")
    for inc in final:
        print(f"  {inc.event_id}: {inc.summary_text}")
        print(f"  Keyframe: {inc.keyframe_path}")
