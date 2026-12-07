"""
Pydantic v2 Schema Contracts for VisionCore.

Defines strict data models for incidents, risk metrics, environment metadata,
evidence artifacts, and API request/response payloads.
"""

from __future__ import annotations

import enum
from datetime import datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator
from typing_extensions import Self

# ==============================================================================
# ENUMS
# ==============================================================================


class VRUClass(str, enum.Enum):
    """VRU class enumeration matching COCO classes."""

    PERSON = "person"
    BICYCLE = "bicycle"
    MOTORCYCLE = "motorcycle"


class RiskSeverity(str, enum.Enum):
    """Risk severity levels."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

    @classmethod
    def from_ttc(cls, ttc_sec: float | None) -> RiskSeverity:
        """Classify from TTC value."""
        if ttc_sec is None:
            return cls.LOW
        if ttc_sec <= 1.5:
            return cls.CRITICAL
        if ttc_sec <= 3.0:
            return cls.HIGH
        if ttc_sec <= 5.0:
            return cls.MEDIUM
        return cls.LOW


class LightingCondition(str, enum.Enum):
    """Lighting condition categories."""

    DAY = "day"
    DUSK = "dusk"
    NIGHT = "night"


# ==============================================================================
# CORE MODELS
# ==============================================================================


class BoundingBox(BaseModel):
    """Bounding box in xyxy format (x1, y1, x2, y2)."""

    x1: float = Field(ge=0)
    y1: float = Field(ge=0)
    x2: float = Field(ge=0)
    y2: float = Field(ge=0)

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    def to_xywh(self) -> tuple[float, float, float, float]:
        """Convert to center format (cx, cy, w, h)."""
        cx = (self.x1 + self.x2) / 2
        cy = (self.y1 + self.y2) / 2
        return (cx, cy, self.width, self.height)


class RiskMetrics(BaseModel):
    """Risk assessment metrics for an incident."""

    severity: RiskSeverity
    min_ttc_sec: float | None = Field(default=None, ge=0)
    zone_overlap: float = Field(default=0.0, ge=0.0, le=1.0)
    danger_zone: str | None = None

    # ByteTrack specific
    track_id: int = Field(ge=0)
    track_age_frames: int = Field(default=0, ge=0)
    track_hits: int = Field(default=0, ge=0)


class EnvironmentMeta(BaseModel):
    """Environmental context for an incident."""

    lighting: LightingCondition
    weather: Literal["clear", "rain", "fog", "snow", "unknown"] = "unknown"
    time_of_day: Literal["morning", "afternoon", "evening", "night", "unknown"] = "unknown"
    location: str | None = None  # GPS, intersection name, etc.


class EvidenceArtifact(BaseModel):
    """Evidence artifacts for an incident."""

    keyframe_path: str
    keyframe_hash: str | None = None
    bbox_history: list[tuple[float, float, float, float]] = Field(default_factory=list)
    confidence_history: list[float] = Field(default_factory=list)

    # Video clip (optional)
    clip_path: str | None = None
    clip_start_frame: int | None = None
    clip_end_frame: int | None = None


class IncidentBase(BaseModel):
    """Base incident model with common fields."""

    event_id: str = Field(default_factory=lambda: str(uuid4())[:12])
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now().astimezone())
    camera_id: str = Field(default="cam_0")
    vru_class: str
    risk: RiskMetrics
    environment: EnvironmentMeta
    evidence: EvidenceArtifact
    duration_frames: int = Field(default=0, ge=0)
    start_time_ms: float = 0.0
    end_time_ms: float = 0.0

    # Text summary for embedding/RAG
    summary_text: str | None = None

    # Embedding (populated by indexing pipeline)
    embedding: list[float] | None = None

    @field_validator("vru_class", mode="before")
    @classmethod
    def validate_vru_class(cls, v: str) -> str:
        valid_values = [e.value for e in VRUClass]
        if v not in valid_values:
            raise ValueError(f"Invalid vru_class: {v}. Must be one of {valid_values}")
        return v


class IncidentCreate(IncidentBase):
    """Input model for creating incidents (excludes auto-generated fields)."""

    event_id: str | None = None
    timestamp_utc: datetime | None = None


class IncidentDocument(IncidentBase):
    """Full incident document as stored in MongoDB."""

    model_config = {
        "populate_by_name": True,
        "json_schema_extra": {
            "example": {
                "event_id": "abc123def456",
                "timestamp_utc": "2024-01-15T10:30:45Z",
                "camera_id": "cam_01",
                "vru_class": "person",
                "risk": {
                    "severity": "HIGH",
                    "min_ttc_sec": 2.3,
                    "zone_overlap": 0.65,
                    "danger_zone": "crosswalk_north",
                    "track_id": 42,
                    "track_age_frames": 150,
                    "track_hits": 145,
                },
                "environment": {
                    "lighting": "day",
                    "weather": "clear",
                    "time_of_day": "morning",
                    "location": "Main St & 1st Ave",
                },
                "evidence": {
                    "keyframe_path": "artifacts/keyframes/incident_abc123_track42_peak.jpg",
                    "bbox_history": [[100, 100, 200, 300], [105, 102, 205, 305]],
                    "confidence_history": [0.92, 0.94],
                },
                "duration_frames": 120,
                "start_time_ms": 0.0,
                "end_time_ms": 4000.0,
                "summary_text": (
                    "person (track #42) HIGH near-miss at cam_01: "
                    "TTC=2.3s, zone overlap=65%, day lighting, "
                    "duration=120 frames"
                ),
            }
        },
    }


class IncidentResponse(BaseModel):
    """API response model for incidents (excludes embedding)."""

    event_id: str
    timestamp_utc: datetime
    camera_id: str
    vru_class: str
    risk: RiskMetrics
    environment: EnvironmentMeta
    evidence: EvidenceArtifact
    duration_frames: int
    summary_text: str | None = None

    @classmethod
    def from_document(cls, doc: IncidentDocument) -> Self:
        return cls(
            event_id=doc.event_id,
            timestamp_utc=doc.timestamp_utc,
            camera_id=doc.camera_id,
            vru_class=doc.vru_class,
            risk=doc.risk,
            environment=doc.environment,
            evidence=doc.evidence,
            duration_frames=doc.duration_frames,
            summary_text=doc.summary_text,
        )


# ==============================================================================
# API REQUEST/RESPONSE MODELS
# ==============================================================================


class HealthResponse(BaseModel):
    """Health check response."""

    status: Literal["healthy", "degraded", "unhealthy"]
    version: str = "0.1.0"
    mode: Literal["database", "demo"] = "database"
    mongodb: Literal["connected", "disconnected"]
    vector_backend: Literal["atlas", "qdrant", "unavailable"]
    timestamp: datetime = Field(default_factory=lambda: datetime.now().astimezone())


class IngestVideoRequest(BaseModel):
    """Request to ingest video for processing."""

    video_path: str
    camera_id: str = "cam_0"
    min_severity: RiskSeverity = RiskSeverity.MEDIUM
    min_duration_frames: int = Field(default=5, ge=1)
    detector_backend: Literal["pytorch", "onnx"] = "pytorch"
    save_annotated_video: bool = False


class IngestVideoResponse(BaseModel):
    """Response from video ingestion."""

    task_id: str
    status: Literal["accepted", "processing", "completed", "failed"]
    message: str
    incidents_count: int = 0


class IncidentFilterParams(BaseModel):
    """Query parameters for filtering incidents."""

    vru_class: str | None = None
    severity: RiskSeverity | None = None
    lighting: LightingCondition | None = None
    max_ttc_sec: float | None = Field(default=None, gt=0)
    camera_id: str | None = None
    start_time: datetime | None = None
    end_time: datetime | None = None
    page: int = Field(default=1, ge=1)
    page_size: int = Field(default=20, ge=1, le=100)

    def to_mongo_filter(self) -> dict:
        """Convert to MongoDB query filter."""
        filter_dict = {}
        if self.vru_class:
            filter_dict["vru_class"] = self.vru_class
        if self.severity:
            filter_dict["risk.severity"] = self.severity
        if self.lighting:
            filter_dict["environment.lighting"] = self.lighting
        if self.max_ttc_sec is not None:
            filter_dict["risk.min_ttc_sec"] = {"$lte": self.max_ttc_sec}
        if self.camera_id:
            filter_dict["camera_id"] = self.camera_id
        if self.start_time or self.end_time:
            time_filter = {}
            if self.start_time:
                time_filter["$gte"] = self.start_time
            if self.end_time:
                time_filter["$lte"] = self.end_time
            filter_dict["timestamp_utc"] = time_filter
        return filter_dict


class PaginatedIncidentsResponse(BaseModel):
    """Paginated incidents response."""

    items: list[IncidentResponse]
    total: int
    page: int
    page_size: int
    total_pages: int


class RAGQueryRequest(BaseModel):
    """Request for RAG query endpoint."""

    query: str = Field(min_length=1, max_length=2000)
    retrieval_mode: Literal["dense_only", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=20)


class RAGQueryResponse(BaseModel):
    """Response from RAG query endpoint."""

    answer: str
    cited_event_ids: list[str]
    keyframes: list[str]
    abstained: bool
    latency_ms: float
    retrieval_mode: str
    query: str


# ==============================================================================
# EVALUATION MODELS
# ==============================================================================


class CVBenchmarkResult(BaseModel):
    """CV benchmark result for a single model/config."""

    model: str
    backend: str
    device: str
    fps: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    recall_by_slice: dict[str, float]


class RAGRetrievalMetrics(BaseModel):
    """RAG retrieval evaluation metrics."""

    recall_at_5: float
    mrr_at_5: float
    citation_precision: float
    abstention_accuracy: float


class RAGGenerationMetrics(BaseModel):
    """RAG generation evaluation metrics (DeepEval)."""

    faithfulness: float
    answer_relevancy: float


class EvaluationRun(BaseModel):
    """Complete evaluation run document."""

    run_id: str = Field(default_factory=lambda: f"eval_{uuid4().hex[:8]}")
    timestamp: datetime = Field(default_factory=lambda: datetime.now().astimezone())
    cv_benchmarks: list[CVBenchmarkResult] = Field(default_factory=list)
    rag_retrieval: RAGRetrievalMetrics | None = None
    rag_generation: RAGGenerationMetrics | None = None
    notes: str | None = None

    model_config = {
        "json_schema_extra": {
            "example": {
                "run_id": "eval_abc123",
                "timestamp": "2024-01-15T10:30:45Z",
                "cv_benchmarks": [
                    {
                        "model": "yolov8n",
                        "backend": "pytorch",
                        "device": "cpu",
                        "fps": 45.2,
                        "latency_p50_ms": 22.1,
                        "latency_p95_ms": 28.5,
                        "latency_p99_ms": 35.0,
                        "recall_by_slice": {"day": 0.92, "night": 0.78, "small": 0.65},
                    }
                ],
                "rag_retrieval": {
                    "recall_at_5": 0.82,
                    "mrr_at_5": 0.75,
                    "citation_precision": 0.94,
                    "abstention_accuracy": 0.98,
                },
            }
        },
    }


# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================


def create_incident_from_detection(
    event_id: str,
    camera_id: str,
    vru_class: str,
    track_id: int,
    severity: RiskSeverity,
    ttc_sec: float | None,
    zone_overlap: float,
    lighting: LightingCondition,
    keyframe_path: str,
    bbox_history: list[tuple[float, float, float, float]],
    confidence_history: list[float],
    duration_frames: int,
    start_time_ms: float,
    end_time_ms: float,
) -> IncidentDocument:
    """Factory to create IncidentDocument from perception pipeline output."""
    risk = RiskMetrics(
        severity=severity,
        min_ttc_sec=ttc_sec,
        zone_overlap=zone_overlap,
        track_id=track_id,
        track_age_frames=duration_frames,
        track_hits=len(bbox_history),
    )

    environment = EnvironmentMeta(lighting=lighting)
    evidence = EvidenceArtifact(
        keyframe_path=keyframe_path,
        bbox_history=bbox_history,
        confidence_history=confidence_history,
    )

    ttc_str = f"{ttc_sec:.1f}s" if ttc_sec else "N/A"
    summary = (
        f"{vru_class} (track #{track_id}) "
        f"{severity} near-miss at {camera_id}: "
        f"TTC={ttc_str}, zone overlap={zone_overlap:.0%}, "
        f"{lighting} lighting, duration={duration_frames} frames"
    )

    return IncidentDocument(
        event_id=event_id,
        camera_id=camera_id,
        vru_class=vru_class,
        risk=risk,
        environment=environment,
        evidence=evidence,
        duration_frames=duration_frames,
        start_time_ms=start_time_ms,
        end_time_ms=end_time_ms,
        summary_text=summary,
    )
