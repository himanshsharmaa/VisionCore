"""
VisionCore Configuration Management
Uses Pydantic Settings v2 for type-safe environment configuration.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class DatabaseSettings(BaseSettings):
    """MongoDB connection settings."""

    model_config = SettingsConfigDict(env_prefix="MONGODB_")

    uri: str = "mongodb://localhost:27017"
    db: str = "visioncore"


class QdrantSettings(BaseSettings):
    """Qdrant vector store settings."""

    model_config = SettingsConfigDict(env_prefix="QDRANT_")

    host: str = "localhost"
    port: int = 6333
    collection: str = "incidents"


class AtlasVectorSettings(BaseSettings):
    """MongoDB Atlas Vector Search settings."""

    model_config = SettingsConfigDict(env_prefix="ATLAS_")

    vector_index_name: str = "vector_index"
    vector_dimensions: int = 384


class YoloSettings(BaseSettings):
    """YOLO detection settings."""

    model_config = SettingsConfigDict(env_prefix="YOLO_")

    model_path: str = "models/yolov8n.pt"
    device: Literal["cpu", "cuda", "mps", "auto"] = "auto"
    conf_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    export_onnx: bool = True
    onnx_path: str = "models/yolov8n.onnx"

    # VRU COCO classes: 0=person, 1=bicycle, 3=motorcycle
    vru_class_ids: list[int] = Field(default_factory=lambda: [0, 1, 3])
    vru_class_names: list[str] = Field(default_factory=lambda: ["person", "bicycle", "motorcycle"])


class ByteTrackSettings(BaseSettings):
    """ByteTrack tracking settings."""

    model_config = SettingsConfigDict(env_prefix="BYTETRACK_")

    high_thresh: float = Field(default=0.6, ge=0.0, le=1.0)
    low_thresh: float = Field(default=0.1, ge=0.0, le=1.0)
    new_track_thresh: float = Field(default=0.3, ge=0.0, le=1.0)
    track_buffer: int = Field(default=30, ge=1)
    match_thresh: float = Field(default=0.8, ge=0.0, le=1.0)


class RiskSettings(BaseSettings):
    """Risk scoring settings."""

    model_config = SettingsConfigDict(env_prefix="RISK_")

    ttc_critical_sec: float = Field(default=1.5, gt=0.0)
    ttc_high_sec: float = Field(default=3.0, gt=0.0)
    ttc_medium_sec: float = Field(default=5.0, gt=0.0)
    area_expansion_rate: float = Field(default=0.15, gt=0.0)

    # Danger zone polygon as list of [x, y] normalized coordinates (0-1)
    danger_zone_polygon: list[list[float]] = Field(
        default_factory=lambda: [[0.3, 0.6], [0.7, 0.6], [0.7, 0.9], [0.3, 0.9]]
    )

    @field_validator("danger_zone_polygon", mode="before")
    @classmethod
    def parse_danger_zone(cls, v):
        if isinstance(v, str):
            import json

            return json.loads(v)
        return v


class LightingSettings(BaseSettings):
    """Lighting classification thresholds."""

    model_config = SettingsConfigDict(env_prefix="LIGHTING_")

    day_threshold: int = Field(default=120, ge=0, le=255)
    dusk_threshold: int = Field(default=60, ge=0, le=255)
    night_threshold: int = Field(default=30, ge=0, le=255)


class EmbeddingSettings(BaseSettings):
    """Embedding and reranking model settings."""

    model_config = SettingsConfigDict(env_prefix="")

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimensions: int = 384
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class LLMSettings(BaseSettings):
    """LLM provider settings."""

    model_config = SettingsConfigDict(env_prefix="")

    provider: Literal["ollama", "openai"] = "ollama"

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    ollama_temperature: float = Field(default=0.1, ge=0.0, le=2.0)

    # OpenAI-compatible
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    openai_temperature: float = Field(default=0.1, ge=0.0, le=2.0)


class RagSettings(BaseSettings):
    """RAG pipeline settings."""

    model_config = SettingsConfigDict(env_prefix="RAG_")

    retrieval_mode: Literal["dense_only", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    top_k: int = Field(default=20, ge=1, le=100)
    rerank_top_k: int = Field(default=5, ge=1, le=50)
    similarity_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    max_context_tokens: int = Field(default=4000, ge=500)


class APISettings(BaseSettings):
    """FastAPI server settings."""

    model_config = SettingsConfigDict(env_prefix="API_")

    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    workers: int = Field(default=1, ge=1)
    timeout: int = Field(default=300, ge=1)


class UISettings(BaseSettings):
    """Streamlit UI settings."""

    model_config = SettingsConfigDict(env_prefix="UI_")

    host: str = "0.0.0.0"
    port: int = Field(default=8501, ge=1, le=65535)


class EvalSettings(BaseSettings):
    """Evaluation settings."""

    model_config = SettingsConfigDict(env_prefix="EVAL_")

    cv_slice_categories: list[str] = Field(
        default_factory=lambda: ["day", "dusk", "night", "small", "occluded"]
    )
    golden_queries_path: str = "visioncore/evals/golden_queries.json"
    recall_at_k: int = Field(default=5, ge=1)
    mrr_at_k: int = Field(default=5, ge=1)
    citation_precision_threshold: float = Field(default=0.9, ge=0.0, le=1.0)
    abstention_accuracy_threshold: float = Field(default=0.95, ge=0.0, le=1.0)
    recall_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    deterministic_only: bool = False

    # DeepEval judge model
    deepeval_judge_model: str = "llama3.1:8b"
    deepeval_judge_provider: Literal["ollama", "openai"] = "ollama"


class Settings(BaseSettings):
    """Main application settings - aggregates all sub-settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        nested_model_default_partial_update=True,
    )

    # Project metadata
    project_name: str = "VisionCore"
    environment: Literal["development", "staging", "production"] = "development"
    debug: bool = True
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    demo_mode: bool = False

    # Vector backend selection
    vector_backend: Literal["atlas", "qdrant"] = "qdrant"

    # Sub-configurations
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    qdrant: QdrantSettings = Field(default_factory=QdrantSettings)
    atlas: AtlasVectorSettings = Field(default_factory=AtlasVectorSettings)
    yolo: YoloSettings = Field(default_factory=YoloSettings)
    bytetrack: ByteTrackSettings = Field(default_factory=ByteTrackSettings)
    risk: RiskSettings = Field(default_factory=RiskSettings)
    lighting: LightingSettings = Field(default_factory=LightingSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    rag: RagSettings = Field(default_factory=RagSettings)
    api: APISettings = Field(default_factory=APISettings)
    ui: UISettings = Field(default_factory=UISettings)
    eval: EvalSettings = Field(default_factory=EvalSettings)

    @field_validator("vector_backend", mode="before")
    @classmethod
    def normalize_vector_backend(cls, v):
        if isinstance(v, str):
            return v.lower()
        return v

    @property
    def models_dir(self) -> Path:
        """Path to models directory."""
        return Path(__file__).parent.parent / "models"

    @property
    def artifacts_dir(self) -> Path:
        """Path to artifacts directory."""
        return Path(__file__).parent.parent / "artifacts"

    @property
    def keyframes_dir(self) -> Path:
        """Path to keyframes directory."""
        return self.artifacts_dir / "keyframes"


# Global settings instance
settings = Settings()
