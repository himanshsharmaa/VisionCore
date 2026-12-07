"""Smoke test for VisionCore configuration."""
import pytest
from visioncore.config import settings


def test_settings_load():
    """Test that settings load correctly from defaults."""
    assert settings.project_name == "VisionCore"
    assert settings.environment == "development"
    assert settings.vector_backend in ("atlas", "qdrant")


def test_database_settings():
    """Test database configuration."""
    # URI and db may be overridden by env, just verify they load
    assert settings.database.uri is not None
    assert settings.database.db is not None
    assert "mongodb" in settings.database.uri.lower()


def test_yolo_settings():
    """Test YOLO detection configuration."""
    assert settings.yolo.model_path == "models/yolov8n.pt"
    assert settings.yolo.device in ("cpu", "cuda", "mps", "auto")
    assert 0.0 <= settings.yolo.conf_threshold <= 1.0
    assert 0.0 <= settings.yolo.iou_threshold <= 1.0
    assert settings.yolo.vru_class_ids == [0, 1, 3]
    assert settings.yolo.vru_class_names == ["person", "bicycle", "motorcycle"]


def test_risk_settings():
    """Test risk scoring configuration."""
    assert settings.risk.ttc_critical_sec > 0
    assert settings.risk.ttc_high_sec > settings.risk.ttc_critical_sec
    assert settings.risk.ttc_medium_sec > settings.risk.ttc_high_sec
    assert len(settings.risk.danger_zone_polygon) >= 3  # At least a triangle


def test_lighting_settings():
    """Test lighting classification thresholds."""
    assert settings.lighting.day_threshold > settings.lighting.dusk_threshold
    assert settings.lighting.dusk_threshold > settings.lighting.night_threshold
    assert 0 <= settings.lighting.night_threshold <= 255


def test_rag_settings():
    """Test RAG pipeline configuration."""
    assert settings.rag.retrieval_mode in ("dense_only", "hybrid", "hybrid_rerank")
    assert settings.rag.top_k >= settings.rag.rerank_top_k
    assert 0.0 <= settings.rag.similarity_threshold <= 1.0


def test_llm_settings():
    """Test LLM provider configuration."""
    assert settings.llm.provider in ("ollama", "openai")
    if settings.llm.provider == "ollama":
        assert settings.llm.ollama_base_url.startswith("http")
        assert settings.llm.ollama_temperature >= 0.0


def test_embedding_settings():
    """Test embedding model configuration."""
    assert settings.embedding.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.embedding.embedding_dimensions == 384
    assert settings.embedding.reranker_model == "cross-encoder/ms-marco-MiniLM-L-6-v2"


def test_eval_settings():
    """Test evaluation configuration."""
    assert settings.eval.recall_at_k > 0
    assert settings.eval.mrr_at_k > 0
    assert 0.0 <= settings.eval.citation_precision_threshold <= 1.0
    assert 0.0 <= settings.eval.abstention_accuracy_threshold <= 1.0
    assert 0.0 <= settings.eval.recall_threshold <= 1.0


def test_directories_exist():
    """Test that key directories exist."""
    assert settings.models_dir.exists() or settings.models_dir.parent.exists()
    assert settings.artifacts_dir.exists() or settings.artifacts_dir.parent.exists()
    assert settings.keyframes_dir.exists() or settings.keyframes_dir.parent.exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
