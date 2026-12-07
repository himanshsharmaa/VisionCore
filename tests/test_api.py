"""
API Integration Tests for VisionCore FastAPI endpoints.

Tests using httpx.AsyncClient with mocked/test MongoDB collections.
"""

from __future__ import annotations

import asyncio
import threading
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient
from visioncore.api.main import app
from visioncore.storage.schemas import (
    EnvironmentMeta,
    EvidenceArtifact,
    IncidentDocument,
    IngestVideoRequest,
    LightingCondition,
    RAGQueryRequest,
    RiskMetrics,
    RiskSeverity,
)


@pytest.fixture
async def async_client():
    """Create async test client."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client


@pytest.fixture
def sample_incident():
    """Create a sample incident for testing."""
    return IncidentDocument(
        event_id="test123",
        timestamp_utc=datetime.now(timezone.utc),
        camera_id="cam_01",
        vru_class="person",
        risk=RiskMetrics(
            severity=RiskSeverity.HIGH,
            min_ttc_sec=2.5,
            zone_overlap=0.7,
            track_id=42,
            track_age_frames=100,
            track_hits=95,
        ),
        environment=EnvironmentMeta(lighting=LightingCondition.DAY),
        evidence=EvidenceArtifact(
            keyframe_path="artifacts/keyframes/test123.jpg",
            bbox_history=[[100, 100, 200, 300]],
            confidence_history=[0.9],
        ),
        duration_frames=100,
        start_time_ms=0,
        end_time_ms=3333,
        summary_text="Test incident",
    )


class TestHealthEndpoint:
    """Tests for /health endpoint."""

    @patch("visioncore.api.main.MongoDB.get_database")
    async def test_health_healthy(self, mock_get_db, async_client):
        """Test health check with connected MongoDB."""
        mock_db = AsyncMock()
        mock_db.command = AsyncMock(return_value={"ok": 1})
        mock_get_db.return_value = mock_db

        with (
            patch("visioncore.config.settings.vector_backend", "qdrant"),
            patch("httpx.AsyncClient.get") as mock_get,
        ):
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_get.return_value = mock_resp

            resp = await async_client.get("/health")

        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["mongodb"] == "connected"
        assert data["vector_backend"] == "qdrant"

    @patch("visioncore.api.main.MongoDB.get_database")
    async def test_health_degraded(self, mock_get_db, async_client):
        """Test health check with disconnected MongoDB."""
        mock_get_db.side_effect = Exception("Connection failed")

        resp = await async_client.get("/health")

        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "degraded"
        assert data["mongodb"] == "disconnected"


class TestIngestEndpoint:
    """Tests for /api/v1/ingest/video endpoint."""

    async def test_ingest_video_not_found(self, async_client):
        """Test ingest with non-existent video file."""
        request = IngestVideoRequest(video_path="/nonexistent/video.mp4")
        resp = await async_client.post("/api/v1/ingest/video", json=request.model_dump())

        assert resp.status_code == 404

    @patch("visioncore.api.main._ingest_tasks", {})
    async def test_ingest_video_accepted(self, async_client, tmp_path):
        """Test successful video ingestion acceptance."""
        # Create dummy video file
        video_file = tmp_path / "test.mp4"
        video_file.write_bytes(b"dummy")

        request = IngestVideoRequest(video_path=str(video_file))
        resp = await async_client.post("/api/v1/ingest/video", json=request.model_dump())

        assert resp.status_code == 202
        data = resp.json()
        assert data["status"] == "accepted"
        assert "task_id" in data

    @patch("visioncore.api.main.process_video_background", new_callable=AsyncMock)
    async def test_upload_video_accepts_multipart_file(
        self, mock_process, async_client, tmp_path, monkeypatch
    ):
        """Test the dashboard's multipart upload flow."""
        from visioncore.api import main

        monkeypatch.setattr(main, "uploads_dir", tmp_path)
        resp = await async_client.post(
            "/api/v1/ingest/upload",
            files={"video": ("crossing.mp4", b"video-bytes", "video/mp4")},
            data={"min_severity": "LOW", "detector_backend": "onnx"},
        )

        assert resp.status_code == 202
        data = resp.json()
        assert data["status"] == "accepted"
        assert len(list(tmp_path.glob("*.mp4"))) == 1
        mock_process.assert_awaited_once()

    async def test_upload_video_rejects_unsupported_format(self, async_client):
        """Reject files that are not supported video formats."""
        resp = await async_client.post(
            "/api/v1/ingest/upload",
            files={"video": ("notes.txt", b"not a video", "text/plain")},
        )

        assert resp.status_code == 415

    @patch("visioncore.api.main.settings.demo_mode", True)
    async def test_video_processing_keeps_event_loop_responsive(self, monkeypatch):
        """Video inference should not block health and status requests."""
        import cv2
        import numpy as np
        from visioncore.api import main
        from visioncore.perception.detector import FrameDetections

        started = threading.Event()
        release = threading.Event()
        frames = [np.zeros((48, 64, 3), dtype=np.uint8) for _ in range(2)]

        class FakeCapture:
            def isOpened(self):
                return True

            def get(self, _property):
                return 30.0

            def read(self):
                if frames:
                    return True, frames.pop()
                return False, None

            def release(self):
                pass

        class BlockingDetector:
            def warmup(self, _frame_shape):
                pass

            def predict(self, _frame):
                started.set()
                release.wait()
                return FrameDetections(0, 0.0, (), 0.0)

        monkeypatch.setattr(cv2, "VideoCapture", lambda _path: FakeCapture())
        monkeypatch.setattr(
            "visioncore.perception.detector.create_detector",
            lambda **_kwargs: BlockingDetector(),
        )

        task_id = "ingest_responsiveness_test"
        main._ingest_tasks[task_id] = {"status": "accepted"}
        release_timer = threading.Timer(0.5, release.set)
        release_timer.start()
        processing_task = asyncio.create_task(
            main.process_video_background(
                task_id=task_id,
                video_path="fake.mp4",
                camera_id="test_cam",
                min_severity="LOW",
                min_duration_frames=1,
                detector_backend="onnx",
                save_annotated=False,
            )
        )

        try:
            await asyncio.sleep(0.05)
            assert started.is_set()
            assert not release.is_set(), "The event loop was blocked by synchronous inference"
        finally:
            release.set()
            release_timer.cancel()
            await processing_task

        task_status = main._ingest_tasks[task_id]["status"]
        main._ingest_tasks.pop(task_id, None)
        assert task_status == "completed"

    @patch("visioncore.api.main.settings.demo_mode", True)
    async def test_video_processing_ignores_non_vru_detections(self, monkeypatch):
        import cv2
        import numpy as np
        from visioncore.api import main
        from visioncore.perception.detector import Detection, FrameDetections

        frames = [np.zeros((48, 64, 3), dtype=np.uint8) for _ in range(2)]

        class FakeCapture:
            def isOpened(self):
                return True

            def get(self, property_id):
                return {
                    cv2.CAP_PROP_FPS: 30.0,
                    cv2.CAP_PROP_FRAME_COUNT: 2,
                    cv2.CAP_PROP_FRAME_WIDTH: 64,
                    cv2.CAP_PROP_FRAME_HEIGHT: 48,
                }.get(property_id, 0)

            def read(self):
                if frames:
                    return True, frames.pop()
                return False, None

            def release(self):
                pass

        class CarOnlyDetector:
            def warmup(self, _frame_shape):
                pass

            def predict(self, _frame):
                car = Detection(2, "car", 0.99, (24, 28, 44, 48), (34, 38, 20, 20))
                return FrameDetections(0, 0.0, (car,), 0.0)

        monkeypatch.setattr(cv2, "VideoCapture", lambda _path: FakeCapture())
        monkeypatch.setattr(
            "visioncore.perception.detector.create_detector",
            lambda **_kwargs: CarOnlyDetector(),
        )

        task_id = "ingest_non_vru_test"
        main._ingest_tasks[task_id] = {"status": "accepted"}
        try:
            await main.process_video_background(
                task_id=task_id,
                video_path="fake.mp4",
                camera_id="test_cam",
                min_severity="LOW",
                min_duration_frames=1,
                detector_backend="onnx",
                save_annotated=False,
            )
            task_status = main._ingest_tasks[task_id]["status"]
            incidents_count = main._ingest_tasks[task_id].get("incidents_count", 0)
        finally:
            main._ingest_tasks.pop(task_id, None)

        assert task_status == "completed"
        assert incidents_count == 0


class TestDemoMode:
    """Tests for running the dashboard without external storage services."""

    @patch("visioncore.api.main.settings.demo_mode", True)
    @patch("visioncore.api.main.MongoDB.get_database")
    async def test_demo_health_does_not_require_mongodb(self, mock_get_db):
        from visioncore.api.main import health_check

        health = await health_check()

        assert health.status == "healthy"
        assert health.mode == "demo"
        assert health.mongodb == "disconnected"
        mock_get_db.assert_not_called()

    @patch("visioncore.api.main.settings.demo_mode", True)
    async def test_demo_rag_returns_matching_incident_citations(self):
        from visioncore.api import main

        main._demo_incidents.clear()
        main._demo_incidents["event12345678"] = {
            "event_id": "event12345678",
            "summary_text": "person HIGH near-miss at crosswalk",
            "evidence": {"keyframe_path": "artifacts/keyframes/event12345678.jpg"},
        }

        try:
            result = await main.rag_query(RAGQueryRequest(query="person near-miss crosswalk"))
        finally:
            main._demo_incidents.clear()

        assert result.abstained is False
        assert result.cited_event_ids == ["event12345678"]
        assert result.retrieval_mode == "demo_keyword"


class TestIncidentsEndpoints:
    """Tests for /api/v1/incidents endpoints."""

    @patch("visioncore.api.main.get_incidents_collection")
    async def test_list_incidents_empty(self, mock_get_coll, async_client):
        """Test listing incidents with empty database."""
        mock_coll = AsyncMock()
        mock_coll.count_documents = AsyncMock(return_value=0)
        mock_coll.find = MagicMock(return_value=[])
        mock_get_coll.return_value = mock_coll

        resp = await async_client.get("/api/v1/incidents")

        assert resp.status_code == 200
        data = resp.json()
        assert data["items"] == []
        assert data["total"] == 0
        assert data["page"] == 1

    @patch("visioncore.api.main.get_incidents_collection")
    async def test_list_incidents_with_data(self, mock_get_coll, async_client, sample_incident):
        """Test listing incidents with data."""
        mock_coll = AsyncMock()
        mock_coll.count_documents = AsyncMock(return_value=1)

        # Mock cursor
        mock_cursor = AsyncMock()
        mock_cursor.__aiter__ = AsyncMock(
            return_value=iter([{**sample_incident.model_dump(), "_id": "507f1f77bcf86cd799439011"}])
        )
        mock_coll.find = MagicMock(return_value=mock_cursor)
        mock_get_coll.return_value = mock_coll

        resp = await async_client.get("/api/v1/incidents")

        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        assert len(data["items"]) == 1
        assert data["items"][0]["event_id"] == "test123"

    @patch("visioncore.api.main.get_incidents_collection")
    async def test_list_incidents_with_filters(self, mock_get_coll, async_client):
        """Test listing incidents with query filters."""
        mock_coll = AsyncMock()
        mock_coll.count_documents = AsyncMock(return_value=0)
        mock_coll.find = MagicMock(return_value=[])
        mock_get_coll.return_value = mock_coll

        resp = await async_client.get(
            "/api/v1/incidents",
            params={
                "vru_class": "person",
                "severity": "HIGH",
                "lighting": "day",
                "max_ttc_sec": 5.0,
                "camera_id": "cam_01",
                "page": 1,
                "page_size": 10,
            },
        )

        assert resp.status_code == 200
        # Verify filter was passed to count_documents
        mock_coll.count_documents.assert_called_once()
        filter_arg = mock_coll.count_documents.call_args[0][0]
        assert filter_arg["vru_class"] == "person"
        assert filter_arg["risk.severity"] == "HIGH"
        assert filter_arg["environment.lighting"] == "day"
        assert filter_arg["risk.min_ttc_sec"] == {"$lte": 5.0}
        assert filter_arg["camera_id"] == "cam_01"

    @patch("visioncore.api.main.get_incidents_collection")
    async def test_get_incident_found(self, mock_get_coll, async_client, sample_incident):
        """Test getting single incident by event_id."""
        mock_coll = AsyncMock()
        mock_coll.find_one = AsyncMock(return_value=sample_incident.model_dump())
        mock_get_coll.return_value = mock_coll

        resp = await async_client.get("/api/v1/incidents/test123")

        assert resp.status_code == 200
        data = resp.json()
        assert data["event_id"] == "test123"

    @patch("visioncore.api.main.get_incidents_collection")
    async def test_get_incident_not_found(self, mock_get_coll, async_client):
        """Test getting non-existent incident."""
        mock_coll = AsyncMock()
        mock_coll.find_one = AsyncMock(return_value=None)
        mock_get_coll.return_value = mock_coll

        resp = await async_client.get("/api/v1/incidents/nonexistent")

        assert resp.status_code == 404


class TestRootEndpoint:
    """Tests for root endpoint."""

    async def test_root(self, async_client):
        """Test API root endpoint."""
        resp = await async_client.get("/")

        assert resp.status_code == 200
        data = resp.json()
        assert data["name"] == "VisionCore API"
        assert "endpoints" in data


class TestRAGEndpoint:
    """Tests for /api/v1/rag/query endpoint (placeholder)."""

    async def test_rag_query(self, async_client):
        """Test RAG query placeholder response."""
        resp = await async_client.post(
            "/api/v1/rag/query",
            json={"query": "Show me near-miss incidents", "retrieval_mode": "hybrid_rerank"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["abstained"] is True
        assert "not yet implemented" in data["answer"]


class TestEvaluationsEndpoint:
    """Tests for /api/v1/evals/latest endpoint (placeholder)."""

    @patch("visioncore.api.main.get_eval_runs_collection")
    async def test_get_latest_eval_not_found(self, mock_get_coll, async_client):
        """Test getting latest eval when none exist."""
        mock_coll = AsyncMock()
        mock_coll.find_one = AsyncMock(return_value=None)
        mock_get_coll.return_value = mock_coll

        resp = await async_client.get("/api/v1/evals/latest")

        assert resp.status_code == 404


# ==============================================================================
# SCHEMA VALIDATION TESTS
# ==============================================================================


class TestSchemaValidation:
    """Test Pydantic schema validation."""

    def test_incident_document_valid(self, sample_incident):
        """Test valid incident document."""
        assert sample_incident.event_id == "test123"
        assert sample_incident.vru_class == "person"
        assert sample_incident.risk.severity == RiskSeverity.HIGH

    def test_incident_document_invalid_vru_class(self):
        """Test incident with invalid VRU class."""
        with pytest.raises(ValueError, match="Invalid vru_class"):
            IncidentDocument(
                event_id="test",
                timestamp_utc=datetime.now(timezone.utc),
                camera_id="cam_01",
                vru_class="invalid_class",
                risk=RiskMetrics(severity=RiskSeverity.LOW, track_id=1),
                environment=EnvironmentMeta(lighting=LightingCondition.DAY),
                evidence=EvidenceArtifact(keyframe_path="test.jpg"),
            )

    def test_risk_metrics_validation(self):
        """Test risk metrics field validation."""
        # Valid
        risk = RiskMetrics(
            severity=RiskSeverity.HIGH,
            track_id=1,
            min_ttc_sec=2.0,
            zone_overlap=0.5,
        )
        assert risk.min_ttc_sec == 2.0

        # Invalid TTC (negative)
        with pytest.raises(ValueError):
            RiskMetrics(severity=RiskSeverity.HIGH, track_id=1, min_ttc_sec=-1.0)

        # Invalid zone_overlap (>1)
        with pytest.raises(ValueError):
            RiskMetrics(severity=RiskSeverity.HIGH, track_id=1, zone_overlap=1.5)

    def test_ingest_request_validation(self):
        """Test ingest request validation."""
        req = IngestVideoRequest(
            video_path="/test/video.mp4",
            min_severity=RiskSeverity.MEDIUM,
            min_duration_frames=5,
            detector_backend="pytorch",
        )
        assert req.min_severity == RiskSeverity.MEDIUM

        # Invalid min_duration_frames
        with pytest.raises(ValueError):
            IngestVideoRequest(
                video_path="/test/video.mp4",
                min_duration_frames=0,
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
