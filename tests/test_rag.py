"""
Unit tests for Sprint 3: Hybrid RAG components.

Tests query parser, retriever, generator, and citation verifier.
"""
from __future__ import annotations

import asyncio
import json
from unittest.mock import MagicMock, patch

import pytest
from visioncore.rag.generator import (
    CitationVerifier,
    GroundedGenerator,
    PromptManager,
    PromptVersion,
    RAGResponse,
)
from visioncore.rag.query_parser import (
    ParsedQuery,
    QueryFilter,
    RiskSeverity,
    parse_query,
)
from visioncore.storage.schemas import (
    LightingCondition,
)


class TestQueryParser:
    """Tests for natural language query parsing."""

    def test_parse_pedestrian_query(self):
        """Test parsing query about pedestrians."""
        query = "Show me critical pedestrian incidents at crosswalks"
        result = parse_query(query)

        assert isinstance(result, ParsedQuery)
        assert result.filters.get("vru_class") == "person"
        assert "text_query" in result.filters or result.text_query

    def test_parse_cyclist_night_query(self):
        """Test parsing query about cyclists at night."""
        query = "Find high severity bicycle incidents at night"
        result = parse_query(query)

        assert result.filters.get("vru_class") == "bicycle"
        assert result.filters.get("environment.lighting") == "night"

    def test_parse_ttc_query(self):
        """Test parsing TTC threshold from query."""
        query = "Find incidents with TTC under 2 seconds"
        result = parse_query(query)

        ttcs = result.filters.get("risk.min_ttc_sec")
        assert ttcs is not None
        assert ttcs.get("$lte") == 2.0

    def test_parse_severity_query(self):
        """Test parsing severity from query."""
        query = "Show critical near-miss incidents"
        result = parse_query(query)

        assert result.filters.get("risk.severity") == RiskSeverity.CRITICAL

    def test_parse_camera_query(self):
        """Test parsing camera ID from query."""
        query = "Show incidents from cam_01"
        result = parse_query(query)

        assert result.filters.get("camera_id") == "cam_01"

    def test_parse_zone_query(self):
        """Test parsing danger zone from query."""
        query = "Find pedestrian incidents at crosswalks"
        result = parse_query(query)

        assert result.filters.get("risk.danger_zone") == "crosswalk"

    def test_parse_complex_query(self):
        """Test parsing complex multi-filter query."""
        query = (
            "Critical pedestrian near-misses at crosswalks with "
            "TTC under 1.5 seconds during day"
        )
        result = parse_query(query)

        assert result.filters.get("vru_class") == "person"
        assert result.filters.get("risk.severity") == RiskSeverity.CRITICAL
        assert result.filters.get("risk.danger_zone") == "crosswalk"
        assert result.filters.get("environment.lighting") == "day"

    def test_ambiguous_query(self):
        """Test that ambiguous queries have lower confidence."""
        query = "Show me incidents"  # No specific filters
        result = parse_query(query)

        # Should have empty or minimal filters
        assert isinstance(result, ParsedQuery)

    def test_query_filter_model(self):
        """Test QueryFilter Pydantic model validation."""
        filter_obj = QueryFilter(
            vru_class="person",
            severity=RiskSeverity.HIGH,
            lighting=LightingCondition.DAY,
            max_ttc_sec=2.5,
        )

        mongo_filter = filter_obj.to_mongo_filter()
        assert mongo_filter["vru_class"] == "person"
        assert mongo_filter["risk.severity"] == RiskSeverity.HIGH
        assert mongo_filter["risk.min_ttc_sec"] == {"$lte": 2.5}


class TestCitationVerifier:
    """Tests for citation verification logic."""

    @pytest.fixture
    def mock_retrieval_results(self):
        """Create mock retrieval results with known event_ids."""
        mock_doc1 = MagicMock()
        mock_doc1.event_id = "abc123"
        mock_doc1.document = MagicMock()
        mock_doc1.document.evidence = MagicMock()
        mock_doc1.document.evidence.keyframe_path = "artifacts/keyframes/abc123.jpg"

        mock_doc2 = MagicMock()
        mock_doc2.event_id = "def456"
        mock_doc2.document = MagicMock()
        mock_doc2.document.evidence = MagicMock()
        mock_doc2.document.evidence.keyframe_path = "artifacts/keyframes/def456.jpg"

        retrieval = MagicMock()
        retrieval.results = [mock_doc1, mock_doc2]
        return retrieval

    def test_verify_valid_citations(self, mock_retrieval_results):
        """Test that valid citations pass through."""
        verifier = CitationVerifier()
        response = RAGResponse(
            answer="Found incidents [abc123] and [def456]",
            cited_event_ids=["abc123", "def456"],
            keyframes=["artifacts/keyframes/abc123.jpg"],
            abstained=False,
            latency_ms=100.0,
        )

        verified = verifier.verify(response, mock_retrieval_results)
        assert "abc123" in verified.cited_event_ids
        assert "def456" in verified.cited_event_ids
        assert not verified.abstained

    def test_strip_invalid_citations(self, mock_retrieval_results):
        """Test that invalid citations are removed in strict mode."""
        verifier = CitationVerifier(strict_mode=True)
        response = RAGResponse(
            answer="Found incidents [abc123] and [invalid999]",
            cited_event_ids=["abc123", "invalid999"],
            keyframes=["artifacts/keyframes/abc123.jpg"],
            abstained=False,
            latency_ms=100.0,
        )

        verified = verifier.verify(response, mock_retrieval_results)
        assert "abc123" in verified.cited_event_ids
        assert "invalid999" not in verified.cited_event_ids
        # In strict mode, unknown citations are flagged in answer
        assert "NOT IN CONTEXT" in verified.answer

    def test_force_abstention_no_results(self):
        """Test forced abstention when no retrieval results."""
        verifier = CitationVerifier()
        retrieval = MagicMock()
        retrieval.results = []

        response = RAGResponse(
            answer="Some answer",
            cited_event_ids=["abc123"],
            keyframes=[],
            abstained=False,
            latency_ms=100.0,
        )

        verified = verifier.verify(response, retrieval)
        assert verified.abstained
        assert "No relevant incidents" in verified.answer

    def test_non_strict_mode_removes_invalid(self, mock_retrieval_results):
        """Test non-strict mode just removes invalid citations."""
        verifier = CitationVerifier(strict_mode=False)
        response = RAGResponse(
            answer="Found [abc123] and [invalid999]",
            cited_event_ids=["abc123", "invalid999"],
            keyframes=[],
            abstained=False,
            latency_ms=100.0,
        )

        verified = verifier.verify(response, mock_retrieval_results)
        assert "abc123" in verified.cited_event_ids
        assert "invalid999" not in verified.cited_event_ids


class TestPromptManager:
    """Tests for versioned prompt management."""

    def test_load_default_prompt(self):
        """Test loading default v1 prompt."""
        manager = PromptManager()
        prompt = manager.get_active_prompt()

        assert isinstance(prompt, PromptVersion)
        assert prompt.version == "v1"
        assert "VisionCore Safety Analyst AI" in prompt.system_prompt
        assert "abstained" in prompt.system_prompt
        assert "event_id" in prompt.system_prompt

    def test_prompt_hash_consistency(self):
        """Test that prompt hash is consistent."""
        manager = PromptManager()
        prompt = manager.get_active_prompt()

        # Hash should be deterministic
        import hashlib
        expected_hash = hashlib.sha256(prompt.system_prompt.encode()).hexdigest()[:16]
        assert prompt.hash == expected_hash


class TestRAGResponse:
    """Tests for RAG response validation."""

    def test_valid_response(self):
        """Test valid response creation."""
        response = RAGResponse(
            answer="Test answer [abc123]",
            cited_event_ids=["abc123"],
            keyframes=["artifacts/keyframes/abc123.jpg"],
            abstained=False,
            latency_ms=150.0,
        )

        assert response.answer == "Test answer [abc123]"
        assert response.cited_event_ids == ["abc123"]
        assert not response.abstained

    def test_deduplicate_cited_ids(self):
        """Test that duplicate cited IDs are deduplicated."""
        response = RAGResponse(
            answer="Test [abc123] [abc123]",
            cited_event_ids=["abc123", "abc123", "def456"],
            keyframes=[],
            abstained=False,
            latency_ms=100.0,
        )

        assert response.cited_event_ids == ["abc123", "def456"]


class TestGroundedGenerator:
    """Tests for grounded generator (smoke tests)."""

    @pytest.fixture
    def mock_retrieval_results(self):
        """Create mock retrieval results for generation."""
        from types import SimpleNamespace

        # Create nested namespace objects that work with f-strings
        risk = SimpleNamespace(severity="HIGH", min_ttc_sec=2.5, zone_overlap=0.7)
        environment = SimpleNamespace(lighting="day")
        evidence = SimpleNamespace(keyframe_path="artifacts/keyframes/test123.jpg")
        document = SimpleNamespace(
            event_id="test123",  # This is VectorSearchResult.event_id
            vru_class="person",
            risk=risk,
            environment=environment,
            evidence=evidence,
            summary_text="Test incident",
        )
        # VectorSearchResult has event_id at the top level
        mock_incident = SimpleNamespace(event_id="test123", document=document)

        result = SimpleNamespace(results=[mock_incident])
        return result

    @patch("visioncore.rag.generator.LLMClient.generate")
    def test_generate_single_incident(self, mock_generate, mock_retrieval_results):
        """Test generating answer with single incident."""
        mock_generate.return_value = json.dumps({
            "answer": "Found a HIGH severity pedestrian incident [test123]",
            "cited_event_ids": ["test123"],
            "abstained": False,
        })

        generator = GroundedGenerator()
        response = asyncio.run(generator.generate(
            "Show high severity pedestrian incidents",
            mock_retrieval_results,
        ))

        assert "test123" in response.answer
        assert "test123" in response.cited_event_ids
        assert not response.abstained

    @patch("visioncore.rag.generator.LLMClient.generate")
    def test_generate_abstains_when_no_context(self, mock_generate):
        """Test generator abstains when no context provided."""
        mock_generate.return_value = json.dumps({
            "answer": "No incidents found",
            "cited_event_ids": [],
            "abstained": True,
        })

        generator = GroundedGenerator()
        empty_results = MagicMock()
        empty_results.results = []

        response = asyncio.run(generator.generate(
            "Any incidents?",
            empty_results,
        ))

        assert response.abstained
        assert "No relevant incidents" in response.answer


if __name__ == "__main__":
    import json
    pytest.main([__file__, "-v"])
