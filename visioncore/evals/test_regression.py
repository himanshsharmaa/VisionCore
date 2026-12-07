"""
Regression Gate Tests for VisionCore Evaluation Harness.

These tests enforce minimum quality thresholds and fail CI if regressions detected.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

# ==============================================================================
# REGRESSION THRESHOLDS
# ==============================================================================

class Thresholds:
    """Minimum quality thresholds for regression gating."""

    # CV thresholds
    CV_RECALL_THRESHOLD = 0.75          # Overall VRU recall
    CV_P99_LATENCY_MS = 30.0            # ONNX CPU p99 latency
    CV_P50_LATENCY_MS = 25.0            # ONNX CPU p50 latency

    # RAG retrieval thresholds
    RAG_RECALL_AT_5 = 0.75              # Recall@5
    RAG_MRR_AT_5 = 0.60                 # MRR@5
    RAG_CITATION_PRECISION = 0.90       # Citation Precision
    RAG_ABSTENTION_ACCURACY = 0.95      # Abstention Accuracy

    # RAG generation thresholds (DeepEval)
    RAG_FAITHFULNESS = 0.70             # Faithfulness
    RAG_ANSWER_RELEVANCY = 0.70         # Answer Relevancy


# ==============================================================================
# TEST FIXTURES
# ==============================================================================

@pytest.fixture
def cv_benchmark_path():
    """Path to CV benchmark results."""
    return Path("artifacts/eval_cv_results.json")


@pytest.fixture
def rag_eval_path():
    """Path to RAG evaluation results."""
    return Path("artifacts/eval_rag_results.json")


@pytest.fixture
def golden_queries_path():
    """Path to golden queries."""
    return Path("visioncore/evals/golden_queries.json")


# ==============================================================================
# CV REGRESSION TESTS
# ==============================================================================

class TestCVRegression:
    """Tests for CV benchmark regression detection."""

    def test_cv_results_file_exists(self, cv_benchmark_path):
        """CV benchmark results file must exist."""
        assert cv_benchmark_path.exists(), f"CV results not found at {cv_benchmark_path}"

    def test_cv_overall_recall_threshold(self, cv_benchmark_path):
        """Overall VRU recall must meet threshold."""
        with open(cv_benchmark_path) as f:
            results = json.load(f)

        assert len(results) > 0, "No CV results found"

        # Check each result (each backend/video combination)
        for result in results:
            overall_recall = result.get("overall_recall", 0)
            backend = result.get("backend", "unknown")

            assert overall_recall >= Thresholds.CV_RECALL_THRESHOLD, (
                f"CV recall {overall_recall:.3f} below threshold "
                f"{Thresholds.CV_RECALL_THRESHOLD} for {backend} backend"
            )

    def test_cv_latency_thresholds(self, cv_benchmark_path):
        """Latency percentiles must meet thresholds (ONNX backend)."""
        with open(cv_benchmark_path) as f:
            results = json.load(f)

        onnx_results = [r for r in results if r.get("backend") == "onnx"]

        if onnx_results:
            for result in onnx_results:
                latency = result.get("latency", {})
                p50 = latency.get("p50_ms", float('inf'))
                p99 = latency.get("p99_ms", float('inf'))

                assert p50 <= Thresholds.CV_P50_LATENCY_MS, (
                    f"ONNX p50 latency {p50:.1f}ms exceeds "
                    f"{Thresholds.CV_P50_LATENCY_MS}ms threshold"
                )
                assert p99 <= Thresholds.CV_P99_LATENCY_MS, (
                    f"ONNX p99 latency {p99:.1f}ms exceeds "
                    f"{Thresholds.CV_P99_LATENCY_MS}ms threshold"
                )

    def test_cv_sliced_recall_no_regression(self, cv_benchmark_path):
        """Sliced recall should not have catastrophic drops."""
        with open(cv_benchmark_path) as f:
            results = json.load(f)

        # Define minimum per-slice thresholds
        slice_minimums = {
            "day": 0.80,
            "night": 0.60,
            "dusk": 0.65,
            "small": 0.50,
            "occluded": 0.45,
        }

        for result in results:
            recall_slices = result.get("recall_by_slice", {})
            for slice_name, min_recall in slice_minimums.items():
                if slice_name in recall_slices:
                    actual = recall_slices[slice_name]
                    assert actual >= min_recall, (
                        f"Slice '{slice_name}' recall {actual:.3f} below "
                        f"minimum {min_recall}"
                    )


# ==============================================================================
# RAG REGRESSION TESTS
# ==============================================================================

class TestRAGRegression:
    """Tests for RAG evaluation regression detection."""

    def test_rag_results_file_exists(self, rag_eval_path):
        """RAG evaluation results file must exist."""
        assert rag_eval_path.exists(), f"RAG results not found at {rag_eval_path}"

    def test_rag_recall_at_5_threshold(self, rag_eval_path):
        """Recall@5 must meet threshold."""
        with open(rag_eval_path) as f:
            results = json.load(f)

        overall_recall = results.get("overall_recall_at_5", 0)
        assert overall_recall >= Thresholds.RAG_RECALL_AT_5, (
            f"RAG Recall@5 {overall_recall:.3f} below threshold "
            f"{Thresholds.RAG_RECALL_AT_5}"
        )

    def test_rag_mrr_at_5_threshold(self, rag_eval_path):
        """MRR@5 must meet threshold."""
        with open(rag_eval_path) as f:
            results = json.load(f)

        overall_mrr = results.get("overall_mrr_at_5", 0)
        assert overall_mrr >= Thresholds.RAG_MRR_AT_5, (
            f"RAG MRR@5 {overall_mrr:.3f} below threshold "
            f"{Thresholds.RAG_MRR_AT_5}"
        )

    def test_rag_citation_precision_threshold(self, rag_eval_path):
        """Citation Precision must meet threshold."""
        with open(rag_eval_path) as f:
            results = json.load(f)

        citation_prec = results.get("overall_citation_precision", 0)
        assert citation_prec >= Thresholds.RAG_CITATION_PRECISION, (
            f"RAG Citation Precision {citation_prec:.3f} below threshold "
            f"{Thresholds.RAG_CITATION_PRECISION}"
        )

    def test_rag_abstention_accuracy_threshold(self, rag_eval_path):
        """Abstention Accuracy must meet threshold."""
        with open(rag_eval_path) as f:
            results = json.load(f)

        abstention_acc = results.get("overall_abstention_accuracy", 0)
        assert abstention_acc >= Thresholds.RAG_ABSTENTION_ACCURACY, (
            f"RAG Abstention Accuracy {abstention_acc:.3f} below threshold "
            f"{Thresholds.RAG_ABSTENTION_ACCURACY}"
        )

    def test_rag_ablation_modes_present(self, rag_eval_path):
        """All three retrieval modes must be evaluated."""
        with open(rag_eval_path) as f:
            results = json.load(f)

        ablation = results.get("ablation_results", [])
        modes = {r["mode"] for r in ablation}

        required_modes = {"dense_only", "hybrid", "hybrid_rerank"}
        assert required_modes.issubset(modes), (
            f"Missing retrieval modes. Found: {modes}, Required: {required_modes}"
        )

    def test_hybrid_rerank_best_or_equal(self, rag_eval_path):
        """hybrid_rerank should perform at least as well as other modes."""
        with open(rag_eval_path) as f:
            results = json.load(f)

        ablation = results.get("ablation_results", [])
        mode_results = {r["mode"]: r["recall_at_5"] for r in ablation}

        if "hybrid_rerank" in mode_results and "hybrid" in mode_results:
            rerank_recall = mode_results["hybrid_rerank"]
            hybrid_recall = mode_results["hybrid"]

            # Allow small tolerance (1%)
            assert rerank_recall >= hybrid_recall - 0.01, (
                f"hybrid_rerank recall {rerank_recall:.3f} worse than "
                f"hybrid {hybrid_recall:.3f}"
            )

    def test_dense_only_worse_or_equal(self, rag_eval_path):
        """dense_only should not outperform hybrid modes (sanity check)."""
        with open(rag_eval_path) as f:
            results = json.load(f)

        ablation = results.get("ablation_results", [])
        mode_results = {r["mode"]: r["recall_at_5"] for r in ablation}

        if "dense_only" in mode_results and "hybrid" in mode_results:
            dense_recall = mode_results["dense_only"]
            hybrid_recall = mode_results["hybrid"]

            # dense_only should not significantly beat hybrid
            assert dense_recall <= hybrid_recall + 0.05, (
                f"dense_only recall {dense_recall:.3f} unexpectedly beats "
                f"hybrid {hybrid_recall:.3f}"
            )


# ==============================================================================
# DEEPEVAL REGRESSION TESTS (only run if DeepEval results present)
# ==============================================================================

class TestDeepEvalRegression:
    """Tests for DeepEval metric regressions."""

    def test_faithfulness_threshold(self, rag_eval_path):
        """Faithfulness must meet threshold."""
        with open(rag_eval_path) as f:
            results = json.load(f)

        faithfulness = results.get("overall_faithfulness")
        if faithfulness is not None:
            assert faithfulness >= Thresholds.RAG_FAITHFULNESS, (
                f"Faithfulness {faithfulness:.3f} below threshold "
                f"{Thresholds.RAG_FAITHFULNESS}"
            )

    def test_answer_relevancy_threshold(self, rag_eval_path):
        """Answer Relevancy must meet threshold."""
        with open(rag_eval_path) as f:
            results = json.load(f)

        relevancy = results.get("overall_answer_relevancy")
        if relevancy is not None:
            assert relevancy >= Thresholds.RAG_ANSWER_RELEVANCY, (
                f"Answer Relevancy {relevancy:.3f} below threshold "
                f"{Thresholds.RAG_ANSWER_RELEVANCY}"
            )


# ==============================================================================
# GOLDEN QUERIES VALIDATION
# ==============================================================================

class TestGoldenQueries:
    """Tests for golden query dataset integrity."""

    def test_golden_queries_file_exists(self, golden_queries_path):
        """Golden queries file must exist."""
        assert golden_queries_path.exists(), "golden_queries.json not found"

    def test_golden_queries_structure(self, golden_queries_path):
        """Golden queries must have correct structure."""
        with open(golden_queries_path) as f:
            data = json.load(f)

        assert "answerable_queries" in data
        assert "unanswerable_queries" in data
        assert len(data["answerable_queries"]) == 45
        assert len(data["unanswerable_queries"]) == 15

    def test_answerable_queries_have_event_ids(self, golden_queries_path):
        """Answerable queries must have expected_event_ids."""
        with open(golden_queries_path) as f:
            data = json.load(f)

        for q in data["answerable_queries"]:
            assert "expected_event_ids" in q
            assert isinstance(q["expected_event_ids"], list)
            assert len(q["expected_event_ids"]) > 0
            assert all(isinstance(eid, str) and len(eid) > 0 for eid in q["expected_event_ids"])

    def test_unanswerable_queries_empty(self, golden_queries_path):
        """Unanswerable queries must have empty expected_event_ids."""
        with open(golden_queries_path) as f:
            data = json.load(f)

        for q in data["unanswerable_queries"]:
            assert "expected_event_ids" in q
            assert q["expected_event_ids"] == []

    def test_unique_query_ids(self, golden_queries_path):
        """All query IDs must be unique."""
        with open(golden_queries_path) as f:
            data = json.load(f)

        all_ids = [q["id"] for q in data["answerable_queries"]] + \
                  [q["id"] for q in data["unanswerable_queries"]]

        assert len(all_ids) == len(set(all_ids)), "Duplicate query IDs found"


# ==============================================================================
# MAIN
# ==============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
