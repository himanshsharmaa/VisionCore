"""
VisionCore RAG Evaluation Module.

Runs retrieval ablation (dense_only vs hybrid vs hybrid_rerank) on Recall@5, MRR@5,
Citation Precision, Abstention Accuracy, and DeepEval Faithfulness/AnswerRelevancy.
"""
from __future__ import annotations

import asyncio
import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase

from visioncore.config import settings
from visioncore.rag.generator import GroundedGenerator, RAGResponse
from visioncore.rag.query_parser import parse_query
from visioncore.rag.retriever import (
    HybridRetriever,
    RetrievalResult,
)
from visioncore.storage.vector_index import VectorStore


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    """Retrieval evaluation metrics."""
    recall_at_5: float
    mrr_at_5: float
    citation_precision: float
    abstention_accuracy: float


@dataclass(frozen=True, slots=True)
class GenerationMetrics:
    """Generation evaluation metrics (DeepEval)."""
    faithfulness: float
    answer_relevancy: float


@dataclass(frozen=True, slots=True)
class RetrievalAblationResult:
    """Results for a single retrieval mode."""
    mode: str
    retrieval: RetrievalMetrics
    generation: GenerationMetrics | None = None


@dataclass(frozen=True, slots=True)
class RAGEvaluationResult:
    """Complete RAG evaluation result."""
    total_queries: int
    answerable_queries: int
    unanswerable_queries: int
    ablation_results: list[RetrievalAblationResult]
    overall_recall_at_5: float
    overall_mrr_at_5: float
    overall_citation_precision: float
    overall_abstention_accuracy: float
    overall_faithfulness: float | None = None
    overall_answer_relevancy: float | None = None
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class GoldenQuery:
    """Single golden query with ground truth."""
    id: str
    query: str
    expected_event_ids: list[str] = field(default_factory=list)
    filters: dict[str, Any] = field(default_factory=dict)
    is_answerable: bool = True


class RAGEvaluator:
    """
    RAG evaluator supporting multiple retrieval modes and DeepEval metrics.
    """

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        generator: Any | None = None,
        store: VectorStore | None = None,
        deterministic_only: bool = False,
    ):
        self.retriever = retriever
        self.generator = generator
        self.store = store
        self.deterministic_only = deterministic_only

        # DeepEval metrics
        self.faithfulness_metric = FaithfulnessMetric(threshold=0.5)
        self.answer_relevancy_metric = AnswerRelevancyMetric(threshold=0.5)

    async def initialize(self) -> None:
        """Initialize retriever and generator."""
        if self.retriever is None:
            self.retriever = HybridRetriever(
                top_k=settings.rag.top_k,
                rerank_top_k=settings.rag.rerank_top_k,
            )
            await self.retriever.initialize()

        if self.generator is None and not self.deterministic_only:
            self.generator = GroundedGenerator()

    def load_golden_queries(self, path: str | Path) -> list[GoldenQuery]:
        """Load golden queries from JSON file."""
        with open(path) as f:
            data = json.load(f)

        queries = []
        for q in data["answerable_queries"]:
            queries.append(GoldenQuery(
                id=q["id"],
                query=q["query"],
                expected_event_ids=q["expected_event_ids"],
                filters=q.get("filters", {}),
                is_answerable=True,
            ))
        for q in data["unanswerable_queries"]:
            queries.append(GoldenQuery(
                id=q["id"],
                query=q["query"],
                expected_event_ids=[],
                filters={},
                is_answerable=False,
            ))
        return queries

    def calculate_recall_at_k(
        self,
        retrieved_ids: list[str],
        expected_ids: list[str],
        k: int = 5,
    ) -> float:
        """Calculate Recall@K."""
        if not expected_ids:
            return 1.0  # No relevant docs to retrieve
        retrieved_set = set(retrieved_ids[:k])
        expected_set = set(expected_ids)
        return len(retrieved_set & expected_set) / len(expected_set)

    def calculate_mrr_at_k(
        self,
        retrieved_ids: list[str],
        expected_ids: list[str],
        k: int = 5,
    ) -> float:
        """Calculate MRR@K (Mean Reciprocal Rank)."""
        if not expected_ids:
            return 1.0

        expected_set = set(expected_ids)
        for i, rid in enumerate(retrieved_ids[:k]):
            if rid in expected_set:
                return 1.0 / (i + 1)
        return 0.0

    def calculate_citation_precision(
        self,
        cited_ids: list[str],
        retrieved_ids: list[str],
    ) -> float:
        """Calculate Citation Precision: fraction of cited IDs in top-K retrieved."""
        if not cited_ids:
            return 1.0
        cited_set = set(cited_ids)
        retrieved_set = set(retrieved_ids[:5])  # Top-5
        return len(cited_set & retrieved_set) / len(cited_set) if cited_set else 1.0

    def calculate_abstention_accuracy(
        self,
        is_answerable: bool,
        response_abstained: bool,
    ) -> float:
        """Calculate Abstention Accuracy."""
        if not is_answerable:
            # Should abstain
            return 1.0 if response_abstained else 0.0
        else:
            # Should not abstain
            return 1.0 if not response_abstained else 0.0

    async def evaluate_query(
        self,
        query: GoldenQuery,
        mode: Literal["dense_only", "hybrid", "hybrid_rerank"],
    ) -> tuple[RetrievalResult, RAGResponse | None]:
        """Evaluate a single query with given retrieval mode."""
        # Parse and retrieve
        parse_query(query.query)
        retrieval_results = await self.retriever.retrieve(
            query=query.query,
            mode=mode,
            filters=query.filters if query.filters else None,
        )

        # Generate answer (if not deterministic_only)
        rag_response = None
        if not self.deterministic_only and self.generator:
            rag_response = await self.generator.generate(query.query, retrieval_results)

        return retrieval_results, rag_response

    def evaluate_retrieval(
        self,
        query: GoldenQuery,
        retrieval_results: RetrievalResult,
    ) -> RetrievalMetrics:
        """Compute retrieval metrics for a query."""
        retrieved_ids = [r.event_id for r in retrieval_results.results]

        recall_at_5 = self.calculate_recall_at_k(
            retrieved_ids, query.expected_event_ids, k=5
        )
        mrr_at_5 = self.calculate_mrr_at_k(
            retrieved_ids, query.expected_event_ids, k=5
        )

        # Citation precision (only for answerable queries with generated response)
        # Will be computed after generation

        # Abstention accuracy
        len(retrieval_results.results)
        # Actual abstention determined later from generated response

        return RetrievalMetrics(
            recall_at_5=recall_at_5,
            mrr_at_5=mrr_at_5,
            citation_precision=1.0,  # Placeholder
            abstention_accuracy=1.0,  # Placeholder
        )

    def evaluate_generation(
        self,
        query: GoldenQuery,
        retrieval_results: RetrievalResult,
        rag_response: RAGResponse | None,
    ) -> tuple[float, float | None, float | None]:
        """Compute generation metrics (citation precision, abstention, DeepEval)."""
        if rag_response is None:
            return 1.0, None, None

        retrieved_ids = [r.event_id for r in retrieval_results.results]
        cited_ids = rag_response.cited_event_ids

        # Citation Precision
        citation_precision = self.calculate_citation_precision(cited_ids, retrieved_ids)

        # Abstention Accuracy
        self.calculate_abstention_accuracy(
            query.is_answerable,
            rag_response.abstained,
        )

        # DeepEval metrics (if not deterministic_only)
        faithfulness = None
        answer_relevancy = None

        if not self.deterministic_only and self.generator:
            try:
                # Prepare test case for DeepEval
                context = [r.document.summary_text or "" for r in retrieval_results.results[:5]]
                test_case = LLMTestCase(
                    input=query.query,
                    actual_output=rag_response.answer,
                    retrieval_context=context,
                )

                # Run metrics (these may need async or special handling)
                faithfulness = self.faithfulness_metric.measure(test_case)
                answer_relevancy = self.answer_relevancy_metric.measure(test_case)
            except Exception as e:
                print(f"DeepEval error for {query.id}: {e}")

        return citation_precision, faithfulness, answer_relevancy

    async def evaluate_all(
        self,
        queries: list[GoldenQuery],
        modes: list[str] = None,
    ) -> RAGEvaluationResult:
        """Run full evaluation across all queries and modes."""
        if modes is None:
            modes = ["dense_only", "hybrid", "hybrid_rerank"]
        await self.initialize()

        ablation_results = []
        all_latencies = []

        for mode in modes:
            print(f"\n=== Evaluating mode: {mode} ===")

            mode_recalls = []
            mode_mrrs = []
            mode_citation_precisions = []
            mode_abstention_accuracies = []
            mode_faithfulness = []
            mode_answer_relevancy = []

            for query in queries:
                retrieval_results, rag_response = await self.evaluate_query(query, mode)

                all_latencies.append(retrieval_results.latency_ms)
                retrieved_ids = [r.event_id for r in retrieval_results.results]

                # Retrieval metrics
                recall = self.calculate_recall_at_k(
                    [r.event_id for r in retrieval_results.results],
                    query.expected_event_ids, k=5
                )
                mrr = self.calculate_mrr_at_k(
                    [r.event_id for r in retrieval_results.results],
                    query.expected_event_ids, k=5
                )
                mode_recalls.append(recall)
                mode_mrrs.append(mrr)

                # Generation metrics
                if rag_response:
                    retrieved_ids = [r.event_id for r in retrieval_results.results]
                    citation_prec = self.calculate_citation_precision(
                        rag_response.cited_event_ids, retrieved_ids
                    )
                    abstention_acc = self.calculate_abstention_accuracy(
                        query.is_answerable, rag_response.abstained
                    )
                    mode_citation_precisions.append(citation_prec)
                    mode_abstention_accuracies.append(abstention_acc)

                    # DeepEval
                    if not self.deterministic_only:
                        citation_prec, faith, relevancy = self.evaluate_generation(
                            query, retrieval_results, rag_response
                        )
                        if faith is not None:
                            mode_faithfulness.append(faith)
                        if relevancy is not None:
                            mode_answer_relevancy.append(relevancy)
                else:
                    # No generation - use retrieval-based abstention
                    retrieved_count = len(retrieval_results.results)
                    actual_abstained = (retrieved_count == 0)
                    abstention_acc = self.calculate_abstention_accuracy(
                        query.is_answerable, actual_abstained
                    )
                    mode_abstention_accuracies.append(abstention_acc)
                    mode_citation_precisions.append(1.0)  # No citations to check

            # Aggregate
            ablations = RetrievalAblationResult(
                mode=mode,
                retrieval=RetrievalMetrics(
                    recall_at_5=statistics.mean(mode_recalls) if mode_recalls else 0.0,
                    mrr_at_5=statistics.mean(mode_mrrs) if mode_mrrs else 0.0,
                    citation_precision=statistics.mean(mode_citation_precisions) if mode_citation_precisions else 1.0,
                    abstention_accuracy=statistics.mean(mode_abstention_accuracies) if mode_abstention_accuracies else 1.0,
                ),
                generation=GenerationMetrics(
                    faithfulness=statistics.mean(mode_faithfulness) if mode_faithfulness else 0.0,
                    answer_relevancy=statistics.mean(mode_answer_relevancy) if mode_answer_relevancy else 0.0,
                ) if mode_faithfulness else None,
            )
            ablation_results.append(ablations)

            print(f"  {mode}: Recall@5={ablations.retrieval.recall_at_5:.3f}, "
                  f"MRR@5={ablations.retrieval.mrr_at_5:.3f}, "
                  f"CitationPrec={ablations.retrieval.citation_precision:.3f}, "
                  f"AbstainAcc={ablations.retrieval.abstention_accuracy:.3f}")

        # Overall metrics (use best mode)
        best_mode = max(ablation_results, key=lambda x: x.retrieval.recall_at_5)

        return RAGEvaluationResult(
            total_queries=len(queries),
            answerable_queries=sum(1 for q in queries if q.is_answerable),
            unanswerable_queries=sum(1 for q in queries if not q.is_answerable),
            ablation_results=ablation_results,
            overall_recall_at_5=best_mode.retrieval.recall_at_5,
            overall_mrr_at_5=best_mode.retrieval.mrr_at_5,
            overall_citation_precision=best_mode.retrieval.citation_precision,
            overall_abstention_accuracy=best_mode.retrieval.abstention_accuracy,
            overall_faithfulness=best_mode.generation.faithfulness if best_mode.generation else None,
            overall_answer_relevancy=best_mode.generation.answer_relevancy if best_mode.generation else None,
            latency_p50_ms=float(statistics.median(all_latencies)) if all_latencies else 0.0,
            latency_p95_ms=float(statistics.quantiles(all_latencies, n=20)[18]) if len(all_latencies) >= 20 else 0.0,
        )


async def run_rag_evaluation(
    queries_path: str = "visioncore/evals/golden_queries.json",
    deterministic_only: bool = False,
    modes: list[str] = None,
    output_path: str | None = None,
) -> RAGEvaluationResult:
    """Run full RAG evaluation."""
    if modes is None:
        modes = ["dense_only", "hybrid", "hybrid_rerank"]
    evaluator = RAGEvaluator(deterministic_only=deterministic_only)
    queries = evaluator.load_golden_queries(queries_path)

    result = await evaluator.evaluate_all(queries, modes)

    if output_path:
        save_evaluation_result(result, output_path)

    return result


def save_evaluation_result(
    result: RAGEvaluationResult,
    output_path: str | Path,
) -> None:
    """Save evaluation result to JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "total_queries": result.total_queries,
        "answerable_queries": result.answerable_queries,
        "unanswerable_queries": result.unanswerable_queries,
        "overall_recall_at_5": result.overall_recall_at_5,
        "overall_mrr_at_5": result.overall_mrr_at_5,
        "overall_citation_precision": result.overall_citation_precision,
        "overall_abstention_accuracy": result.overall_abstention_accuracy,
        "overall_faithfulness": result.overall_faithfulness,
        "overall_answer_relevancy": result.overall_answer_relevancy,
        "latency_p50_ms": result.latency_p50_ms,
        "latency_p95_ms": result.latency_p95_ms,
        "ablation_results": [
            {
                "mode": r.mode,
                "recall_at_5": r.retrieval.recall_at_5,
                "mrr_at_5": r.retrieval.mrr_at_5,
                "citation_precision": r.retrieval.citation_precision,
                "abstention_accuracy": r.retrieval.abstention_accuracy,
                "generation": {
                    "faithfulness": r.generation.faithfulness,
                    "answer_relevancy": r.generation.answer_relevancy,
                } if r.generation else None,
            }
            for r in result.ablation_results
        ],
    }

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"\nSaved RAG evaluation results to {output_path}")


def print_ablation_table(result: RAGEvaluationResult) -> None:
    """Print formatted ablation table."""
    print("\n" + "=" * 80)
    print("RAG RETRIEVAL ABLATION RESULTS")
    print("=" * 80)
    print(f"{'Mode':<20} {'Recall@5':>10} {'MRR@5':>10} {'CitPrec':>10} {'AbstAcc':>10} {'Faith':>10} {'Relv':>10}")
    print("-" * 80)

    for r in result.ablation_results:
        faith = f"{r.generation.faithfulness:.3f}" if r.generation else "N/A"
        relv = f"{r.generation.answer_relevancy:.3f}" if r.generation else "N/A"
        print(f"{r.mode:<20} {r.retrieval.recall_at_5:>10.3f} {r.retrieval.mrr_at_5:>10.3f} "
              f"{r.retrieval.citation_precision:>10.3f} {r.retrieval.abstention_accuracy:>10.3f} "
              f"{faith:>10} {relv:>10}")

    print("-" * 80)
    print(f"\nOverall: Recall@5={result.overall_recall_at_5:.3f}, "
          f"MRR@5={result.overall_mrr_at_5:.3f}, "
          f"CitationPrec={result.overall_citation_precision:.3f}, "
          f"AbstainAcc={result.overall_abstention_accuracy:.3f}")
    if result.overall_faithfulness is not None:
        print(f"Faithfulness={result.overall_faithfulness:.3f}, "
              f"AnswerRelevancy={result.overall_answer_relevancy:.3f}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="VisionCore RAG Evaluation")
    parser.add_argument("--golden-queries", default="visioncore/evals/golden_queries.json")
    parser.add_argument("--modes", nargs="+", default=["dense_only", "hybrid", "hybrid_rerank"])
    parser.add_argument("--deterministic-only", action="store_true")
    parser.add_argument("--output", default="artifacts/eval_rag_results.json")

    args = parser.parse_args()

    result = asyncio.run(run_rag_evaluation(
        queries_path=args.golden_queries,
        modes=args.modes,
        deterministic_only=args.deterministic_only,
        output_path=args.output,
    ))

    print_ablation_table(result)
