"""
Hybrid Retriever with Cross-Encoder Reranking for VisionCore RAG.

Implements three retrieval modes:
- dense_only: Pure vector similarity search
- hybrid: Vector + metadata pre-filter
- hybrid_rerank: Hybrid + cross-encoder reranking (top-20 -> top-5)
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from sentence_transformers import CrossEncoder

from visioncore.config import settings
from visioncore.rag.query_parser import parse_query
from visioncore.storage.vector_index import VectorSearchResult, VectorStore, create_vector_store

# ==============================================================================
# RETRIEVAL MODES
# ==============================================================================

class RetrievalMode(str):
    DENSE_ONLY = "dense_only"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


# ==============================================================================
# CROSS-ENCODER RERANKER
# ==============================================================================

class Reranker:
    """Cross-encoder reranker for improving retrieval precision."""

    _instance: Reranker | None = None
    _model: CrossEncoder | None = None

    def __new__(cls) -> Reranker:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if self._model is None:
            model_name = settings.reranker_model
            self._model = CrossEncoder(model_name)
            print(f"Loaded reranker model: {model_name}")

    def rerank(
        self,
        query: str,
        documents: list[VectorSearchResult],
        top_k: int | None = None,
    ) -> list[VectorSearchResult]:
        """Rerank documents using cross-encoder."""
        if not documents:
            return []

        # Prepare pairs for cross-encoder
        pairs = [(query, r.document.summary_text or "") for r in documents]

        # Get scores
        scores = self._model.predict(pairs)

        # Combine with original results
        for i, result in enumerate(documents):
            result.metadata["rerank_score"] = float(scores[i])

        # Sort by rerank score descending
        reranked = sorted(documents, key=lambda r: r.metadata.get("rerank_score", 0), reverse=True)

        if top_k:
            reranked = reranked[:top_k]

        return reranked

    async def arerank(
        self,
        query: str,
        documents: list[VectorSearchResult],
        top_k: int | None = None,
    ) -> list[VectorSearchResult]:
        """Async rerank (runs in thread pool)."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.rerank, query, documents, top_k)


def get_reranker() -> Reranker:
    """Get singleton reranker instance."""
    return Reranker()


# ==============================================================================
# RETRIEVAL RESULT
# ==============================================================================

@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """Result of retrieval pipeline."""
    query: str
    text_query: str
    filters: dict[str, Any]
    mode: str
    results: list[VectorSearchResult]
    latency_ms: float
    total_candidates: int
    retrieval_metadata: dict[str, Any]


# ==============================================================================
# RETRIEVER
# ==============================================================================

class HybridRetriever:
    """
    Hybrid retriever supporting multiple retrieval modes.

    Modes:
    - dense_only: Pure vector similarity (no metadata filter)
    - hybrid: Vector similarity + metadata pre-filter
    - hybrid_rerank: Hybrid + cross-encoder reranking
    """

    def __init__(
        self,
        store: VectorStore | None = None,
        top_k: int = 20,
        rerank_top_k: int = 5,
        similarity_threshold: float = 0.3,
    ):
        self._store = store
        self.top_k = top_k
        self.rerank_top_k = rerank_top_k
        self.similarity_threshold = similarity_threshold
        self._reranker = get_reranker()

    @property
    def store(self) -> VectorStore:
        if self._store is None:
            raise RuntimeError("Vector store not initialized. Call initialize() first.")
        return self._store

    async def initialize(self) -> None:
        """Initialize vector store if not provided."""
        if self._store is None:
            self._store = await create_vector_store()

    async def retrieve(
        self,
        query: str,
        mode: Literal["dense_only", "hybrid", "hybrid_rerank"] = "hybrid_rerank",
        filters: dict[str, Any] | None = None,
    ) -> RetrievalResult:
        """
        Execute retrieval pipeline.

        Args:
            query: Natural language query
            mode: Retrieval mode
            filters: Optional pre-computed filters (from query parser)

        Returns:
            RetrievalResult with ranked documents
        """
        start_time = time.perf_counter()

        await self.initialize()

        # Parse query if filters not provided
        if filters is None:
            parsed = parse_query(query)
            text_query = parsed.text_query
            filters = parsed.filters
        else:
            text_query = query

        # Generate query embedding
        from visioncore.storage.vector_index import get_embedding_model
        embedding_model = get_embedding_model()
        query_embedding = await embedding_model.aencode([text_query])
        query_embedding = query_embedding[0]

        # Execute retrieval based on mode
        if mode == RetrievalMode.DENSE_ONLY:
            results = await self._dense_retrieve(query_embedding)
        elif mode == RetrievalMode.HYBRID:
            results = await self._hybrid_retrieve(query_embedding, filters)
        elif mode == RetrievalMode.HYBRID_RERANK:
            results = await self._hybrid_rerank_retrieve(query, query_embedding, filters)
        else:
            raise ValueError(f"Unknown retrieval mode: {mode}")

        # Filter by similarity threshold
        results = [r for r in results if r.score >= self.similarity_threshold]

        latency_ms = (time.perf_counter() - start_time) * 1000

        return RetrievalResult(
            query=query,
            text_query=text_query,
            filters=filters,
            mode=mode,
            results=results,
            latency_ms=latency_ms,
            total_candidates=len(results),
            retrieval_metadata={
                "similarity_threshold": self.similarity_threshold,
                "top_k": self.top_k,
                "rerank_top_k": self.rerank_top_k,
            },
        )

    async def _dense_retrieve(self, query_embedding: np.ndarray) -> list[VectorSearchResult]:
        """Pure vector similarity search."""
        results = await self.store.search(
            query_embedding,
            filter_dict=None,
            top_k=self.top_k,
        )
        return results

    async def _hybrid_retrieve(
        self,
        query_embedding: np.ndarray,
        filters: dict[str, Any] | None,
    ) -> list[VectorSearchResult]:
        """Vector search with metadata pre-filter."""
        results = await self.store.search(
            query_embedding,
            filter_dict=filters,
            top_k=self.top_k,
        )
        return results

    async def _hybrid_rerank_retrieve(
        self,
        query: str,
        query_embedding: np.ndarray,
        filters: dict[str, Any] | None,
    ) -> list[VectorSearchResult]:
        """Hybrid retrieval + cross-encoder reranking."""
        # First get more candidates for reranking
        candidates = await self.store.search(
            query_embedding,
            filter_dict=filters,
            top_k=self.top_k,
        )

        if not candidates:
            return []

        # Rerank top candidates
        reranked = await self._reranker.arerank(
            query,
            candidates,
            top_k=self.rerank_top_k,
        )

        return reranked


async def create_retriever(
    mode: str = "hybrid_rerank",
    **kwargs,
) -> HybridRetriever:
    """Factory to create and initialize retriever."""
    retriever = HybridRetriever(**kwargs)
    await retriever.initialize()
    return retriever


# ==============================================================================
# SIMPLE RETRIEVAL FUNCTION
# ==============================================================================

async def retrieve(
    query: str,
    mode: Literal["dense_only", "hybrid", "hybrid_rerank"] = "hybrid_rerank",
    top_k: int = 20,
    rerank_top_k: int = 5,
    filters: dict[str, Any] | None = None,
) -> RetrievalResult:
    """
    Convenience function for one-off retrieval.

    Args:
        query: Natural language query
        mode: Retrieval mode
        top_k: Initial candidates to retrieve
        rerank_top_k: Final results after reranking
        filters: Optional pre-computed filters

    Returns:
        RetrievalResult with ranked documents
    """
    retriever = HybridRetriever(
        top_k=top_k,
        rerank_top_k=rerank_top_k,
    )
    return await retriever.retrieve(query, mode=mode, filters=filters)


# ==============================================================================
# ABSTENTION CHECK
# ==============================================================================

def check_abstention(
    results: list[VectorSearchResult],
    min_results: int = 1,
    min_score: float = 0.3,
) -> tuple[bool, str]:
    """
    Check if retrieval should abstain.

    Returns:
        (should_abstain, reason)
    """
    if not results:
        return True, "No relevant incidents found in knowledge base"

    valid_results = [r for r in results if r.score >= min_score]
    if len(valid_results) < min_results:
        return True, f"Only {len(valid_results)} results above similarity threshold {min_score}"

    return False, ""


if __name__ == "__main__":
    """Test retriever."""
    async def test():
        retriever = HybridRetriever(top_k=10, rerank_top_k=3)
        await retriever.initialize()

        queries = [
            "Show me critical pedestrian near-misses at crosswalks",
            "Find high severity incidents at night",
        ]

        for q in queries:
            for mode in ["dense_only", "hybrid", "hybrid_rerank"]:
                result = await retriever.retrieve(q, mode=mode)
                print(f"\nQuery: {q} | Mode: {mode}")
                print(f"  Latency: {result.latency_ms:.1f}ms")
                print(f"  Candidates: {result.total_candidates}")
                for r in result.results[:3]:
                    print(f"    {r.event_id}: {r.score:.4f} ({r.document.vru_class}, {r.document.risk.severity})")

    asyncio.run(test())
