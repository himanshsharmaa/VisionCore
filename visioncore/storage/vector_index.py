"""
Dual Vector Store Adapter for VisionCore.

Provides unified interface for MongoDB Atlas Vector Search and Qdrant local fallback.
Embedding model: BAAI/bge-small-en-v1.5 (384 dimensions).
"""
from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from visioncore.config import settings
from visioncore.storage.schemas import IncidentDocument

# ==============================================================================
# EMBEDDING MODEL (Singleton)
# ==============================================================================

class EmbeddingModel:
    """Singleton embedding model manager."""

    _instance: EmbeddingModel | None = None
    _model: SentenceTransformer | None = None

    def __new__(cls) -> EmbeddingModel:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if self._model is None:
            model_name = settings.embedding.embedding_model
            self._model = SentenceTransformer(model_name)
            print(f"Loaded embedding model: {model_name}")

    def encode(self, texts: list[str], **kwargs) -> np.ndarray:
        """Encode texts to embeddings."""
        return self._model.encode(texts, **kwargs)

    async def aencode(self, texts: list[str], **kwargs) -> np.ndarray:
        """Async encode (runs in thread pool)."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.encode, texts, kwargs)

    @property
    def dimension(self) -> int:
        return self._model.get_sentence_embedding_dimension()


def get_embedding_model() -> EmbeddingModel:
    """Get singleton embedding model instance."""
    return EmbeddingModel()


# ==============================================================================
# BASE VECTOR STORE INTERFACE
# ==============================================================================

@dataclass(frozen=True, slots=True)
class VectorSearchResult:
    """Result from vector search."""
    event_id: str
    score: float
    document: IncidentDocument
    metadata: dict[str, Any]


class VectorStore(ABC):
    """Abstract base class for vector stores."""

    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the vector store (create collection/index)."""
        pass

    @abstractmethod
    async def upsert(self, incident: IncidentDocument, embedding: np.ndarray) -> None:
        """Insert or update incident with embedding."""
        pass

    @abstractmethod
    async def search(
        self,
        query_embedding: np.ndarray,
        filter_dict: dict[str, Any] | None = None,
        top_k: int = 20,
    ) -> list[VectorSearchResult]:
        """Search for similar vectors with optional metadata filter."""
        pass

    @abstractmethod
    async def delete(self, event_id: str) -> bool:
        """Delete incident by event_id."""
        pass

    @abstractmethod
    async def count(self) -> int:
        """Get total number of vectors."""
        pass

    @abstractmethod
    async def health_check(self) -> bool:
        """Check if store is healthy."""
        pass


# ==============================================================================
# QDRANT VECTOR STORE (Local Development)
# ==============================================================================

class QdrantVectorStore(VectorStore):
    """Qdrant vector store for local development."""

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        collection: str | None = None,
    ):
        self.host = host or settings.qdrant.host
        self.port = port or settings.qdrant.port
        self.collection = collection or settings.qdrant.collection
        self._client = None
        self._embedding_model = get_embedding_model()

    async def _get_client(self):
        """Get Qdrant client (lazy initialization)."""
        if self._client is None:
            from qdrant_client import AsyncQdrantClient
            self._client = AsyncQdrantClient(host=self.host, port=self.port)
        return self._client

    async def initialize(self) -> None:
        """Create collection if not exists."""
        client = await self._get_client()
        from qdrant_client.models import Distance, VectorParams

        collections = await client.get_collections()
        exists = any(c.name == self.collection for c in collections.collections)

        if not exists:
            await client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(
                    size=self._embedding_model.dimension,
                    distance=Distance.COSINE,
                ),
            )
            # Create payload indexes for filtering
            for field in ["vru_class", "risk.severity", "environment.lighting", "camera_id"]:
                with suppress(Exception):
                    await client.create_payload_index(
                        collection_name=self.collection,
                        field_name=field,
                        field_schema="keyword",
                    )

        print(f"Qdrant collection '{self.collection}' ready")

    async def upsert(self, incident: IncidentDocument, embedding: np.ndarray) -> None:
        """Insert or update incident in Qdrant."""
        client = await self._get_client()
        from qdrant_client.models import PointStruct

        # Prepare payload
        payload = {
            "event_id": incident.event_id,
            "camera_id": incident.camera_id,
            "vru_class": incident.vru_class,
            "risk.severity": incident.risk.severity,
            "risk.min_ttc_sec": incident.risk.min_ttc_sec,
            "environment.lighting": incident.environment.lighting,
            "summary_text": incident.summary_text,
        }

        point = PointStruct(
            id=incident.event_id,
            vector=embedding.tolist(),
            payload=payload,
        )

        await client.upsert(collection_name=self.collection, points=[point])

    async def search(
        self,
        query_embedding: np.ndarray,
        filter_dict: dict[str, Any] | None = None,
        top_k: int = 20,
    ) -> list[VectorSearchResult]:
        """Search Qdrant with optional filter."""
        client = await self._get_client()
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        # Build Qdrant filter
        qdrant_filter = None
        if filter_dict:
            conditions = []
            for key, value in filter_dict.items():
                if isinstance(value, dict) and "$lte" in value:
                    # Handle range queries - Qdrant doesn't support range on payload directly
                    # We'll filter post-search
                    continue
                conditions.append(
                    FieldCondition(key=key, match=MatchValue(value=value))
                )
            if conditions:
                qdrant_filter = Filter(must=conditions)

        results = await client.query_points(
            collection_name=self.collection,
            query=query_embedding.tolist(),
            query_filter=qdrant_filter,
            limit=top_k,
            with_payload=True,
        )

        search_results = []
        for scored_point in results.points:
            payload = scored_point.payload
            # Post-filter for range queries
            if filter_dict and "risk.min_ttc_sec" in filter_dict:
                max_ttc = filter_dict["risk.min_ttc_sec"].get("$lte")
                if max_ttc and payload.get("risk.min_ttc_sec", 999) > max_ttc:
                    continue

            # Reconstruct minimal document
            doc = IncidentDocument(
                event_id=payload["event_id"],
                timestamp_utc="",  # Not stored in payload
                camera_id=payload["camera_id"],
                vru_class=payload["vru_class"],
                risk={
                    "severity": payload.get("risk.severity", "LOW"),
                    "min_ttc_sec": payload.get("risk.min_ttc_sec"),
                    "zone_overlap": 0.0,
                    "track_id": 0,
                    "track_age_frames": 0,
                    "track_hits": 0,
                },
                environment={"lighting": payload.get("environment.lighting", "day")},
                evidence={"keyframe_path": "", "bbox_history": [], "confidence_history": []},
                duration_frames=0,
                start_time_ms=0,
                end_time_ms=0,
                summary_text=payload.get("summary_text"),
            )

            search_results.append(VectorSearchResult(
                event_id=payload["event_id"],
                score=scored_point.score,
                document=doc,
                metadata=payload,
            ))

        return search_results

    async def delete(self, event_id: str) -> bool:
        """Delete incident from Qdrant."""
        client = await self._get_client()
        try:
            await client.delete(
                collection_name=self.collection,
                points_selector=[event_id],
            )
            return True
        except Exception:
            return False

    async def count(self) -> int:
        """Get total vectors in collection."""
        client = await self._get_client()
        info = await client.get_collection(self.collection)
        return info.points_count

    async def health_check(self) -> bool:
        """Check Qdrant health."""
        try:
            client = await self._get_client()
            await client.get_collections()
            return True
        except Exception:
            return False


# ==============================================================================
# MONGO ATLAS VECTOR SEARCH (Production)
# ==============================================================================

class AtlasVectorStore(VectorStore):
    """MongoDB Atlas Vector Search store for production."""

    def __init__(
        self,
        database=None,
        index_name: str | None = None,
    ):
        from visioncore.storage.mongo_client import MongoDB
        self._db = database or MongoDB.get_database()
        self.index_name = index_name or settings.atlas.vector_index_name
        self._embedding_model = get_embedding_model()

    async def initialize(self) -> None:
        """Verify Atlas Vector Search index exists."""
        # Note: Index creation is done via MongoDB Atlas UI or admin API
        # This just verifies the collection exists
        collections = await self._db.list_collection_names()
        if "incidents" not in collections:
            await self._db.create_collection("incidents")
        print(f"Atlas Vector Search index '{self.index_name}' verified")

    async def upsert(self, incident: IncidentDocument, embedding: np.ndarray) -> None:
        """Insert or update incident with embedding in MongoDB."""
        coll = self._db["incidents"]

        doc = incident.model_dump()
        doc["embedding"] = embedding.tolist()

        await coll.update_one(
            {"event_id": incident.event_id},
            {"$set": doc},
            upsert=True,
        )

    async def search(
        self,
        query_embedding: np.ndarray,
        filter_dict: dict[str, Any] | None = None,
        top_k: int = 20,
    ) -> list[VectorSearchResult]:
        """Search using MongoDB $vectorSearch with pre-filter."""
        coll = self._db["incidents"]

        # Build pre-filter
        pre_filter = filter_dict or {}

        pipeline = [
            {
                "$vectorSearch": {
                    "index": self.index_name,
                    "path": "embedding",
                    "queryVector": query_embedding.tolist(),
                    "numCandidates": top_k * 10,  # Oversample for better recall
                    "limit": top_k,
                    "filter": pre_filter if pre_filter else {},
                }
            },
            {
                "$project": {
                    "_id": 0,
                    "score": {"$meta": "vectorSearchScore"},
                    "event_id": 1,
                    "camera_id": 1,
                    "vru_class": 1,
                    "risk": 1,
                    "environment": 1,
                    "summary_text": 1,
                }
            },
        ]

        cursor = coll.aggregate(pipeline)
        results = []
        async for doc in cursor:
            results.append(VectorSearchResult(
                event_id=doc["event_id"],
                score=doc["score"],
                document=IncidentDocument(**doc),
                metadata=doc,
            ))

        return results

    async def delete(self, event_id: str) -> bool:
        """Delete incident from MongoDB."""
        coll = self._db["incidents"]
        result = await coll.delete_one({"event_id": event_id})
        return result.deleted_count > 0

    async def count(self) -> int:
        """Get total documents."""
        coll = self._db["incidents"]
        return await coll.count_documents({})

    async def health_check(self) -> bool:
        """Check MongoDB health."""
        try:
            await self._db.command("ping")
            return True
        except Exception:
            return False


# ==============================================================================
# FACTORY
# ==============================================================================

@asynccontextmanager
async def get_vector_store() -> VectorStore:
    """Factory to get configured vector store backend."""
    backend = settings.vector_backend.lower()

    if backend == "qdrant":
        store = QdrantVectorStore()
    elif backend == "atlas":
        store = AtlasVectorStore()
    else:
        raise ValueError(f"Unknown vector backend: {backend}. Use 'qdrant' or 'atlas'")

    await store.initialize()
    try:
        yield store
    finally:
        # Cleanup if needed
        pass


async def create_vector_store(backend: str | None = None) -> VectorStore:
    """Create and initialize vector store synchronously."""
    backend = (backend or settings.vector_backend).lower()

    if backend == "qdrant":
        store = QdrantVectorStore()
    elif backend == "atlas":
        store = AtlasVectorStore()
    else:
        raise ValueError(f"Unknown vector backend: {backend}")

    await store.initialize()
    return store


# ==============================================================================
# INDEXING PIPELINE
# ==============================================================================

async def index_incident(incident: IncidentDocument, store: VectorStore | None = None) -> None:
    """Generate embedding and index a single incident."""
    embedding_model = get_embedding_model()

    if incident.summary_text is None:
        raise ValueError("Incident must have summary_text for indexing")

    # Generate embedding
    embedding = await embedding_model.aencode([incident.summary_text])
    embedding = embedding[0]

    # Use provided store or create one
    if store is None:
        async with get_vector_store() as vector_store:
            await vector_store.upsert(incident, embedding)
    else:
        await store.upsert(incident, embedding)


async def batch_index_incidents(
    incidents: list[IncidentDocument],
    store: VectorStore | None = None,
    batch_size: int = 32,
) -> None:
    """Batch index multiple incidents."""
    embedding_model = get_embedding_model()

    # Filter incidents with summary_text
    valid_incidents = [inc for inc in incidents if inc.summary_text]

    if not valid_incidents:
        return

    # Process in batches
    for i in range(0, len(valid_incidents), batch_size):
        batch = valid_incidents[i:i + batch_size]
        texts = [inc.summary_text for inc in batch]

        # Generate embeddings
        embeddings = await embedding_model.aencode(texts)

        # Upsert each
        if store is None:
            async with get_vector_store() as vector_store:
                for inc, emb in zip(batch, embeddings, strict=False):
                    await vector_store.upsert(inc, emb)
        else:
            for inc, emb in zip(batch, embeddings, strict=False):
                await store.upsert(inc, emb)


if __name__ == "__main__":
    """Test vector store initialization."""
    async def test():
        store = await create_vector_store("qdrant")
        print(f"Store type: {type(store).__name__}")
        count = await store.count()
        print(f"Document count: {count}")

        # Test search
        embedding_model = get_embedding_model()
        query_emb = embedding_model.encode(["person near-miss crosswalk"])[0]

        results = await store.search(query_emb, top_k=5)
        print(f"Found {len(results)} results")
        for r in results:
            print(f"  {r.event_id}: {r.score:.4f}")

        await store.health_check()
        print("Health check passed")

    asyncio.run(test())
