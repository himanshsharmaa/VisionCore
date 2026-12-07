"""
Async MongoDB Client for VisionCore.

Uses pymongo.AsyncMongoClient initialized in FastAPI lifespan.
Provides collection access and index management.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from pymongo import ASCENDING, DESCENDING
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.asynchronous.mongo_client import AsyncMongoClient

from visioncore.config import settings


class MongoDB:
    """Async MongoDB connection manager."""

    _client: AsyncMongoClient | None = None
    _db: AsyncDatabase | None = None

    @classmethod
    async def connect(cls) -> None:
        """Initialize async MongoDB client."""
        if cls._client is None:
            cls._client = AsyncMongoClient(settings.database.uri)
            cls._db = cls._client[settings.database.db]
            # Verify connection
            await cls._db.command("ping")
            print(f"Connected to MongoDB: {settings.database.db}")

    @classmethod
    async def disconnect(cls) -> None:
        """Close MongoDB connection."""
        if cls._client is not None:
            await cls._client.close()
            cls._client = None
            cls._db = None
            print("Disconnected from MongoDB")

    @classmethod
    def get_database(cls) -> AsyncDatabase:
        """Get database instance."""
        if cls._db is None:
            raise RuntimeError("MongoDB not connected. Call connect() first.")
        return cls._db

    @classmethod
    def get_collection(cls, name: str):
        """Get collection by name."""
        return cls.get_database()[name]

    @classmethod
    async def create_indexes(cls) -> None:
        """Create all required indexes."""
        db = cls.get_database()

        # Incidents collection indexes
        incidents = db["incidents"]
        await incidents.create_index(
            [
                ("vru_class", ASCENDING),
                ("risk.severity", ASCENDING),
                ("environment.lighting", ASCENDING),
                ("risk.min_ttc_sec", ASCENDING),
                ("timestamp_utc", DESCENDING),
            ],
            name="idx_incidents_query",
        )
        await incidents.create_index(
            [("event_id", ASCENDING)],
            unique=True,
            name="idx_incidents_event_id_unique",
        )
        await incidents.create_index(
            [("track_id", ASCENDING), ("timestamp_utc", DESCENDING)],
            name="idx_incidents_track_time",
        )
        await incidents.create_index(
            [("camera_id", ASCENDING), ("timestamp_utc", DESCENDING)],
            name="idx_incidents_camera_time",
        )

        # Eval runs collection indexes
        eval_runs = db["eval_runs"]
        await eval_runs.create_index(
            [("run_id", ASCENDING)],
            unique=True,
            name="idx_eval_runs_run_id",
        )
        await eval_runs.create_index(
            [("timestamp", DESCENDING)],
            name="idx_eval_runs_time",
        )

        print("MongoDB indexes created/verified")


@asynccontextmanager
async def lifespan(app: Any):
    """FastAPI lifespan context manager for MongoDB."""
    await MongoDB.connect()
    await MongoDB.create_indexes()
    yield
    await MongoDB.disconnect()


# Collection name constants
COLL_INCIDENTS = "incidents"
COLL_EVAL_RUNS = "eval_runs"


async def get_incidents_collection():
    """Dependency for incidents collection."""
    if settings.demo_mode:
        return None
    return MongoDB.get_collection(COLL_INCIDENTS)


async def get_eval_runs_collection():
    """Dependency for eval runs collection."""
    if settings.demo_mode:
        return None
    return MongoDB.get_collection(COLL_EVAL_RUNS)
