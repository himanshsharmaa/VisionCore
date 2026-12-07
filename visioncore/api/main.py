"""
VisionCore FastAPI Application.

Provides REST API for video ingestion, incident queries, RAG queries, and evaluation results.
"""

from __future__ import annotations

import asyncio
import re
import shutil
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pymongo.asynchronous.collection import AsyncCollection

from visioncore.config import settings
from visioncore.storage.mongo_client import (
    COLL_INCIDENTS,
    MongoDB,
    get_eval_runs_collection,
    get_incidents_collection,
)
from visioncore.storage.schemas import (
    HealthResponse,
    IncidentFilterParams,
    IncidentResponse,
    IngestVideoRequest,
    IngestVideoResponse,
    PaginatedIncidentsResponse,
    RAGQueryRequest,
    RAGQueryResponse,
    RiskSeverity,
    create_incident_from_detection,
)
from visioncore.storage.schemas import (
    LightingCondition as SchemaLightingCondition,
)
from visioncore.storage.schemas import (
    RiskSeverity as SchemaRiskSeverity,
)

if TYPE_CHECKING:
    from visioncore.perception.lighting import Incident


# In-memory task tracking (use Redis in production)
_ingest_tasks: dict[str, dict] = {}
_demo_incidents: dict[str, dict] = {}
_demo_eval_runs: list[dict] = []


# ==============================================================================
# LIFESPAN
# ==============================================================================


@asynccontextmanager
async def app_lifespan(app: FastAPI):
    """Application lifespan manager."""
    try:
        if not settings.demo_mode:
            await MongoDB.connect()
            await MongoDB.create_indexes()
        yield
    finally:
        if not settings.demo_mode:
            await MongoDB.disconnect()


# ==============================================================================
# APP INITIALIZATION
# ==============================================================================

app = FastAPI(
    title="VisionCore API",
    description="VRU Detection, Hybrid RAG, and Automated Evaluation Platform",
    version="0.1.0",
    lifespan=app_lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Static files for keyframes
artifacts_dir = Path("artifacts")
keyframes_dir = artifacts_dir / "keyframes"
keyframes_dir.mkdir(parents=True, exist_ok=True)
uploads_dir = artifacts_dir / "uploads"
uploads_dir.mkdir(parents=True, exist_ok=True)
app.mount("/artifacts", StaticFiles(directory="artifacts"), name="artifacts")


# ==============================================================================
# HEALTH CHECK
# ==============================================================================


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check system health: MongoDB connection and vector backend."""
    mongodb_status = "disconnected"
    vector_status = "unavailable"

    if not settings.demo_mode:
        try:
            db = MongoDB.get_database()
            await db.command("ping")
            mongodb_status = "connected"
        except Exception:
            mongodb_status = "disconnected"

    # Check vector backend
    if not settings.demo_mode:
        if settings.vector_backend == "qdrant":
            try:
                import httpx

                async with httpx.AsyncClient(timeout=2.0) as client:
                    resp = await client.get(
                        f"http://{settings.qdrant.host}:{settings.qdrant.port}/healthz"
                    )
                    if resp.status_code == 200:
                        vector_status = "qdrant"
            except Exception:
                vector_status = "unavailable"
        elif settings.vector_backend == "atlas":
            try:
                db = MongoDB.get_database()
                await db.command("ping")
                vector_status = "atlas"
            except Exception:
                vector_status = "unavailable"

    overall = "healthy" if settings.demo_mode or mongodb_status == "connected" else "degraded"

    return HealthResponse(
        status=overall,
        mode="demo" if settings.demo_mode else "database",
        mongodb=mongodb_status,
        vector_backend=vector_status,
    )


# ==============================================================================
# VIDEO INGESTION
# ==============================================================================


def _process_video_frames(
    task_id: str,
    video_path: str,
    min_severity: str,
    min_duration_frames: int,
    detector_backend: str,
) -> list[Incident]:
    """Run the synchronous perception pipeline for a video on a worker thread."""
    import cv2

    from visioncore.perception.detector import FrameDetections, create_detector
    from visioncore.perception.lighting import IncidentBuilder, LightingClassifier
    from visioncore.perception.tracker_risk import ByteTracker, RiskEngine, RiskSeverity

    detector = create_detector(backend=detector_backend)
    tracker = ByteTracker(
        high_thresh=settings.bytetrack.high_thresh,
        low_thresh=settings.bytetrack.low_thresh,
        match_thresh=settings.bytetrack.match_thresh,
        track_buffer=settings.bytetrack.track_buffer,
    )
    risk_engine = RiskEngine(
        danger_zone=settings.risk.danger_zone_polygon,
        fps=30.0,
    )
    lighting_classifier = LightingClassifier(
        day_threshold=settings.lighting.day_threshold,
        dusk_threshold=settings.lighting.dusk_threshold,
        night_threshold=settings.lighting.night_threshold,
    )
    incident_builder = IncidentBuilder(
        min_severity=RiskSeverity[min_severity],
        min_duration_frames=min_duration_frames,
        keyframe_dir=keyframes_dir,
    )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open video: {video_path}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        ret, frame = cap.read()
        if ret:
            detector.warmup((height, width))

        _ingest_tasks[task_id]["message"] = f"Processing {total_frames} frames..."

        frame_idx = 0
        final_incidents: list[Incident] = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            timestamp_ms = frame_idx * (1000.0 / fps)
            predictions = detector.predict(frame)
            detections = FrameDetections(
                frame_idx=frame_idx,
                timestamp_ms=timestamp_ms,
                detections=predictions.vru_detections,
                inference_time_ms=predictions.inference_time_ms,
            )
            tracks = tracker.update(detections)
            risks = risk_engine.assess_tracks(tracks, detections, (height, width))
            lighting, mean_lum = lighting_classifier.classify(frame)
            final_incidents.extend(
                incident_builder.process_frame(
                    frame_idx, timestamp_ms, frame, risks, lighting, mean_lum
                )
            )

            frame_idx += 1
            if frame_idx % 30 == 0:
                progress = (frame_idx / total_frames * 100) if total_frames > 0 else 0
                _ingest_tasks[task_id]["progress"] = f"{progress:.1f}%"
                _ingest_tasks[task_id]["frames_processed"] = frame_idx

        final_incidents.extend(incident_builder.force_finalize_all())
        return final_incidents
    finally:
        cap.release()


async def process_video_background(
    task_id: str,
    video_path: str,
    camera_id: str,
    min_severity: str,
    min_duration_frames: int,
    detector_backend: str,
    save_annotated: bool,
) -> None:
    """Background task to process video through perception pipeline."""
    try:
        _ingest_tasks[task_id]["status"] = "processing"
        _ingest_tasks[task_id]["message"] = "Initializing pipeline..."

        final_incidents = await asyncio.to_thread(
            _process_video_frames,
            task_id,
            video_path,
            min_severity,
            min_duration_frames,
            detector_backend,
        )

        for inc in final_incidents:
            incident_document = create_incident_from_detection(
                event_id=inc.event_id,
                camera_id=camera_id,
                vru_class=inc.vru_class,
                track_id=inc.track_id,
                severity=SchemaRiskSeverity(inc.severity.value),
                ttc_sec=inc.min_ttc_sec,
                zone_overlap=inc.zone_overlap,
                lighting=SchemaLightingCondition(inc.lighting.value),
                keyframe_path=inc.keyframe_path,
                bbox_history=inc.bbox_history,
                confidence_history=inc.confidence_history,
                duration_frames=inc.duration_frames,
                start_time_ms=inc.start_time_ms,
                end_time_ms=inc.end_time_ms,
            )
            doc = incident_document.model_dump(mode="json")
            if settings.demo_mode:
                _demo_incidents[doc["event_id"]] = doc
            else:
                db = MongoDB.get_database()
                incidents_coll = db[COLL_INCIDENTS]
                await incidents_coll.insert_one(doc)

        _ingest_tasks[task_id]["status"] = "completed"
        _ingest_tasks[task_id]["message"] = f"Completed: {len(final_incidents)} incidents"
        _ingest_tasks[task_id]["incidents_count"] = len(final_incidents)
        _ingest_tasks[task_id]["incident_ids"] = [inc.event_id for inc in final_incidents]

    except Exception as e:
        _ingest_tasks[task_id]["status"] = "failed"
        _ingest_tasks[task_id]["message"] = f"Error: {str(e)}"


def _queue_video_processing(
    video_path: str,
    background_tasks: BackgroundTasks,
    camera_id: str,
    min_severity: str,
    min_duration_frames: int,
    detector_backend: str,
    save_annotated_video: bool,
) -> IngestVideoResponse:
    task_id = f"ingest_{uuid.uuid4().hex[:12]}"
    _ingest_tasks[task_id] = {
        "status": "accepted",
        "message": "Queued for processing",
        "created_at": datetime.now().astimezone().isoformat(),
        "video_path": video_path,
    }

    background_tasks.add_task(
        process_video_background,
        task_id=task_id,
        video_path=video_path,
        camera_id=camera_id,
        min_severity=min_severity,
        min_duration_frames=min_duration_frames,
        detector_backend=detector_backend,
        save_annotated=save_annotated_video,
    )
    return IngestVideoResponse(
        task_id=task_id,
        status="accepted",
        message="Video queued for processing",
    )


@app.post(
    "/api/v1/ingest/video",
    response_model=IngestVideoResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Ingestion"],
)
async def ingest_video(
    request: IngestVideoRequest,
    background_tasks: BackgroundTasks,
):
    """
    Ingest video for VRU detection and incident extraction.

    Runs perception pipeline in background and stores incidents in MongoDB.
    Returns task ID for status polling.
    """
    video_path = Path(request.video_path)
    if not video_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Video file not found: {video_path}",
        )

    return _queue_video_processing(
        video_path=str(video_path),
        background_tasks=background_tasks,
        camera_id=request.camera_id,
        min_severity=request.min_severity.value,
        min_duration_frames=request.min_duration_frames,
        detector_backend=request.detector_backend,
        save_annotated_video=request.save_annotated_video,
    )


@app.post(
    "/api/v1/ingest/upload",
    response_model=IngestVideoResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Ingestion"],
)
async def upload_video(
    background_tasks: BackgroundTasks,
    video: Annotated[UploadFile, File()],
    camera_id: Annotated[str, Form()] = "cam_0",
    min_severity: Annotated[str, Form()] = "MEDIUM",
    min_duration_frames: Annotated[int, Form(ge=1)] = 5,
    detector_backend: Annotated[Literal["pytorch", "onnx"], Form()] = "pytorch",
    save_annotated_video: Annotated[bool, Form()] = False,
):
    """Save an uploaded video and queue it for VRU processing."""
    suffix = Path(video.filename or "").suffix.lower()
    if suffix not in {".mp4", ".avi", ".mov", ".mkv"}:
        raise HTTPException(status_code=415, detail="Unsupported video format")

    try:
        severity = RiskSeverity(min_severity)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid minimum severity") from exc

    video_path = uploads_dir / f"{uuid.uuid4().hex}{suffix}"
    try:
        with video_path.open("wb") as saved_video:
            shutil.copyfileobj(video.file, saved_video)
        if video_path.stat().st_size > 200 * 1024 * 1024:
            video_path.unlink()
            raise HTTPException(status_code=413, detail="Video exceeds 200 MB limit")
    except Exception:
        video_path.unlink(missing_ok=True)
        raise
    finally:
        await video.close()

    return _queue_video_processing(
        video_path=str(video_path),
        background_tasks=background_tasks,
        camera_id=camera_id,
        min_severity=severity.value,
        min_duration_frames=min_duration_frames,
        detector_backend=detector_backend,
        save_annotated_video=save_annotated_video,
    )


@app.get("/api/v1/ingest/status/{task_id}", tags=["Ingestion"])
async def get_ingest_status(task_id: str):
    """Get status of video ingestion task."""
    if task_id not in _ingest_tasks:
        raise HTTPException(status_code=404, detail="Task not found")
    return _ingest_tasks[task_id]


# ==============================================================================
# INCIDENT QUERIES
# ==============================================================================


@app.get(
    "/api/v1/incidents",
    response_model=PaginatedIncidentsResponse,
    tags=["Incidents"],
)
async def list_incidents(
    incidents_coll: Annotated[AsyncCollection, Depends(get_incidents_collection)],
    vru_class: Annotated[str | None, Query(description="Filter by VRU class")] = None,
    severity: Annotated[str | None, Query(description="Filter by risk severity")] = None,
    lighting: Annotated[str | None, Query(description="Filter by lighting condition")] = None,
    max_ttc_sec: Annotated[float | None, Query(gt=0, description="Max TTC in seconds")] = None,
    camera_id: Annotated[str | None, Query(description="Filter by camera ID")] = None,
    start_time: Annotated[datetime | None, Query(description="Start time (ISO 8601)")] = None,
    end_time: Annotated[datetime | None, Query(description="End time (ISO 8601)")] = None,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
):
    """
    List incidents with multi-filter pagination.

    Supports filtering by VRU class, severity, lighting, TTC, camera, and time range.
    """
    filter_params = IncidentFilterParams(
        vru_class=vru_class,
        severity=severity,
        lighting=lighting,
        max_ttc_sec=max_ttc_sec,
        camera_id=camera_id,
        start_time=start_time,
        end_time=end_time,
        page=page,
        page_size=page_size,
    )

    mongo_filter = filter_params.to_mongo_filter()

    if settings.demo_mode:
        items = list(_demo_incidents.values())
        if vru_class:
            items = [item for item in items if item.get("vru_class") == vru_class]
        if severity:
            items = [item for item in items if item.get("risk", {}).get("severity") == severity]
        if lighting:
            items = [
                item for item in items if item.get("environment", {}).get("lighting") == lighting
            ]
        if camera_id:
            items = [item for item in items if item.get("camera_id") == camera_id]
        if max_ttc_sec is not None:
            items = [
                item
                for item in items
                if item.get("risk", {}).get("min_ttc_sec") is not None
                and item["risk"]["min_ttc_sec"] <= max_ttc_sec
            ]
        if start_time:
            items = [
                item
                for item in items
                if datetime.fromisoformat(item["timestamp_utc"]) >= start_time
            ]
        if end_time:
            items = [
                item for item in items if datetime.fromisoformat(item["timestamp_utc"]) <= end_time
            ]
        items.sort(key=lambda item: item["timestamp_utc"], reverse=True)
        total = len(items)
        start = (page - 1) * page_size
        page_items = [IncidentResponse(**item) for item in items[start : start + page_size]]
        return PaginatedIncidentsResponse(
            items=page_items,
            total=total,
            page=page,
            page_size=page_size,
            total_pages=(total + page_size - 1) // page_size,
        )

    # Count total
    total = await incidents_coll.count_documents(mongo_filter)

    # Fetch page
    skip = (page - 1) * page_size
    cursor = incidents_coll.find(mongo_filter).sort("timestamp_utc", -1).skip(skip).limit(page_size)

    items = []
    async for doc in cursor:
        # Remove MongoDB _id and embedding for response
        doc.pop("_id", None)
        doc.pop("embedding", None)
        items.append(IncidentResponse(**doc))

    total_pages = (total + page_size - 1) // page_size

    return PaginatedIncidentsResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


@app.get("/api/v1/incidents/{event_id}", response_model=IncidentResponse, tags=["Incidents"])
async def get_incident(
    event_id: str,
    incidents_coll: Annotated[AsyncCollection, Depends(get_incidents_collection)],
):
    """Get single incident by event_id."""
    if settings.demo_mode:
        doc = _demo_incidents.get(event_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Incident not found")
        return IncidentResponse(**doc)

    doc = await incidents_coll.find_one({"event_id": event_id})
    if not doc:
        raise HTTPException(status_code=404, detail="Incident not found")

    doc.pop("_id", None)
    doc.pop("embedding", None)
    return IncidentResponse(**doc)


@app.get("/api/v1/incidents/{event_id}/keyframe", tags=["Incidents"])
async def get_incident_keyframe(
    event_id: str,
    incidents_coll: Annotated[AsyncCollection, Depends(get_incidents_collection)],
):
    """Serve keyframe image for an incident."""
    doc = (
        _demo_incidents.get(event_id)
        if settings.demo_mode
        else await incidents_coll.find_one({"event_id": event_id})
    )
    if not doc:
        raise HTTPException(status_code=404, detail="Incident not found")

    keyframe_path = doc.get("evidence", {}).get("keyframe_path")
    if not keyframe_path:
        raise HTTPException(status_code=404, detail="No keyframe available")

    full_path = artifacts_dir / keyframe_path
    if not full_path.exists():
        raise HTTPException(status_code=404, detail="Keyframe file not found")

    return FileResponse(full_path)


# ==============================================================================
# RAG QUERY (Placeholder - Sprint 3)
# ==============================================================================


@app.post("/api/v1/rag/query", response_model=RAGQueryResponse, tags=["RAG"])
async def rag_query(request: RAGQueryRequest):
    """
    Query safety knowledge base with natural language.

    [Sprint 3] - Currently returns placeholder response.
    """
    if settings.demo_mode:
        query_terms = {term for term in re.findall(r"\w+", request.query.lower()) if len(term) > 2}
        ranked: list[tuple[int, dict]] = []
        for incident in _demo_incidents.values():
            text = incident.get("summary_text") or ""
            incident_terms = set(re.findall(r"\w+", text.lower()))
            score = len(query_terms & incident_terms)
            if score:
                ranked.append((score, incident))
        ranked.sort(key=lambda result: result[0], reverse=True)
        matches = [incident for _, incident in ranked[: request.top_k]]
        if matches:
            summaries = "\n".join(
                f"- {incident['summary_text']} [event: {incident['event_id']}]"
                for incident in matches
            )
            answer = f"Matching recorded incidents (local demo search):\n{summaries}"
        else:
            answer = "No recorded incidents matched that question. Process a video first."
        return RAGQueryResponse(
            answer=answer,
            cited_event_ids=[incident["event_id"] for incident in matches],
            keyframes=[
                incident["evidence"]["keyframe_path"]
                for incident in matches
                if incident.get("evidence", {}).get("keyframe_path")
            ],
            abstained=not bool(matches),
            latency_ms=0.0,
            retrieval_mode="demo_keyword",
            query=request.query,
        )

    return RAGQueryResponse(
        answer="RAG endpoint not yet implemented (Sprint 3).",
        cited_event_ids=[],
        keyframes=[],
        abstained=True,
        latency_ms=0.0,
        retrieval_mode=request.retrieval_mode,
        query=request.query,
    )


# ==============================================================================
# EVALUATIONS (Placeholder - Sprint 4)
# ==============================================================================


@app.get("/api/v1/evals/latest", tags=["Evaluations"])
async def get_latest_eval(
    eval_runs_coll: Annotated[AsyncCollection, Depends(get_eval_runs_collection)],
):
    """Get latest evaluation run results."""
    if settings.demo_mode:
        if not _demo_eval_runs:
            raise HTTPException(status_code=404, detail="No evaluation runs found")
        return _demo_eval_runs[-1]

    doc = await eval_runs_coll.find_one(sort=[("timestamp", -1)])
    if not doc:
        raise HTTPException(status_code=404, detail="No evaluation runs found")

    doc.pop("_id", None)
    return doc


# ==============================================================================
# ROOT
# ==============================================================================


@app.get("/", tags=["Root"])
async def root():
    """API root with links to documentation."""
    return {
        "name": "VisionCore API",
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/health",
        "endpoints": {
            "ingest": "/api/v1/ingest/video",
            "upload": "/api/v1/ingest/upload",
            "incidents": "/api/v1/incidents",
            "rag": "/api/v1/rag/query",
            "evals": "/api/v1/evals/latest",
        },
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "visioncore.api.main:app",
        host=settings.api.host,
        port=settings.api.port,
        reload=settings.debug,
    )
