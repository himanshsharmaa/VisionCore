# VisionCore Development Milestones

## Summary

| Phase | Scope | Status |
|-------|-------|--------|
| Phase 0 | Repository structure, Pydantic settings, Docker Compose, Ruff, GitHub Actions CI | Completed |
| Phase 1 | YOLOv8 ONNX/PyTorch detector, ByteTrack tracker, lighting classifier, TTC & zone risk engine | Completed |
| Phase 2 | Async MongoDB persistence layer, FastAPI ingestion and query endpoints | Completed |
| Phase 3 | Structured query parser, hybrid retriever, grounded generator, citation verifier | Completed |
| Phase 4 | CV & RAG evaluation harness, golden queries, CI regression gates | Completed |
| Phase 5 | 3-tab Streamlit UI, standalone CPU runtime (`viva_app.py`), portable Windows builds | Completed |

## Phase Details

### Phase 0: Repository Foundation & DevOps
- Package structure under `visioncore/`, `scripts/`, `tests/`, and `docs/`.
- Typed configuration management in `visioncore/config.py`.
- Docker infrastructure (`docker-compose.yml`, multi-stage `Dockerfile`) and Ruff/Pytest CI workflow.

### Phase 1: Real-Time Perception Hot Path (`visioncore/perception/`)
- YOLOv8 detector abstraction with ONNX Runtime CPU and PyTorch support.
- Persistent multi-object tracking with ByteTrack.
- Luminance classification (`day`, `dusk`, `night`) and polygon/TTC risk scoring.

### Phase 2: Async Persistence & FastAPI Service (`visioncore/storage/`, `visioncore/api/`)
- Async MongoDB client and schemas for incident records.
- Endpoints for health, video ingestion, incident filtering, RAG queries, and latest benchmarks.

### Phase 3: Hybrid RAG & Citation Engine (`visioncore/rag/`)
- Metadata pre-filtering, dense/hybrid retrieval, and cross-encoder reranking.
- Deterministic post-processing citation verifier with automatic abstention on empty context.

### Phase 4: Dual-Layer Evaluation (`visioncore/evals/`)
- CV benchmark runner (`eval_cv.py`) and RAG evaluation runner (`eval_rag.py`).
- Regression thresholds verified in pytest (`test_regression.py`).

### Phase 5: Dashboard & Portable Windows Runtime (`viva_app.py`, `visioncore/viva/`)
- Standalone CPU runtime powered by ONNX Runtime (`models/yolov8n.onnx`), speed estimation, fault attribution heuristics, 3-frame ring-buffer capture, HTML/JSON exports, and SQLite + BM25 offline RAG.
- Windows portable zip (`VisionCore_Portable.zip`) and Inno Setup installer (`VisionCore_Setup.exe`).
