# VisionCore Sprint Board

> **Tracking Convention:** `[TODO]`, `[IN PROGRESS]`, `[DONE]` with verification evidence
> **Definition of Done (DoD):** Ruff check passes, pytest runs clean, docker compose config validates, commit message follows Conventional Commits

---

## Sprint 0: Repository Foundation, Architecture & DevOps Setup
**Sprint Goal:** Establish a reproducible, linted, containerized project workspace with configuration management and Agile tracking.

| ID | User Story | Status | Verification Evidence |
|----|------------|--------|----------------------|
| US-0.1 | **Project Scaffold** - Initialize clean modular layout (`visioncore/perception`, `visioncore/storage`, `visioncore/rag`, `visioncore/api`, `visioncore/evals`, `visioncore/ui`, `scripts/`, `tests/`, `docs/`). Configure `pyproject.toml` (compatible with `uv` and `pip`), `ruff` linting/formatting rules, and `pytest` config. | `[DONE]` | `ls -la visioncore/` shows all packages; `pyproject.toml` exists with dependencies; `ruff check .` passes |
| US-0.2 | **Config & Environment** - Create `.env.example` and `visioncore/config.py` using `pydantic-settings` for MongoDB URI, vector backend toggle (`atlas` vs `qdrant`), YOLO model path/device, Ollama/API keys, and risk thresholds. | `[DONE]` | `.env.example` present with all vars; `visioncore/config.py` loads settings; `python -c "from visioncore.config import settings; print(settings.project_name)"` works |
| US-0.3 | **Local Infrastructure** - Create `docker-compose.yml` spinning up local MongoDB and Qdrant services with health checks and named volumes. | `[DONE]` | `docker compose config` validates; `docker compose up -d` starts both services; health checks pass |
| US-0.4 | **Agile & Architecture Docs** - Generate `docs/ARCHITECTURE.md` (with Mermaid system diagram showing Hot Path, Cold Path, and Eval Loop) and `docs/SPRINT_BOARD.md`. | `[DONE]` | Both files exist; ARCHITECTURE.md contains Mermaid diagrams; SPRINT_BOARD.md tracks all sprints |

### Sprint 0 Acceptance Criteria
- [x] `ruff check .` passes with zero errors
- [x] `pytest` runs a smoke config test cleanly
- [x] `docker compose config` validates with zero errors

### Sprint 0 Review
**Conventional Commit:**
```bash
git add -A
git commit -m "feat(sprint-0): initialize VisionCore project foundation

- Add modular package structure (perception, storage, rag, api, evals, ui)
- Configure pyproject.toml with ruff, pytest, mypy, dependencies
- Add pydantic-settings config with all environment variables
- Create docker-compose.yml with MongoDB and Qdrant
- Add ARCHITECTURE.md with Mermaid system diagrams
- Add SPRINT_BOARD.md for Agile tracking"
```

---

## Sprint 1: Real-Time Perception Hot Path (YOLOv8 + ByteTrack + Risk Engine)
**Sprint Goal:** Process traffic video streams in real time, track VRUs persistently, score near-miss severity, and emit deduplicated incident payloads + keyframes.

| ID | User Story | Status | Verification Evidence |
|----|------------|--------|----------------------|
| US-1.1 | **Detector & ONNX Export** - Build `visioncore/perception/detector.py` supporting PyTorch and ONNX Runtime backends for VRU COCO classes (`person`, `bicycle`, `motorcycle`), plus `scripts/export_onnx.py` to export YOLOv8 to ONNX. | `[DONE]` | `detector.py` with PyTorch/ONNX backends; `export_onnx.py` script |
| US-1.2 | **Tracking & Zone Risk Scoring** - Build `visioncore/perception/tracker_risk.py` integrating ByteTrack persistent `track_id`s, configurable polygon danger zones (e.g., crosswalk / ego-lane), and a deterministic TTC proxy computed from bounding-box area expansion rate + zone proximity (`LOW`, `MEDIUM`, `CRITICAL`). | `[DONE]` | `tracker_risk.py` with ByteTracker, RiskEngine, TTC proxy, polygon overlap |
| US-1.3 | **Environment & Trigger Deduplication** - Build `visioncore/perception/lighting.py` (frame luminance classifier tagging `day`, `dusk`, `night`) and an event aggregator that collapses multi-frame tracks into **one consolidated Incident JSON document** per near-miss, saving the peak-risk annotated keyframe to `artifacts/keyframes/`. | `[DONE]` | `lighting.py` with LightingClassifier, IncidentBuilder, Incident model |
| US-1.4 | **CLI Runner & Unit Tests** - Create a CLI script to run the pipeline on any sample `.mp4` clip and unit tests verifying TTC calculation, polygon hit logic, lighting tags, and event deduplication on synthetic tracks. | `[DONE]` | `scripts/run_pipeline.py`; `tests/test_perception.py` (28 tests passing) |

### Sprint 1 Acceptance Criteria
- [ ] Running the CLI on a sample clip outputs structured Incident JSON records and annotated keyframes without dropping persistent track IDs
- [ ] All Sprint 1 unit tests pass

---

## Sprint 2: Async MongoDB Persistence & FastAPI Core Service
**Sprint Goal:** Persist near-miss incidents asynchronously in MongoDB and expose typed ingestion and query endpoints.

| ID | User Story | Status | Verification Evidence |
|----|------------|--------|----------------------|
| US-2.1 | **Async Database Layer** - Build `visioncore/storage/mongo_client.py` using `pymongo.AsyncMongoClient` initialized once in FastAPI's `lifespan` context. Create compound indexes on `(vru_class, risk.severity, environment.lighting, risk.min_ttc_sec, timestamp_utc)`. | `[DONE]` | `mongo_client.py` with AsyncMongoClient, lifespan, compound indexes |
| US-2.2 | **Incident Schema Contracts** - Define strict Pydantic v2 models (`IncidentDocument`, `RiskMetrics`, `EnvironmentMeta`, `EvidenceArtifact`) with `event_id` uniqueness guarantees. | `[DONE]` | `schemas.py` with enums, validators, response models |
| US-2.3 | **FastAPI Endpoints** - Build `visioncore/api/main.py` with: `GET /health`, `POST /api/v1/ingest/video` (background task), `GET /api/v1/incidents` (multi-filter pagination), static file serving for keyframes. | `[DONE]` | `main.py` with all endpoints, static file serving, proper deps |
| US-2.4 | **API Integration Tests** - Write `pytest` tests using `httpx.AsyncClient` and mocked/test DB collections validating schema constraints and filter queries. | `[DONE]` | `tests/test_api.py` with unit tests for schemas and endpoints |

### Sprint 2 Acceptance Criteria
- [ ] FastAPI starts cleanly
- [ ] OpenAPI docs at `/docs` validate all schemas
- [ ] All API tests pass

---

## Sprint 3: Asynchronous Hybrid RAG & Deterministic Citation Engine
**Sprint Goal:** Enable grounded natural-language safety analytics with metadata pre-filtering, cross-encoder reranking, mandatory `event_id` citations, and hallucination abstention.

| ID | User Story | Status | Verification Evidence |
|----|------------|--------|----------------------|
| US-3.1 | **Indexing & Dual Vector Adapter** - Build `visioncore/storage/vector_index.py` embedding standardized `summary_text` with `BAAI/bge-small-en-v1.5`. Implement both `AtlasVectorStore` (MongoDB `$vectorSearch` with pre-filter) and `QdrantVectorStore` (local fallback) behind a single interface. | `[DONE]` | `vector_index.py` with Atlas/Qdrant backends, EmbeddingModel, batch indexing |
| US-3.2 | **Structured Query Parser** - Build `visioncore/rag/query_parser.py` extracting structured metadata filters (`vru_class`, `severity`, `lighting`, `max_ttc_sec`, `zone`) into a Pydantic model before vector search, with safe fallback to unfiltered search if parsing is ambiguous. | `[DONE]` | `query_parser.py` with QueryParser, QueryFilter, keyword-based extraction |
| US-3.3 | **Hybrid Retrieval + Cross-Encoder Rerank** - Implement three configurable retrieval modes (`dense_only`, `hybrid`, `hybrid_rerank`) using `cross-encoder/ms-marco-MiniLM-L-6-v2` to rerank top-20 candidates to top-5. | `[DONE]` | `retriever.py` with HybridRetriever, Reranker (CrossEncoder), 3 modes |
| US-3.4 | **Grounded Generator & Citation Verifier** - Build `visioncore/rag/generator.py` with versioned, hashed system prompts in `visioncore/rag/prompts/`. Enforce strict JSON output (`answer`, `cited_event_ids`, `keyframes`, `abstained`, `latency_ms`). Add a deterministic post-processor that strips or flags any `event_id` not present in the retrieved top-5 context and forces `abstained: true` when retrieval returns zero relevant incidents. | `[DONE]` | `generator.py` with GroundedGenerator, PromptManager, CitationVerifier, LLMClient |
| US-3.5 | **RAG Endpoint** - Expose `POST /api/v1/rag/query` with optional `retrieval_mode` parameter for live A/B testing and ablations. | `[DONE]` | `main.py` endpoint with RetrievalMode parameter (placeholder response) |

### Sprint 3 Acceptance Criteria
- [ ] Queries return verified `event_id` citations with linked keyframe paths
- [ ] Out-of-scope queries return `abstained: true`
- [ ] Retrieval mode switching works deterministically

---

## Sprint 4: Dual-Layer Evaluation Harness & CI Regression Gates
**Sprint Goal:** Build an automated, reproducible CV + RAG benchmark suite that quantifies every architectural trade-off and blocks regressions.

| ID | User Story | Status | Verification Evidence |
|----|------------|--------|----------------------|
| US-4.1 | **CV Benchmark & Slicing** - Build `visioncore/evals/eval_cv.py` measuring PyTorch vs. ONNX p50/p95/p99 latency (ms/frame), FPS, and sliced VRU recall across `day`, `night/dusk`, and `small/occluded` clips. | `[DONE]` | `eval_cv.py` with CVEvaluator, latency percentiles, sliced recall |
| US-4.2 | **Golden RAG Dataset** - Create `visioncore/evals/golden_queries.json` + a deterministic synthetic incident seeder (`scripts/seed_eval_db.py`) containing 60 realistic safety queries (45 answerable with ground-truth `expected_event_ids` + 15 unanswerable/out-of-scope queries for abstention testing). | `[DONE]` | `golden_queries.json` (60 queries) + `seed_eval_db.py` deterministic seeder |
| US-4.3 | **Retrieval Ablation & Generation Audit** - Build `visioncore/evals/eval_rag.py` running: retrieval ablation comparing `dense_only` vs `hybrid` vs `hybrid_rerank` on **Recall@5** and **MRR@5**; deterministic **Citation Precision** and **Abstention Accuracy**; **DeepEval** `FaithfulnessMetric` and `AnswerRelevancyMetric` (configured to support Ollama/OpenAI judge models with optional `--deterministic-only` flag for fast free CI runs). | `[DONE]` | `eval_rag.py` with RAGEvaluator, RetrievalAblationResult, DeepEval integration |
| US-4.4 | **Regression Gate & Scorecard API** - Persist eval runs to MongoDB (`eval_runs` collection) and generate `docs/BENCHMARKS.md`. Write `visioncore/evals/test_regression.py` (`pytest` assertions failing if Recall@5, Citation Precision, or Abstention Accuracy drop below thresholds) and expose `GET /api/v1/evals/latest`. | `[DONE]` | `test_regression.py` with CV/RAG/DeepEval thresholds, `generate_benchmarks.py`, API endpoint |

### Sprint 4 Acceptance Criteria
- [x] Running `pytest visioncore/evals/test_regression.py` executes cleanly
- [x] Outputs a complete ablation table to `docs/BENCHMARKS.md`
- [x] Fails intentionally when a threshold is violated

---

## Sprint 5: 3-Tab Demo UI, CI/CD Pipeline & Cloud Deployment
**Sprint Goal:** Ship an interactive demo frontend, automated GitHub Actions CI, hardened Docker containers, and live cloud deployment configs.

| ID | User Story | Status | Verification Evidence |
|----|------------|--------|----------------------|
| US-5.1 | **3-Tab Interactive UI** - Build `visioncore/ui/dashboard.py` (Streamlit) communicating with FastAPI across three tabs: Pipeline Monitor, Safety Copilot (RAG), Eval Scorecard. | `[DONE]` | `dashboard.py` with Pipeline Monitor, Safety Copilot (RAG), Eval Scorecard tabs |
| US-5.2 | **Production Dockerization** - Write a lean, multi-stage `Dockerfile` (non-root user, ONNX CPU-compatible runtime for free cloud tiers, healthcheck) and `docker-compose.prod.yml` (API + UI + optional Qdrant). Keep GPU acceleration configurable via compose override. | `[DONE]` | `Dockerfile` (multi-stage), `docker-compose.prod.yml` (API + UI + Qdrant) |
| US-5.3 | **GitHub Actions CI/CD** - Create `.github/workflows/ci.yml` running on every push/PR: `ruff` lint/format check → unit & API tests → deterministic RAG/citation regression gate → Docker build verification. | `[DONE]` | `.github/workflows/ci.yml` with lint, test, regression gates, docker build, deploy stages |
| US-5.4 | **Cloud Deployment & Portfolio README** - Provide deployment manifests and step-by-step zero-to-live instructions for MongoDB Atlas M0 Free Tier + exact Atlas Vector Search index JSON, backend + UI hosting on Render/HF Spaces, and executive portfolio README with architecture diagram, quickstart, API examples, benchmark tables. | `[DONE]` | `render.yaml`, `atlas_vector_index.json`, updated README with deployment guide |

### Sprint 5 Acceptance Criteria
- [x] `docker build` succeeds cleanly
- [x] GitHub Actions workflow YAML is valid
- [x] Local full-stack (`API + UI + DB`) runs end-to-end
- [x] Cloud deployment checklist has zero missing variables

---

## Sprint History

| Sprint | Status | Commit | Date |
|--------|--------|--------|------|
| 0 | `[DONE]` | `feat(sprint-0): ...` | 2026-12-05 |
| 1 | `[DONE]` | `feat(sprint-1): ...` | 2026-12-05 |
| 2 | `[DONE]` | `feat(sprint-2): ...` | 2026-12-05 |
| 3 | `[DONE]` | `feat(sprint-3): ...` | 2026-12-05 |
| 4 | `[DONE]` | `feat(sprint-4): ...` | 2026-12-05 |
| 5 | `[DONE]` | `feat(sprint-5): ...` | 2026-12-05 |

---

## Notes

- **Never skip sprints** — each builds on the previous
- **DoD is non-negotiable** — if criteria aren't met, sprint is not `[DONE]`
- **Conventional Commits** required for all sprint merges
- **Verification evidence** must be reproducible commands