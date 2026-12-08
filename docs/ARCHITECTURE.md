# VisionCore Architecture

## System Overview

VisionCore is a production-grade platform for real-time Vulnerable Road User (VRU) detection, hybrid RAG-based safety analytics, and automated dual-layer evaluation. The architecture follows a **hot-path / cold-path separation** principle to ensure deterministic sub-30ms inference for safety-critical perception while enabling rich asynchronous natural-language queries.

```mermaid
graph TB
    subgraph "HOT PATH [Real-time CV - <30ms/frame]"
        A[Video Stream] --> B[YOLOv8 Detector\nPyTorch/ONNX]
        B --> C[ByteTrack Tracker\nPersistent IDs]
        C --> D[Zone Risk Engine\nTTC Proxy + Polygon]
        D --> E[Lighting Classifier\nday/dusk/night]
        E --> F[Event Aggregator\nDeduplication]
        F --> G[Keyframe Extractor\nAnnotated Frames]
        G --> H[(MongoDB Async\nIncident Documents)]
        G --> I[Artifacts/Keyframes\nFile Storage]
    end

    subgraph "COLD PATH [Async RAG - Seconds]"
        J[Natural Language Query] --> K[Query Parser\nMetadata Filters]
        K --> L[Vector Index\nBGE Embeddings]
        L --> M[Hybrid Retrieval\nDense + Sparse]
        M --> N[Cross-Encoder Rerank\nTop-20 to Top-5]
        N --> O[Grounded Generator\nStrict JSON + Citations]
        O --> P[Citation Verifier\nDeterministic Post-process]
        P --> Q[Response: Answer + Event IDs + Keyframes]
    end

    subgraph "EVAL LOOP [CI Regression Gates]"
        R[CV Benchmarks\nLatency + Sliced Recall] --> S[Scorecard API]
        T[RAG Golden Set\n60 Queries] --> U[Retrieval Ablation\nRecall@5, MRR@5]
        U --> V[Citation Precision +\nAbstention Accuracy]
        V --> W[DeepEval Faithfulness\n+ Answer Relevancy]
        W --> S
        S --> X[GitHub Actions CI\nRegression Gates]
        X --> Y[docs/BENCHMARKS.md]
    end

    H -.->|Incident Data| L
    H -.->|Incident Data| R
    I -.->|Keyframe Paths| Q
    I -.->|Keyframe Paths| S

    style A fill:#e8f5e9
    style J fill:#e3f2fd
    style R fill:#fff3e0
    style T fill:#fff3e0
```

## Component Architecture

### 1. Real-Time Perception Hot Path (`visioncore/perception/`)

| Module | Responsibility | Latency Budget |
|--------|---------------|----------------|
| `detector.py` | YOLOv8 inference (PyTorch/ONNX) for VRU classes | <15ms |
| `tracker_risk.py` | ByteTrack persistent tracking + TTC proxy + zone risk | <10ms |
| `lighting.py` | Frame luminance classification (day/dusk/night) | <1ms |
| `pipeline.py` | Orchestrator + event deduplication + keyframe save | <5ms |

**Key Design Decisions:**
- **Zero LLM calls** in hot path - deterministic CV only
- **ONNX Runtime** for CPU deployment on free cloud tiers
- **ByteTrack** for persistent `track_id` across occlusions
- **TTC Proxy**: Bounding box area expansion rate + zone proximity (no radar/lidar required)
- **Event deduplication**: Collapse multi-frame tracks into a single Incident JSON per near-miss

### 2. Async Persistence & API Layer (`visioncore/storage/`, `visioncore/api/`)

| Module | Responsibility |
|--------|---------------|
| `mongo_client.py` | `pymongo.AsyncMongoClient` in FastAPI lifespan; compound indexes |
| `vector_index.py` | Dual backend: Atlas Vector Search / Qdrant behind common interface |
| `schemas.py` | Pydantic v2 models: `IncidentDocument`, `RiskMetrics`, `EnvironmentMeta` |
| `main.py` | FastAPI endpoints: `/health`, `/ingest/video`, `/incidents`, `/rag/query`, `/evals/latest` |

**Database Schema (MongoDB):**
```json
{
  "event_id": "uuid",
  "timestamp_utc": "ISO8601",
  "camera_id": "string",
  "vru_class": "person|bicycle|motorcycle",
  "track_id": "int",
  "risk": {
    "severity": "LOW|MEDIUM|HIGH|CRITICAL",
    "min_ttc_sec": "float",
    "zone": "string"
  },
  "environment": {
    "lighting": "day|dusk|night",
    "weather": "clear|rain|fog"
  },
  "evidence": {
    "keyframe_path": "artifacts/keyframes/xxx.jpg",
    "bbox_history": "[[x,y,w,h],...]",
    "confidence_history": "[float,...]"
  },
  "summary_text": "Auto-generated text for embedding",
  "embedding": "[float, ...] // 384-dim BGE"
}
```

### 3. Hybrid RAG Cold Path (`visioncore/rag/`)

| Module | Responsibility |
|--------|---------------|
| `query_parser.py` | Structured metadata filter extraction from NL query |
| `retriever.py` | Three modes: `dense_only`, `hybrid`, `hybrid_rerank` |
| `generator.py` | Grounded generation with versioned prompts, strict JSON output |
| `citation_verifier.py` | Deterministic post-processor: strips invalid `event_id`, forces abstention |
| `prompts/` | Versioned, hashed system prompts (git-tracked) |

**Retrieval Modes:**
- `dense_only`: Pure vector similarity (BGE embeddings)
- `hybrid`: Vector + MongoDB metadata pre-filter (top-20)
- `hybrid_rerank`: Hybrid + Cross-Encoder rerank (top-20 to top-5)

**Response Contract:**
```json
{
  "answer": "string",
  "cited_event_ids": ["uuid1", "uuid2"],
  "keyframes": ["artifacts/keyframes/xxx.jpg"],
  "abstained": false,
  "latency_ms": 1250,
  "retrieval_mode": "hybrid_rerank"
}
```

### 4. Dual-Layer Evaluation Harness (`visioncore/evals/`)

| Module | Responsibility |
|--------|---------------|
| `eval_cv.py` | PyTorch vs ONNX latency (p50/p95/p99), FPS, sliced VRU recall |
| `eval_rag.py` | Retrieval ablation (Recall@5, MRR@5), Citation Precision, Abstention Accuracy, DeepEval |
| `golden_queries.json` | 60 queries: 45 answerable + 15 unanswerable |
| `test_regression.py` | Pytest gates: fail if metrics drop below thresholds |
| `seed_eval_db.py` | Deterministic synthetic incident seeder |

**Metrics Thresholds (CI Gates):**
- Recall@5 ≥ 0.75
- Citation Precision ≥ 0.90
- Abstention Accuracy ≥ 0.95
- CV p99 latency ≤ 30ms (ONNX CPU)

### 5. UI & Deployment (`visioncore/ui/`, `Dockerfile`, `.github/workflows/`)

| Component | Technology |
|-----------|------------|
| Dashboard | Streamlit 3-tab: Pipeline Monitor / Safety Copilot / Eval Scorecard |
| Container | Multi-stage Dockerfile (non-root, ONNX CPU, healthcheck) |
| CI/CD | GitHub Actions: ruff -> tests -> regression gate -> Docker build |
| Cloud | Render / Railway / HF Spaces + MongoDB Atlas M0 |

## Data Flow Summary

```
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
│   VIDEO     │────▶│  HOT PATH    │────▶│   MONGODB +     │
│   STREAM    │     │  (<30ms)     │     │   KEYFRAMES     │
└─────────────┘     └──────────────┘     └────────┬────────┘
                                                   │
                                                   ▼
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
│   QUERY     │────▶│  COLD PATH   │────▶│  GROUNDED       │
│   (NL)      │     │  (SECONDS)   │     │  ANSWER + CITE  │
└─────────────┘     └──────────────┘     └─────────────────┘
                           │
                           ▼
                    ┌──────────────┐
                    │ EVAL HARNESS │
                    │ (CI GATES)   │
                    └──────────────┘
```

## Security & Compliance

- **No PII in logs**: Structured logging excludes frame data
- **Secrets via `.env`**: Never committed; `.env.example` provides template
- **Non-root containers**: Dockerfile uses dedicated user
- **Input validation**: Pydantic v2 on all API boundaries
- **Rate limiting**: Configurable via API gateway (future)

## Extensibility Points

1. **Detector backend**: Swap YOLOv8 for YOLOv9/YOLO-World via `Detector` protocol
2. **Vector backend**: Add Pinecone/Weaviate via `VectorStore` interface
3. **LLM provider**: Add Anthropic/Azure/OpenRouter via `LLMClient` protocol
4. **Risk models**: Plugin TTC calculators via `RiskScorer` protocol
5. **Eval metrics**: Add custom metrics via `Evaluator` protocol