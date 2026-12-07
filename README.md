# VisionCore

> **Production-Grade VRU Detection, Hybrid RAG, and Automated Dual-Layer Evaluation Platform**

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109+-green.svg)](https://fastapi.tiangolo.com)
[![Ruff](https://img.shields.io/badge/Ruff-check-passing-brightgreen.svg)](https://github.com/astral-sh/ruff)
[![Tests](https://img.shields.io/badge/Pytest-61%20passing-brightgreen.svg)](https://pytest.org)
[![Docker](https://img.shields.io/badge/Docker-compose-blue.svg)](https://docker.com)

## Overview

VisionCore detects **Vulnerable Road Users (VRUs)** — pedestrians, cyclists, and two-wheelers — in real-time video streams, identifies near-miss incidents using tracking + Time-to-Collision (TTC) heuristics, enables strictly cited natural-language safety queries via **Hybrid RAG**, and enforces quality with a **dual-layer evaluation harness** in CI.

### Key Capabilities

| Layer | Technology | Performance Target |
|-------|------------|-------------------|
| **CV Hot Path** | YOLOv8 + ByteTrack + ONNX | <30ms/frame (p99) |
| **Cold Path RAG** | BGE + Cross-Encoder + LLM | Sub-second grounded answers |
| **Evaluation** | Recall@5, Citation Precision, DeepEval | Regression gates in CI |

---

## Zero-Install Portable Windows Demo

Want to run the live accident & near-miss detector, 3-frame evidence logger, and offline Safety Copilot on **any Windows 10/11 CPU laptop** with zero Python, Docker, MongoDB, admin rights, or GPU setup?

### Option 1: Single-Click Installer (`VisionCore_Setup.exe` — Recommended)
1. Download **`VisionCore_Setup.exe`** from the [GitHub Releases page](https://github.com/himanshsharmaa/VisionCore/releases).
2. Run **`VisionCore_Setup.exe`** *(installs cleanly into `%LOCALAPPDATA%\VisionCore` with no UAC/admin prompt; if SmartScreen prompts, click **More info → Run anyway**)*.
3. Click **Finish** — the dashboard launches automatically at `http://localhost:8501` and adds Desktop/Start Menu shortcuts.

### Option 2: Portable USB ZIP (`VisionCore_Portable.zip`)
Download **`VisionCore_Portable.zip`** → right-click **Extract All...** → double-click **`VisionCore.exe`** (or `START_VISIONCORE.bat`).

---

## Quickstart

### Prerequisites
- Python 3.10+
- Docker & Docker Compose
- (Optional) Ollama for local LLM: `ollama pull llama3.1:8b`

### Local Development

```bash
# Clone and enter
cd VisionCore

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -e ".[dev]"

# Start infrastructure
docker compose up -d

# Copy environment template
cp .env.example .env
# Edit .env if needed

# Run smoke test
pytest tests/test_config.py -v

# Run linting
ruff check .
ruff format .
```

### Windows Demo Without Docker

The Pipeline Monitor can be run without MongoDB or Qdrant using the explicit
in-memory demo mode. Create `.env` from `.env.example`, set `DEMO_MODE=true`,
then open two PowerShell terminals in the project directory:

```powershell
# Terminal 1: API
$env:DEMO_MODE = "true"
python -m uvicorn visioncore.api.main:app --host 127.0.0.1 --port 8000

# Terminal 2: dashboard
$env:DEMO_MODE = "true"
streamlit run visioncore/ui/dashboard.py
```

Open `http://localhost:8501`, upload an `.mp4`, `.avi`, `.mov`, or `.mkv` clip,
and choose **Process Video**. In this mode, processed incidents are kept in
API memory until the API restarts; Safety Copilot uses deterministic keyword
matching over those incidents and cites matching event IDs. MongoDB-backed
storage and vector RAG require `DEMO_MODE=false` and the configured services.
Eval Scorecard reports when no evaluation run has been stored rather than
displaying placeholder scores.

### Live Video Demo (Windows)

Replay a prerecorded road video while VisionCore runs detection, tracking, and
risk scoring on each frame and displays the annotated result. This uses the
video file as input; no road-side live camera or webcam is needed. It does not
need Docker, MongoDB, Qdrant, or Ollama:

```powershell
# From the VisionCore project folder; use a fresh environment on each laptop
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .

# Process your prerecorded video (press Q or Esc in the video window to stop)
python scripts\run_webcam.py --video "D:\Videos\road_clip.mp4"
```

The bundled ONNX model is used by default. Replace the sample path above with
the path to your own `.mp4`, `.avi`, `.mov`, or `.mkv` clip. To use the bundled
PyTorch weights instead, add `--backend pytorch`. The playback is paced to the
video's frame rate and every frame is processed; if inference is slower than
the source video, playback will run slower and the processed FPS is shown on
screen. You can also run without `--video` to use a webcam, with
`--camera-index 1` for an alternate camera or `--width 640 --height 480` to
request a camera resolution.

#### Preparing the project for another laptop

- Transfer the project source, both files in `models\` (`yolov8n.onnx` and
  `yolov8n.pt`), and the prerecorded video clip you plan to demonstrate. They
  are the pretrained detector weights; keep their paths intact. Do not copy
  `.venv` or `__pycache__`; virtual environments are machine-specific.
- Install Python 3.11 (64-bit) and run the commands above on the destination
  laptop. `pip install -e .` installs the project dependencies, including
  OpenCV and ONNX Runtime. An internet connection is needed for the initial
  package installation; the bundled detector files avoid downloading weights.
- A GPU is optional; the CPU ONNX backend is the default. No separate camera
  permission, database, Docker, or LLM installation is needed for the video
  demonstration.
- For the dashboard/file-upload demo instead, use the two-terminal
  [Windows demo instructions](#windows-demo-without-docker), set
  `DEMO_MODE=true`, and open `http://localhost:8501`.

This is real-time **inference** with the existing pretrained YOLOv8n COCO
weights, not custom training. Training for project-specific conditions or
classes requires labeled images/video frames and annotations first. The live
video view shows risk annotations as each frame is processed; incidents are
not persisted by this standalone demo.

### Run Full Pipeline

```bash
# 1. Process a video clip
python scripts/run_pipeline.py data/videos/sample.mp4 --backend onnx --save-annotated

# 2. Start API server
uvicorn visioncore.api.main:app --reload

# 3. Launch Streamlit Dashboard
streamlit run visioncore/ui/dashboard.py

# 4. Query Safety Copilot
curl -X POST http://localhost:8000/api/v1/rag/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Show critical pedestrian near-misses at crosswalks"}'
```

---

## Architecture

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

---

## Project Structure

```
VisionCore/
├── visioncore/
│   ├── perception/     # CV Hot Path (YOLO, ByteTrack, Risk)
│   ├── storage/        # MongoDB + Vector Index (Atlas/Qdrant)
│   ├── rag/            # Hybrid RAG (Retrieval + Generation)
│   ├── api/            # FastAPI Endpoints
│   ├── evals/          # Dual-Layer Evaluation Harness
│   ├── ui/             # Streamlit Dashboard
│   └── config.py       # Pydantic Settings
├── scripts/            # Export, seeding, utility scripts
├── tests/              # Unit + Integration Tests
├── docs/               # Architecture + Sprint Board
├── artifacts/          # Generated keyframes
├── .github/workflows/  # GitHub Actions CI/CD
├── docker-compose.yml  # Local infrastructure
├── docker-compose.prod.yml  # Production deployment
├── Dockerfile          # Multi-stage production image
├── render.yaml         # Render deployment blueprint
├── atlas_vector_index.json  # Atlas Vector Search index
├── pyproject.toml      # Dependencies + Tool Config
└── .env.example        # Environment Template
```

---

## Sprint Progress

| Sprint | Goal | Status |
|--------|------|--------|
| **0** | Repository Foundation, Architecture & DevOps | ✅ Done |
| **1** | Real-Time Perception Hot Path (YOLOv8 + ByteTrack + Risk) | ✅ Done |
| **2** | Async MongoDB Persistence & FastAPI Core Service | ✅ Done |
| **3** | Hybrid RAG & Deterministic Citation Engine | ✅ Done |
| **4** | Dual-Layer Evaluation Harness & CI Regression Gates | ✅ Done |
| **5** | 3-Tab Demo UI, CI/CD Pipeline & Cloud Deployment | ✅ Done |

See [SPRINT_BOARD.md](docs/SPRINT_BOARD.md) for detailed tracking.

---

## Configuration

All settings via `.env` (see `.env.example`):

```bash
# Core
VECTOR_BACKEND=qdrant          # atlas | qdrant
LLM_PROVIDER=ollama            # ollama | openai

# Detection
YOLO_MODEL_PATH=models/yolov8n.onnx
YOLO_DEVICE=cpu                # cpu | cuda | mps | auto

# Risk
RISK_TTC_CRITICAL_SEC=1.5
DANGER_ZONE_POLYGON=[[0.3,0.6],[0.7,0.6],[0.7,0.9],[0.3,0.9]]
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | MongoDB + Vector backend health |
| `POST` | `/api/v1/ingest/video` | Process video → incidents + keyframes |
| `GET` | `/api/v1/incidents` | Filtered incident query |
| `POST` | `/api/v1/rag/query` | Grounded safety query |
| `GET` | `/api/v1/evals/latest` | Latest benchmark results |

### Example: RAG Query

```bash
curl -X POST http://localhost:8000/api/v1/rag/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Show critical pedestrian near-misses at crosswalks", "retrieval_mode": "hybrid_rerank"}'
```

**Response:**

```json
{
  "answer": "Found 2 critical pedestrian near-misses at crosswalks [evt_ped_cross_crit_01], [evt_ped_cross_crit_02]",
  "cited_event_ids": ["evt_ped_cross_crit_01", "evt_ped_cross_crit_02"],
  "keyframes": ["artifacts/keyframes/incident_evt_ped_cross_crit_01_peak.jpg", "artifacts/keyframes/incident_evt_ped_cross_crit_02_peak.jpg"],
  "abstained": false,
  "latency_ms": 850,
  "retrieval_mode": "hybrid_rerank"
}
```

---

## Cloud Deployment

### Option 1: Render (Recommended)

1. **MongoDB Atlas M0 Free Tier**
   - Create cluster at [cloud.mongodb.com](https://cloud.mongodb.com)
   - Get connection string → set as `MONGODB_URI` in Render env vars
   - Create Atlas Vector Search index using [`atlas_vector_index.json`](atlas_vector_index.json)

2. **Render Blueprint**
   ```bash
   # Connect GitHub repo to Render
   # Blueprint at render.yaml auto-creates:
   # - visioncore-api (Docker)
   # - visioncore-ui (Docker)
   # - MongoDB (use Atlas instead)
   # - Qdrant (Docker)
   ```

3. **Set Secrets in Render Dashboard**
   - `MONGODB_URI`: MongoDB Atlas connection string
   - `OLLAMA_BASE_URL`: If using external Ollama instance

4. **Deploy** → Render auto-builds and deploys on push to main

### Option 2: Hugging Face Spaces (Docker)

```bash
# Create Space with Docker SDK
# hf space create visioncore --docker

# Push to HF Hub
git push hf main
```

### Option 3: Docker Compose (VPS/EC2)

```bash
# Production deployment
docker compose -f docker-compose.prod.yml up -d

# Check health
curl http://localhost:8000/health
```

---

## Environment Variables (Production)

```bash
# Core
VECTOR_BACKEND=atlas                    # atlas | qdrant
LLM_PROVIDER=ollama                     # ollama | openai

# MongoDB Atlas
MONGODB_URI=mongodb+srv://user:pass@cluster.mongodb.net
MONGODB_DB=visioncore

# Atlas Vector Search
ATLAS_VECTOR_INDEX_NAME=vector_index
ATLAS_VECTOR_DIMENSIONS=384

# Qdrant (if using local vector store)
QDRANT_HOST=qdrant
QDRANT_PORT=6333

# YOLO
YOLO_MODEL_PATH=models/yolov8n.onnx
YOLO_DEVICE=cpu
YOLO_CONF_THRESHOLD=0.25
YOLO_IOU_THRESHOLD=0.45

# LLM
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://host.docker.internal:11434
OLLAMA_MODEL=llama3.1:8b
OLLAMA_TEMPERATURE=0.1

# RAG
RAG_RETRIEVAL_MODE=hybrid_rerank
RAG_TOP_K=20
RAG_RERANK_TOP_K=5

# API
API_HOST=0.0.0.0
API_PORT=8000
LOG_LEVEL=INFO
```

---

## Evaluation & CI

### Run Evaluations Locally

```bash
# CV benchmarks (PyTorch vs ONNX latency, sliced recall)
python -m visioncore.evals.eval_cv \
  --videos data/videos/*.mp4 \
  --backends pytorch onnx \
  --output artifacts/eval_cv_results.json

# RAG evaluation (retrieval ablation + DeepEval)
python -m visioncore.evals.eval_rag \
  --deterministic-only \
  --output artifacts/eval_rag_results.json

# Generate BENCHMARKS.md
python scripts/generate_benchmarks.py
```

### CI Pipeline (GitHub Actions)

```yaml
# .github/workflows/ci.yml runs on every push/PR:
# 1. Lint & Format (ruff)
# 2. Unit & Integration Tests (61 tests)
# 3. RAG Regression Gate (Recall@5, Citation Precision, Abstention Accuracy)
# 4. CV Regression Gate (latency, recall thresholds)
# 4. DeepEval Gate (Faithfulness, Answer Relevancy) - optional
# 5. Docker Build + Test
# 6. Deploy to Staging (main branch)
# 7. Deploy to Production (on tag)
```

### Regression Thresholds

| Metric | Threshold |
|--------|-----------|
| CV Overall Recall | ≥ 0.75 |
| CV ONNX p99 Latency | ≤ 30 ms |
| RAG Recall@5 | ≥ 0.75 |
| RAG MRR@5 | ≥ 0.60 |
| RAG Citation Precision | ≥ 0.90 |
| RAG Abstention Accuracy | ≥ 0.95 |
| Faithfulness | ≥ 0.70 |
| Answer Relevancy | ≥ 0.70 |

---

## License

MIT License - see [LICENSE](LICENSE) for details.

---

## Contributing

1. Follow [Conventional Commits](https://www.conventionalcommits.org/)
2. Run `ruff check . && ruff format . && pytest` before PR
3. Update `docs/SPRINT_BOARD.md` with verification evidence
4. Ensure all DoD criteria pass for the target sprint