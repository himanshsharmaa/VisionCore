# VisionCore Multi-Stage Production Dockerfile
# Optimized for CPU inference (ONNX) on free cloud tiers

# ==============================================================================
# STAGE 1: Build dependencies and compile wheels
# ==============================================================================
FROM python:3.10-slim AS builder

# Install system dependencies for building
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy dependency files
COPY pyproject.toml ./

# Install build dependencies and create wheels
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip wheel --no-cache-dir --wheel-dir /app/wheels -e .

# ==============================================================================
# STAGE 2: Runtime with ONNX Runtime and OpenCV
# ==============================================================================
FROM python:3.10-slim AS runtime

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN groupadd -r visioncore && useradd -r -g visioncore -d /app -s /sbin/nologin visioncore

# Set working directory
WORKDIR /app

# Copy wheels from builder
COPY --from=builder /app/wheels /app/wheels

# Install from wheels (faster, no build deps needed)
RUN pip install --no-cache-dir /app/wheels/*.whl && \
    rm -rf /app/wheels

# Copy application code
COPY --chown=visioncore:visioncore visioncore/ ./visioncore/
COPY --chown=visioncore:visioncore scripts/ ./scripts/
COPY --chown=visioncore:visioncore docker-compose.prod.yml ./

# Create directories for artifacts and models
RUN mkdir -p /app/artifacts/keyframes /app/models && \
    chown -R visioncore:visioncore /app/artifacts /app/models

# Switch to non-root user
USER visioncore

# Environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    VECTOR_BACKEND=qdrant \
    LLM_PROVIDER=ollama \
    YOLO_DEVICE=cpu \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    UI_PORT=8501

# Expose ports
EXPOSE 8000 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command (API server)
CMD ["uvicorn", "visioncore.api.main:app", "--host", "0.0.0.0", "--port", "8000"]