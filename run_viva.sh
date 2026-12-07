#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "============================================================"
echo "  VisionCore Portable Viva Edition (Mac/Linux Launcher)"
echo "============================================================"

# 1. Locate Python 3.10+
PY_CMD=""
for candidate in python3 python; do
  if command -v "$candidate" >/dev/null 2>&1; then
    if "$candidate" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >/dev/null 2>&1; then
      PY_CMD="$candidate"
      break
    fi
  fi
done

if [ -z "$PY_CMD" ]; then
  echo "[ERROR] Python 3.10 or higher is required. Please install Python 3.10+ and retry." >&2
  exit 1
fi

# 2. Create .venv_viva if missing and install lightweight dependencies
if [ ! -x ".venv_viva/bin/python" ]; then
  echo "[1/3] Creating lightweight virtual environment (.venv_viva)..."
  "$PY_CMD" -m venv .venv_viva
fi

if ! .venv_viva/bin/python -c "import streamlit, onnxruntime, cv2, numpy, PIL, pydantic" >/dev/null 2>&1; then
  echo "[2/3] Installing Portable Viva dependencies (requirements-viva.txt)..."
  .venv_viva/bin/python -m pip install --upgrade pip
  .venv_viva/bin/python -m pip install -r requirements-viva.txt
else
  echo "[2/3] Portable Viva environment already ready."
fi

# 3. Verify ONNX model exists
if [ ! -f "models/yolov8n.onnx" ]; then
  echo "[ERROR] Missing models/yolov8n.onnx!" >&2
  echo "Please run 'python scripts/prepare_viva_model.py' on your main PC and copy models/yolov8n.onnx here." >&2
  exit 1
fi

# 4. Launch Streamlit dashboard
echo "[3/3] Starting VisionCore Portable Viva Dashboard..."
exec .venv_viva/bin/streamlit run viva_app.py --server.headless false --theme.base dark
