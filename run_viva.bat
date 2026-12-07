@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ============================================================
echo   VisionCore Portable Viva Edition (Windows Launcher)
echo ============================================================

REM 1. Locate Python 3.10+
set "PY_CMD="
where py >nul 2>&1
if %errorlevel%==0 (
    py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
    if !errorlevel!==0 set "PY_CMD=py -3"
)
if not defined PY_CMD (
    where python >nul 2>&1
    if %errorlevel%==0 (
        python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
        if !errorlevel!==0 set "PY_CMD=python"
    )
)
if not defined PY_CMD (
    echo [ERROR] Python 3.10 or higher is required. Please install Python 3.10+ and retry.
    pause
    exit /b 1
)

REM 2. Create .venv_viva if missing and install lightweight dependencies
if not exist ".venv_viva\Scripts\python.exe" (
    echo [1/3] Creating lightweight virtual environment ^(.venv_viva^)...
    %PY_CMD% -m venv .venv_viva
    if !errorlevel! neq 0 (
        echo [ERROR] Failed to create .venv_viva.
        pause
        exit /b 1
    )
)

".venv_viva\Scripts\python.exe" -c "import streamlit, onnxruntime, cv2, numpy, PIL, pydantic" >nul 2>&1
if %errorlevel% neq 0 (
    echo [2/3] Installing Portable Viva dependencies ^(requirements-viva.txt^)...
    ".venv_viva\Scripts\python.exe" -m pip install --upgrade pip
    ".venv_viva\Scripts\python.exe" -m pip install -r requirements-viva.txt
    if !errorlevel! neq 0 (
        echo [ERROR] Failed to install requirements-viva.txt.
        pause
        exit /b 1
    )
) else (
    echo [2/3] Portable Viva environment already ready.
)

REM 3. Verify ONNX model exists
if not exist "models\yolov8n.onnx" (
    echo [ERROR] Missing models\yolov8n.onnx!
    echo Please run "python scripts\prepare_viva_model.py" on your main PC and copy models\yolov8n.onnx here.
    pause
    exit /b 1
)

REM 4. Launch Streamlit dashboard
echo [3/3] Starting VisionCore Portable Viva Dashboard...
".venv_viva\Scripts\streamlit.exe" run viva_app.py --server.headless false --theme.base dark
endlocal
