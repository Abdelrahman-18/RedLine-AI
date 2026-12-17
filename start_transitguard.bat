@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   TransitGuard AI - Unified Dual-Path Backend Launcher
echo ============================================================
echo.

echo [1/4] Checking Docker Desktop status...
docker info >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Docker Desktop is not running.
    echo Please open Docker Desktop, wait until it says Running, and try again.
    echo.
    pause
    exit /b 1
)

echo [2/4] Verifying Python virtual environment...
if not exist "%~dp0.venv\Scripts\python.exe" (
    echo [ERROR] Missing Python virtual environment at "%~dp0.venv\Scripts\python.exe".
    echo Please create the venv and install dependencies before starting.
    echo.
    pause
    exit /b 1
)

echo [3/4] Starting Redis and TimescaleDB containers...
docker compose up -d --wait
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to start Docker Compose services cleanly.
    echo.
    pause
    exit /b 1
)

set "HF_HOME=%~dp0.cache\huggingface"
set "HF_HUB_CACHE=%~dp0.cache\huggingface\hub"
set "TMP=%~dp0.tmp"
set "TEMP=%~dp0.tmp"
set "UV_CACHE_DIR=%~dp0.cache\uv"
set "YOLO_CONFIG_DIR=%~dp0.cache\ultralytics"

if not exist "%HF_HUB_CACHE%" mkdir "%HF_HUB_CACHE%"
if not exist "%TMP%" mkdir "%TMP%"
if not exist "%UV_CACHE_DIR%" mkdir "%UV_CACHE_DIR%"
if not exist "%YOLO_CONFIG_DIR%" mkdir "%YOLO_CONFIG_DIR%"

echo [4/4] Launching FastAPI + Path B Worker (Uvicorn on port 8000)...
echo.
echo   Swagger UI : http://localhost:8000/docs
echo   Health     : http://localhost:8000/api/v1/health
echo   Press Ctrl+C to stop Uvicorn cleanly, or run stop_transitguard.bat.
echo.

"%~dp0.venv\Scripts\python.exe" -m uvicorn backend.main:app --host 0.0.0.0 --port 8000

echo.
pause
endlocal
