@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   TransitGuard AI - Graceful Shutdown
echo ============================================================
echo.

echo [1/2] Stopping any active camera streams on localhost:8000...
curl -s --connect-timeout 2 --max-time 3 -X POST "http://localhost:8000/api/v1/cameras/cam_platform_1/stop" >nul 2>&1
curl -s --connect-timeout 2 --max-time 3 -X POST "http://localhost:8000/api/v1/cameras/cam_concourse_1/stop" >nul 2>&1

echo [2/2] Stopping Docker containers (preserving all data volumes)...
docker compose stop
if errorlevel 1 (
    echo.
    echo [WARN] docker compose stop returned a non-zero status. Check Docker Desktop if needed.
    echo.
    pause
    exit /b 1
)

echo.
echo [OK] TransitGuard AI containers stopped cleanly (volumes preserved).
echo If Uvicorn is still running in another window, press Ctrl+C there to close it.
echo.
pause
endlocal
