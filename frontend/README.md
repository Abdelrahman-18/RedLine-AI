# TransitGuard AI — Frontend Workspace (Stage 4 UI)

Owned by the Frontend Team. Built with **React + TypeScript + Vite**.

## Day-1 Setup (No GPU Required)

1. Start Docker Redis + TimescaleDB and the Mock Backend from the repo root:
   - Double-click `start_mock_mode.bat` (or run `MOCK_MODE=true uvicorn backend.main:app --host 0.0.0.0 --port 8000`)
   - Verify `http://localhost:8000/api/v1/health` returns `"mode": "mock"`.
2. Install frontend dependencies & start Vite dev server (`http://localhost:5173`):
   ```bash
   cd frontend
   npm install
   npm run dev
   ```

## Folder Structure
- `src/pages/` — 4 core Station Operations screens (Live Grid, Triage Queue, Analytics/Shift Report, Polygon Calibration)
- `src/components/` — Reusable video tiles, alert banners, modals, HUD badges
- `src/services/` — REST API client wrappers (`http://localhost:8000/api/v1/...`)
- `src/hooks/` — WebSocket alert/telemetry hook (`ws://localhost:8000/ws/alerts`)
- `src/types/transitguard.ts` — Shared TypeScript types matching backend schemas
- See `../docs/API_CONTRACT.md` and `../docs/design/README.md`.
