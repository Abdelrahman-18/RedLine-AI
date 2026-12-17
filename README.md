# TransitGuard AI

**Dual-Path Real-Time Metro & Rail Station Safety Operations Platform** — combining deterministic local GPU safety reflexes (`< 500 ms` hard SLA) with asynchronous analytics, persistence, and a Station Operations Center UI.

---

## Architecture: Strict Dual-Path Separation

- **Path A — Deterministic Safety Reflex (Sync, `< 500 ms` SLA):**
  - Local GPU CV (`vision_engine/`): Abandoned Luggage 5m owner-proximity engine (`yolo26m.pt` + BoT-SORT) and Track Intrusion / Fall Detection (`yolo26n-pose.pt` + `FallSTGCN` + cached `yolo26n_railrakshak_seg.pt` Shapely `Track_Polygon`).
  - Zero LLM calls, zero cloud calls, zero direct DB writes in the frame loop. Publishes alerts/telemetry to Redis Pub/Sub and `transitguard:path_b_queue`.
- **Path B — Async Analytics & Persistence (`backend/path_b_worker.py`):**
  - Independent worker draining Redis every `5.0s` (or `50` items) into TimescaleDB hypertables (`safety_events`, `telemetry_metrics`), storing snapshots, and generating async Shift Safety Reports (`backend/shift_summary.py`).

---

## Monorepo Ownership

| Directory | Purpose | Owner |
| :--- | :--- | :--- |
| `vision_engine/` | Path A GPU computer vision modules (`luggage/`, `track_safety/`, `unified_runner.py`) | AI Lead |
| `backend/` | FastAPI REST/WebSocket/MJPEG server, `MockCameraRunner`, `PathBWorker` | Backend Team |
| `infra/` & `docker-compose.yml` | Redis + TimescaleDB PG17 containers & SQL schema | Backend Team |
| `frontend/` | React + TypeScript + Vite Station Operations Center UI | Frontend Team |
| `docs/` | API contract, team workflow, UI/UX design specs (`docs/design/`) | Shared / UI-UX |
| `configs/`, `scripts/`, `tests/` | Pipeline YAML configs, benchmarks/smoke tests, and `pytest` verification | Shared |

---

## Quick Start

### Option A: No-GPU Team Mode (Recommended for Backend / Frontend / UI-UX Devs)
Runs a pure-Pillow 15 FPS synthetic CCTV stream + on-demand event trigger with **zero PyTorch, zero CUDA, zero `.pt` weights**:

```powershell
copy .env.example .env
# Set MOCK_MODE=true inside .env
docker compose up -d --wait
uv venv .venv
uv pip install --python .venv\Scripts\python.exe -r requirements-backend.txt
```
- **Windows:** Double-click `start_mock_mode.bat` (or run `stop_transitguard.bat` to stop).
- **Manual CLI:** `MOCK_MODE=true .venv/Scripts/python.exe -m uvicorn backend.main:app --host 0.0.0.0 --port 8000`
- **Swagger Docs:** `http://localhost:8000/docs`

### Option B: Full GPU Inference Mode (AI / Local RTX 3060 Host)
Requires CUDA PyTorch + trained/COCO weights under `weights/` and repo root:
- **Windows:** Double-click `start_transitguard.bat` (starts Docker Redis + TimescaleDB and Uvicorn with `D:\` caches).
- See [`docs/TEAM_WORKFLOW.md`](docs/TEAM_WORKFLOW.md) and [`docs/API_CONTRACT.md`](docs/API_CONTRACT.md) for full details.
