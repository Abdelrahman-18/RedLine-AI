# TransitGuard AI — Persistent Workspace Rules & Architectural Constraints

These architectural and engineering rules govern all development in `d:\Grad_Project`. Do NOT drift from these constraints across sessions.

## 1. Hardware & Deployment Target
- **Primary Hardware:** Single Windows laptop equipped with **NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM / 6144 MiB)**, Driver 555.99+, CUDA 12.5.
- **Containerized Infrastructure (Stage 3+):** Local Docker Compose (`redis:7-alpine`, `timescale/timescaledb:latest-pg16`, `fastapi-backend`, `path-b-worker`), while Path A GPU inference runs natively on the Windows host (or GPU-enabled container) talking to Dockerized Redis on `localhost:6379`.
- **VRAM Budget Discipline:** Always run vision models in FP16 (`half=True`, TensorRT `.engine` in Stage 3+) on `device=0` and keep concurrent VRAM footprint comfortably within 6 GB.
- **Disk & Cache Discipline (`C:` has minimal free space):** Never write large datasets, model caches, or temp artifacts to `C:`. Always keep `HF_HOME=D:\Grad_Project\.cache\huggingface`, `HF_HUB_CACHE=D:\Grad_Project\.cache\huggingface\hub`, `TMP=D:\Grad_Project\.tmp`, `TEMP=D:\Grad_Project\.tmp`, `UV_CACHE_DIR=D:\Grad_Project\.cache\uv`, and `YOLO_CONFIG_DIR=D:\Grad_Project\.cache\ultralytics`.

## 2. Strict Dual-Path Separation
- **Path A — Deterministic Safety Reflex (Sync):**
  - Local GPU vision loop (`< 500 ms` hard SLA, ~120–220 ms target).
  - **ZERO LLM calls**, **ZERO cloud calls**, and **ZERO direct PostgreSQL/TimescaleDB writes** inside the frame processing loop.
  - Emits compact structured JSON events (Pydantic schemas) to Redis Pub/Sub and streams lightweight telemetry/frames to Redis Streams/Ring Buffer (Stage 3+).
- **Path B — Cognitive & Analytics Pipeline (Async):**
  - Independent background worker reading Redis Streams every 5 seconds for batched TimescaleDB writes, encoding 8-second replay clips on alert triggers, running statistical/linear-regression crowd forecasts, and invoking on-demand async LLM shift summary PDFs.
  - Must never block or slow down Path A.

## 3. Scope Locks
- **STRICTLY CUT (Do NOT implement):**
  - Passenger Mobile PWA (`/passenger/sos`)
  - Arabic Voice SOS (Whisper / AraBERTv2)
  - True PyTorch Grad-CAM backpropagation (use deterministic Visual Explanation Overlays instead)
- **DEFERRED (Post-MVP / Bonus only):**
  - RWF-2000 3D-CNN violence detection
  - Cross-camera OSNet ReID

## 4. Critical Data & Evaluation Rule
- **NEVER train an object detector from scratch on ABODA.**
- `ABODA-master/` (`video1.avi`–`video11.avi`) is a strictly held-out 11-video evaluation benchmark. Use pretrained COCO weights (e.g., `yolo26m.pt`, swappable with `yolo11m.pt` / `yolov8m.pt` / `.engine`) for zero-training evaluation and measure FPS, inference latency, recall, false alarms, and time-to-detect.
- Always reset tracker/state-machine state strictly between independent video sequences so zero track IDs or Kalman filter state leak across videos.

## 5. Monorepo Layout & Environment
- `vision_engine/` — Path A GPU computer vision modules (`vision_engine/luggage/` and `vision_engine/track_safety/`)
- `configs/` — YAML pipeline configs and per-camera homography/polygon JSONs
- `scripts/` — Offline evaluation, calibration, export, and benchmark scripts
- `tests/` — Deterministic `pytest` unit and integration tests
- `backend/` — Stage 3 FastAPI REST/WebSocket/MJPEG API, Path B async worker, Shift Summary generator, and No-GPU `MockCameraRunner`
- `frontend/` — Vite + React + TypeScript scaffold for Stage 4 Station Operations Center UI (`src/pages/`, `components/`, `services/`, `hooks/`, `types/transitguard.ts`)
- `docs/` — Shared team contract (`docs/API_CONTRACT.md`, `docs/TEAM_WORKFLOW.md`, `docs/design/`)
- `infra/` — TimescaleDB initialization SQL (`infra/init_db.sql`) for root `docker-compose.yml` (`./data/redis`, `./data/timescaledb`)
- `docker/` — Reserved for optional production containerization artifacts
- `outputs/` — Generated runtime artifacts (annotated previews, benchmark CSV/Markdown reports)
- **Python Environment:** Always execute project scripts and tests using `d:\Grad_Project\.venv\Scripts\python.exe` (managed with `uv`, PyTorch `cu124`).

## 6. Milestone Checkpoints
- **Feature 1 — Abandoned Luggage v1 [COMPLETE & VERIFIED]:**
  - Implemented 4-stage engine under `vision_engine/luggage/` (`configs/luggage_config.yaml`): `yolo26m.pt` FP16 + BoT-SORT, optional Dual-BG hybrid with illumination & person-overlap guards, homography + `person_height` distance scaling, and deterministic 5m owner-proximity state machine with spatial cooldown & static ID re-association.
  - Verified with 14/14 passing tests (`tests/test_luggage_state_machine.py`) and ~39–51 FPS FP16 on RTX 3060 Laptop GPU; ABODA Runs A–D2 logged under `outputs/ablations/` (`Run D2` achieved 7/11 true positives). `LuggageDataset v6i` fine-tuning is deferred to post-MVP polish.
  - Keep existing `vision_engine/luggage/` code untouched while implementing Feature 2 (`vision_engine/track_safety/`).
- **Feature 2 — Path A Track Intrusion & Fall Detection v1 [COMPLETE & VERIFIED]:**
  - Implemented deterministic Path A safety reflex under `vision_engine/track_safety/` (`configs/track_safety_config.yaml`): `yolo26n-pose.pt` FP16 + BoT-SORT, `FallSTGCN` (`weights/stgcn_fallvision.pt`) with window-level isotropic normalization + SavGol smoothing, 60s-cached `yolo26n_railrakshak_seg.pt` Shapely `TrackPolygonManager` (`retina_masks=True`, curve-safe row-by-row scanline bridging + occluded lower-rail extrapolation, `10.0 px` safety buffer, startup `warmup_frames=5`, and Person-Protected Refresh Guard), and Tier-1/Tier-2 escalation state machine.
  - Trained ST-GCN on stem-grouped `FallVision` Stand clips (`B_D_*` excluded): held-out test sequence **`F1 = 0.9902`** (`AUC = 0.9926`, `0` false positives), GPU batch latency **`1.71–1.76 ms`**.
  - Fine-tuned `yolo26n-seg.pt` on `RailRakshak` (`4,469` labeled images): Box **`mAP@50 = 0.9387`**, Mask **`mAP@50 = 0.8465`** (`0.8774` peak at epoch 8, `P = 0.9409`), `15.89 ms` FP16 refresh latency.
  - Verified with **22/22** passing `pytest` tests (`tests/test_luggage_state_machine.py` + `tests/test_track_safety.py`) and end-to-end Path A latency **`24.7–32.79 ms/frame`** (`P95 = 28.35–51.13 ms`, well under `< 500 ms` SLA) logged in `outputs/path_a_benchmark.md`.
- **Stage 3 — Unified Dual-Path Backend [COMPLETE & VERIFIED]:**
  - **Infrastructure (`docker-compose.yml`, `infra/init_db.sql`):** `redis:7-alpine` (`6379`, bind-mounted `./data/redis`) and `timescale/timescaledb:latest-pg17` (`5432`, bind-mounted `./data/timescaledb`, `PGDATA=/var/lib/postgresql/data/pgdata`) with `cameras`, `safety_events` hypertable, `interlock_logs`, `telemetry_metrics` hypertable, and `shift_summaries`.
  - **Path A Vision Orchestrator (`vision_engine/unified_runner.py`):** Threaded `UnifiedCameraRunner` with 3-frame CUDA warm-up, concurrent Track Safety + Abandoned Luggage toggles, thread-safe live manual polygon hot-reload (`TrackPolygonManager.set_manual_polygon`), non-blocking snapshot writes (`outputs/live_snapshots/`), MJPEG frame buffer, Redis Pub/Sub (`transitguard:alerts`, `transitguard:telemetry`), and `transitguard:path_b_queue`.
  - **FastAPI + Path B Worker (`backend/`):** `PathBWorker` draining `transitguard:path_b_queue` every `5.0s` (or `50` items) via `psycopg` `executemany` with failure requeue, `backend/shift_summary.py` (async Gemini with deterministic markdown fallback), and `backend/main.py` serving all 12 REST/MJPEG/WebSocket endpoints (`/api/v1/health`, `/api/v1/cameras`, `/start`, `/stop`, `/stream`, `/polygon`, `/events`, `/acknowledge`, `/interlock/{id}/reset`, `/analytics/summary`, `/analytics/shift-report`, `WS /ws/alerts`).
  - **Run Commands:** `docker compose up -d` then `d:\Grad_Project\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 0.0.0.0 --port 8000` (keeping `HF_HOME`/`TMP`/`TEMP`/`UV_CACHE_DIR`/`YOLO_CONFIG_DIR` on `D:\`).
  - **One-Click Windows Launch:** Double-click `start_transitguard.bat` (checks Docker Desktop, verifies `.venv`, starts `docker compose up -d --wait`, sets `%~dp0`-relative cache env vars, prints `http://localhost:8000/docs`, and starts Uvicorn) and `stop_transitguard.bat` (stops `cam_platform_1`/`cam_concourse_1` via REST if running and runs `docker compose stop`, preserving all volumes).
  - **Verified:** **28/28** passing `pytest` tests (`tests/test_luggage_state_machine.py` + `tests/test_track_safety.py` + `tests/test_backend_dual_path.py`) and live `scripts/smoke_test_stage3.py` passing on RTX 3060 (`Test2.mp4` running Track Safety + Luggage concurrently: `mean_path_a = 302.05 ms`, VRAM `550.4 / 6144.0 MB`, MJPEG frames, WebSocket alerts/telemetry, snapshot serving, and TimescaleDB persistence verified).
- **Team Onboarding & No-GPU Mock Mode [COMPLETE & VERIFIED]:**
  - **Lightweight Deps & Lazy Imports:** Split CPU-only `requirements-backend.txt` (zero PyTorch/CUDA/Ultralytics) and refactored `backend/main.py`, `backend/config.py`, `backend/constants.py`, and `backend/path_b_worker.py` so importing/running FastAPI never requires `torch` or `ultralytics`.
  - **Mock Engine (`backend/mock_runner.py`):** Pure-Pillow 15 FPS `MockCameraRunner` matching `UnifiedCameraRunner` (synthetic platform MJPEG, live hot-reloadable `Track_Polygon`, 1 Hz telemetry, periodic events + JPEG snapshots) plus `POST /api/v1/mock/trigger-event` (`403` when `MOCK_MODE=false`) and one-click `start_mock_mode.bat`.
  - **Monorepo Scaffolding:** Vite React-TS template in `frontend/` (no `node_modules` committed) with `src/types/transitguard.ts`, root `README.md`, `docs/API_CONTRACT.md`, `docs/TEAM_WORKFLOW.md`, `docs/design/README.md`, and `.github/PULL_REQUEST_TEMPLATE.md`.
  - **Verified:** **30/30** passing `pytest` tests across all 4 suites (`tests/test_luggage_state_machine.py`, `tests/test_track_safety.py`, `tests/test_backend_dual_path.py`, `tests/test_mock_mode.py`).
