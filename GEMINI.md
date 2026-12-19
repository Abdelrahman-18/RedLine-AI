# RedLine AI — Persistent Workspace Rules & Architectural Constraints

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
- `ai_services/` — Standalone Path B Gemini LLM Layer (`RedLineGeminiClient`, 3-frame contact sheet builder, structured `AlertVerificationResult` & `ShiftReportOutput` schemas; offline-safe)
- `configs/` — YAML pipeline configs and per-camera homography/polygon JSONs
- `scripts/` — Offline evaluation, calibration, export, and benchmark scripts
- `tests/` — Deterministic `pytest` unit and integration tests
- `backend/` — Stage 3 FastAPI REST/WebSocket/MJPEG API, Path B async worker, Shift Summary generator, and No-GPU `MockCameraRunner`
- `frontend/` — Vite + React + TypeScript scaffold for Stage 4 Station Operations Center UI (`src/pages/`, `components/`, `services/`, `hooks/`, `types/redline.ts`)
- `docs/` — Shared team contract (`docs/API_CONTRACT.md`, `docs/TEAM_WORKFLOW.md`, `docs/design/`)
- `infra/` — TimescaleDB initialization SQL (`infra/init_db.sql`) for root `docker-compose.yml` (`./data/redis`, `./data/timescaledb`)
- `docker/` — Reserved for optional production containerization artifacts
- `outputs/` — Generated runtime artifacts (annotated previews, benchmark CSV/Markdown reports)
- **Python Environment:** Always execute project scripts and tests using `d:\Grad_Project\.venv\Scripts\python.exe` (managed with `uv`, PyTorch `cu124`).

## 6. Milestone Checkpoints
- **Feature 1 — Abandoned Luggage v2 (Tier 1 + Tier 2) [COMPLETE & VERIFIED]:**
  - Upgraded `vision_engine/luggage/` (`configs/luggage_config.yaml`): `yolo26m.pt` FP16 (`imgsz=960`, `conf=0.20`), dedicated fixed-CCTV luggage tracker `vision_engine/configs/redline_luggage_tracker.yaml` (`botsort`, `gmc_method: none`, `track_buffer: 90`, `track_high_thresh: 0.20`, `new_track_thresh: 0.25`, with exported-backend fallback), and online MAD-trimmed perspective depth curve `px_per_m(y)` (`scale_mode: "perspective"`).
  - Upgraded `LuggageStateMachine` (`vision_engine/luggage/state_machine.py`) with safe `CARRIED` check (`>=65%` person containment AND elevated above knee/ankle zone OR co-moving), multi-frame co-movement/wrist-contact owner scoring, appearance-aware HSV + IoU static re-association, and floor-patch verification (ticks during confirmed occlusion; clears immediately as `PICKED_UP` on empty floor).
  - Hardened `DualRateBackgroundSubtractor` (`vision_engine/luggage/dual_bg.py`) + `LuggageROIManager` (`vision_engine/luggage/roi.py`) with frozen static masks (`max_frozen_blobs=4`), shadow rejection, removed-object ghost filter, sane area/aspect caps, and resolution-safe monitored/exclusion polygons.
  - Integrated shared `PoseTracker` persons + configurable `bag_detect_stride: 2` (`classes=[24, 26, 28]` bag-only) inside `UnifiedCameraRunner`, plus standalone CLI `scripts/verify_luggage_clip.py`.
  - **Verified:** **33/33** vision unit tests passing (`tests/test_luggage_state_machine.py` 21/21 + `tests/test_track_safety.py` 12/12); concurrent Track Safety + Luggage (`Test2.mp4`, `1280x720`, `stride=2`): **`50.17 ms` mean** (`P95 = 66.10 ms`, **`19.93 FPS`**), **`555.4 MB`** peak GPU VRAM (`214.7 MB` PyTorch alloc); ABODA `Run E3` (`46.41 FPS`, `21.55 ms`, `-40%` alerts, `video2`/`video6` 0 FP). Tier 3 custom luggage fine-tuning deferred for later.
- **Feature 2 — Path A Track Intrusion & Fall Detection v2 [COMPLETE & VERIFIED]:**
  - Upgraded pose backbone to **`yolo26m-pose.pt`** (`weights/yolo26m-pose.pt`, `imgsz=960`, FP16 on CUDA, env override `REDLINE_POSE_MODEL`, fallback `yolo26s-pose.pt`) on **`ultralytics==8.4.248`** (preserving `torch 2.6.0+cu124`).
  - Fixed-CCTV tracker config `vision_engine/configs/redline_tracker.yaml` (`ultralytics-tracker`, `with_reid: True`, `max_age: 6.0`, `track_low_thresh: 0.1`, `new_track_thresh: 0.45`) with automatic fallback to `vision_engine/configs/redline_botsort_fallback.yaml` (`botsort`, `gmc_method: none`, `track_buffer: 90`) on exported backends (`.engine`/`.onnx`).
  - Upgraded `TrackPolygonManager` (`vision_engine/track_safety/track_polygon.py`) with normalized `[0..1]` + `(ref_w, ref_h)` resolution scaling, `shapely.make_valid` repair, `LineString` trajectory breach check (outside-to-outside crossings), `point_depth_inside`, and dashed amber `caution_margin_px=35.0` (`EDGE_WARNING`).
  - Upgraded `TrackIntrusionEngine` (`vision_engine/track_safety/intrusion_engine.py`) with raw-ankle foot dots (+3% bottom-center backup, zero EMA lag), 2-frame/deep-20px breach hysteresis + 5-frame clear, per-ID independent cooldowns, ST-GCN metadata verification + occlusion carry-forward/EMA smoothing, and hybrid biomechanical + ST-GCN fusion (`TRACK_FALL` T1, `PLATFORM_FALL` T2).
  - Upgraded `TrackSafetyVisualizer` (`DEBUG_OVERLAY=true` metrics) and added `scripts/verify_vision_clip.py` (CLI or interactive click-to-draw polygon).
  - **Verified:** **26/26** vision unit tests passing (`tests/test_luggage_state_machine.py` 14/14 + `tests/test_track_safety.py` 12/12); `backend.main` imports cleanly; `verify_vision_clip.py` on `Test2.mp4` (`1280x720`, 192 frames): **`31.67 ms` mean** (`P95 = 36.75 ms`, **`31.58 FPS`**), peak GPU VRAM **`479.4 MB`** (`128.8 MB` PyTorch alloc), `1` unique ID `[1]`. *(Note: Docker Desktop was stopped during this run, so backend integration suites require starting Docker Desktop to re-run.)*
- **Stage 3 — Unified Dual-Path Backend [COMPLETE & VERIFIED]:**
  - **Infrastructure (`docker-compose.yml`, `infra/init_db.sql`):** `redis:7-alpine` (`6379`, bind-mounted `./data/redis`) and `timescale/timescaledb:latest-pg17` (`5432`, bind-mounted `./data/timescaledb`, `PGDATA=/var/lib/postgresql/data/pgdata`) with `cameras`, `safety_events` hypertable, `interlock_logs`, `telemetry_metrics` hypertable, and `shift_summaries`.
  - **Path A Vision Orchestrator (`vision_engine/unified_runner.py`):** Threaded `UnifiedCameraRunner` with 3-frame CUDA warm-up, concurrent Track Safety + Abandoned Luggage toggles, thread-safe live manual polygon hot-reload (`TrackPolygonManager.set_manual_polygon`), non-blocking snapshot writes (`outputs/live_snapshots/`), MJPEG frame buffer, Redis Pub/Sub (`redline:alerts`, `redline:telemetry`), and `redline:path_b_queue`.
  - **FastAPI + Path B Worker (`backend/`):** `PathBWorker` draining `redline:path_b_queue` every `5.0s` (or `50` items) via `psycopg` `executemany` with failure requeue, `backend/shift_summary.py` (async Gemini with deterministic markdown fallback), and `backend/main.py` serving all 12 REST/MJPEG/WebSocket endpoints (`/api/v1/health`, `/api/v1/cameras`, `/start`, `/stop`, `/stream`, `/polygon`, `/events`, `/acknowledge`, `/interlock/{id}/reset`, `/analytics/summary`, `/analytics/shift-report`, `WS /ws/alerts`).
  - **Run Commands:** `docker compose up -d` then `d:\Grad_Project\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 0.0.0.0 --port 8000` (keeping `HF_HOME`/`TMP`/`TEMP`/`UV_CACHE_DIR`/`YOLO_CONFIG_DIR` on `D:\`).
  - **One-Click Windows Launch:** Double-click `start_redline.bat` (checks Docker Desktop, verifies `.venv`, starts `docker compose up -d --wait`, sets `%~dp0`-relative cache env vars, prints `http://localhost:8000/docs`, and starts Uvicorn) and `stop_redline.bat` (stops `cam_platform_1`/`cam_concourse_1` via REST if running and runs `docker compose stop`, preserving all volumes).
  - **Verified:** **28/28** passing `pytest` tests (`tests/test_luggage_state_machine.py` + `tests/test_track_safety.py` + `tests/test_backend_dual_path.py`) and live `scripts/smoke_test_stage3.py` passing on RTX 3060 (`Test2.mp4` running Track Safety + Luggage concurrently: `mean_path_a = 302.05 ms`, VRAM `550.4 / 6144.0 MB`, MJPEG frames, WebSocket alerts/telemetry, snapshot serving, and TimescaleDB persistence verified).
- **Standalone Gemini LLM Layer (`ai_services/`) + Vision Patches [COMPLETE & VERIFIED]:**
  - Built standalone `ai_services/` (`schemas.py`, `contact_sheet.py`, `gemini_client.py`, `__init__.py`) on official `google-genai==3.12.0` Interactions API (`client.interactions.create`, `response_format` JSON schema) with `gemini-4-hydrogen` primary, automatic fast transient-503 failover to `gemini-3.5-flash-lite` (`GEMINI_FALLBACK_MODEL`), stdlib `SSLContext` + `certifi` + Windows CAs workaround for `pip-system-certs` recursion, daemon-thread timeout guard, async wrappers, and safe offline fallbacks (`is_real_hazard=True`, `used_fallback=True`).
  - Added `scripts/verify_gemini_llm.py` (`--mode offline|live`, `--snapshot`, `--test-shift-report`) and `tests/test_gemini_client.py` (5/5 passing).
  - Applied 3 surgical vision patches: unowned static bag `2.0 m` proximity guard (`unowned_attend_radius_m`), Dual-BG top/bottom 5% OSD border strip exclusion (`osd_border_margin_frac`), and Track Safety cropped-leg 3-point bottom-edge + knee footprint (`enable_cropped_leg_footprint`) with `y >= 24 px` label clamping.
  - **Verified:** **41/41** tests passing (`test_track_safety.py` 13/13, `test_luggage_state_machine.py` 23/23, `test_gemini_client.py` 5/5); `backend.main` imports cleanly; live Gemini end-to-end verified (`video1` TP `0.94`, `video11` FALSE_ALARM/DISMISS `0.95`, grounded Shift Report, `used_fallback=False`). Backend hooks deferred until Sprint 1 backend PRs merge.
- **Team Onboarding & No-GPU Mock Mode [COMPLETE & VERIFIED]:**
  - **Lightweight Deps & Lazy Imports:** Split CPU-only `requirements-backend.txt` (zero PyTorch/CUDA/Ultralytics) and refactored `backend/main.py`, `backend/config.py`, `backend/constants.py`, and `backend/path_b_worker.py` so importing/running FastAPI never requires `torch` or `ultralytics`.
  - **Mock Engine (`backend/mock_runner.py`):** Pure-Pillow 15 FPS `MockCameraRunner` matching `UnifiedCameraRunner` (synthetic platform MJPEG, live hot-reloadable `Track_Polygon`, 1 Hz telemetry, periodic events + JPEG snapshots) plus `POST /api/v1/mock/trigger-event` (`403` when `MOCK_MODE=false`) and one-click `start_mock_mode.bat`.
  - **Monorepo Scaffolding:** Vite React-TS template in `frontend/` (no `node_modules` committed) with `src/types/redline.ts`, root `README.md`, `docs/API_CONTRACT.md`, `docs/TEAM_WORKFLOW.md`, `docs/design/README.md`, and `.github/PULL_REQUEST_TEMPLATE.md`.
  - **Verified:** **30/30** passing `pytest` tests across all 4 suites (`tests/test_luggage_state_machine.py`, `tests/test_track_safety.py`, `tests/test_backend_dual_path.py`, `tests/test_mock_mode.py`).
