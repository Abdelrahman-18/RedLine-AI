# RedLine AI — Team Workflow & 5-Minute No-GPU Setup

## 1. Monorepo Folder Ownership

| Folder / Files | Owner | Notes |
| :--- | :--- | :--- |
| `vision_engine/`, `configs/`, `scripts/eval_*`, `scripts/train_*` | **AI team** | Local GPU Path A CV pipelines (YOLO26, BoT-SORT, ST-GCN, Shapely) |
| `backend/`, `infra/`, `docker-compose.yml` | **Backend Team (3 Devs)** | FastAPI REST/MJPEG/WebSockets, Path B worker, TimescaleDB, `MockCameraRunner` |
| `frontend/` | **Frontend Team (2 Devs)** | React + TypeScript + Vite Station Operations Center UI |
| `docs/design/` | **UI/UX Designer** | Figma links, screen specs, severity & status design tokens |
| `docs/API_CONTRACT.md` | **Shared (Backend + Frontend)** | Contract updated whenever REST/WebSocket schemas change |

---

## 2. GitHub Flow & Branch Rules

- `main` is always runnable and green (`pytest` passes). Never push directly to `main`.
- Branch naming:
  - Features: `feat/<area>-<short-slug>` (e.g., `feat/ui-live-camera-grid`, `feat/backend-replay-clip`)
  - Bug fixes: `fix/<area>-<short-slug>`
  - Docs/Design: `docs/<short-slug>`
- Keep PRs small, focused on your owned folder, and ensure **zero weights (`.pt`, `.engine`), datasets, videos, `.env`, or `node_modules/`** are ever staged.

---

## 3. 5-Minute No-GPU Local Setup (Backend, Frontend & UI/UX Devs)

You do **not** need an NVIDIA GPU, PyTorch, CUDA, datasets, or model weights.

### Prerequisites
- Docker Desktop (running)
- Python 3.11+ (`uv` or `pip`)
- Node.js 20+ (only needed for `frontend/`)

### Step 1: Clone & Create `.env`
```bash
git clone https://github.com/Abdelrahman-18/RedLine-AI.git
cd RedLine-AI
cp .env.example .env
```
Open `.env` and set:
```env
MOCK_MODE=true
```

### Step 2: Start Redis & TimescaleDB
```bash
docker compose up -d --wait
```

### Step 3: Install Lightweight Backend Dependencies (~10 seconds, Zero PyTorch)
- **Windows (uv):**
  ```powershell
  uv venv .venv
  uv pip install --python .venv\Scripts\python.exe -r requirements-backend.txt
  ```
- **macOS / Linux:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  pip install -r requirements-backend.txt
  ```

### Step 4: Start the Mock Backend
- **Windows One-Click:** Double-click `start_mock_mode.bat`
- **Cross-platform CLI:**
  ```bash
  MOCK_MODE=true .venv/bin/python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
  ```
  - Swagger UI: `http://localhost:8000/docs`
  - Synthetic MJPEG stream: start `cam_platform_1` via Swagger (`POST /api/v1/cameras/cam_platform_1/start`) then open `http://localhost:8000/api/v1/cameras/cam_platform_1/stream`
  - Fire an instant Tier-1 alarm anytime: `POST /api/v1/mock/trigger-event`

### Step 5: Run Frontend (Frontend Devs)
```bash
cd frontend
npm install
npm run dev
```
Vite dev server runs on `http://localhost:5173` (CORS already pre-configured in FastAPI).
