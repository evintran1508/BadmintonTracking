# SmashLog

**Badminton Video Analytics & 60fps Game AR Broadcast HUD**

[![CI](https://github.com/evintran1508/BadmintonTracking/actions/workflows/ci.yml/badge.svg)](https://github.com/evintran1508/BadmintonTracking/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker%20Compose-6%20Services-2496ED?logo=docker&logoColor=white)
![Schema](https://img.shields.io/badge/Match%20Schema-v2.0-F97316)

SmashLog turns a fixed single-camera badminton match recording into a synchronized **60fps Game AR broadcast playback** with 3D-grounded foot rings, Catmull-Rom shuttle ribbons, toggleable AR pose skeletons, shot speed estimation, multi-session comparison, and printable A4 PDF reports.

<p align="center">
  <img src="docs/assets/hud_demo.gif" alt="SmashLog 60fps Game AR HUD demo on real badminton clip" width="720" />
</p>

---

## Key Features

- **Zero-Calibration User Workflow**: Upload a video and go straight to tracking. Background court auto-scaling silently activates when lines are crisp; otherwise, pixel-space analytics and camera-space heatmaps run cleanly with nullable metric fields (no fabricated numbers).
- **Modern CV Tracking Pipeline**: Combines `YOLO11n-Pose` (batch inference + HSV torso appearance stitching + Savitzky-Golay smoothing) and `TrackNetV3` (8-frame sliding window with `bg_mode="concat"`) to output a strict Pydantic-validated `MatchDocument` JSON (`schema/match.schema.json`).
- **60fps Game AR Broadcast HUD**: Sub-frame interpolation (`requestVideoFrameCallback` + `hudInterpolator.ts`) delivers 3D-grounded foot rings with rear-arc occlusion, directional chevrons, Catmull-Rom tapered shuttle ribbons, strike shockwaves, consolidated top broadcast pill, and toggleable 13-joint AR pose skeleton (auto-enabled in slow-motion `< 0.75x`).
- **Decoupled Production Architecture**: Multi-container Docker Compose stack separating Nginx (`web`), FastAPI (`api` with sliding-window rate limiting and optional Bearer/JWT auth), dedicated Redis + RQ (`worker`), PostgreSQL (`postgres`), and S3-compatible MinIO (`minio`), with zero-config SQLite + LocalDisk fallback for local dev and unit tests.
- **Multi-Session Analytics & Export**: Non-destructive manual rally/player overrides, side-by-side session comparison, headless A4 PDF report generation via Playwright, and baked-in HUD MP4 export via FFmpeg + `@napi-rs/canvas`.

---

## System Architecture

### AI Data Pipeline

```mermaid
flowchart LR
    U[Video Upload MP4/MOV/AV1] --> N[FFmpeg H.264 + AAC Normalization]
    N --> C[Silent Court Auto-Scale\nTop-Hat + Hough]
    N --> Y[YOLO11-Pose Batch\n13-Joint Pose + Torso HSV]
    N --> T[TrackNetV3 Sliding Window\n512x288 Shuttle Heatmap]
    Y --> S[Hungarian Stitch\n+ Savitzky-Golay Smooth]
    C --> M[Shots, Rallies & Metrics]
    S --> M
    T --> M
    M --> J[MatchDocument JSON\nSchema v2.0]
    J --> H[60fps Game AR HUD\n+ PDF / HUD MP4 Export]
```

### Production Deployment Stack

```mermaid
flowchart TB
    B[Browser SPA] --> W[Nginx web\n:3001 -> :80]
    W -->|/api/* & Range MP4| A[FastAPI api :8000\nRate Limit + Optional Auth]
    A --> PG[(PostgreSQL 16\nJobs & Sessions)]
    A --> R[(Redis 7\nRQ Queue + Rate Limit)]
    A --> S3[(MinIO S3\nVideos / JSON / PDF)]
    R --> WK[Python RQ Worker\nAI Pipeline + HUD Export]
    WK --> PG
    WK --> S3
```

---

## Tech Stack

| Layer | Technologies |
| --- | --- |
| Frontend | React 19, TypeScript, Vite, Tailwind CSS, Recharts, Lucide React, Canvas 2D HUD |
| Backend API | FastAPI, Uvicorn, Pydantic v2, dual-mode PostgreSQL / SQLite (`psycopg` / `sqlite3`) |
| Task Queue & Worker | Redis 7, Python RQ (`rq`) with timeout, retries, cancellation flags, and dedicated worker container |
| Object Storage | MinIO (S3-compatible via `boto3`) with local filesystem fallback |
| Computer Vision | PyTorch, Ultralytics `YOLO11-Pose`, `TrackNetV3`, OpenCV, SciPy, FFmpeg / `ffprobe` |
| Security | Sliding-window rate limiting (Redis ZSET / memory fallback), `ffprobe` media validation, optional Bearer / HS256 JWT auth |
| Export & QA | Playwright Chromium (A4 PDF + UI tests `390×844`), `@napi-rs/canvas` (HUD MP4), GitHub Actions CI |

---

## Measured Benchmarks & Honest Evaluation Status

### Per-Stage CPU Timing Benchmark (Real Badminton Clip)

Measured via `python -m scripts.benchmark_pipeline --video out/drafts/draft_1e32b23c-405/input.mp4 --max-frames 240` on a genuine match recording (`1024×576 @ 30.0 fps`, 240 frames = `8.0s`, `mode=singles`, `calibrated=True`, `stride=3`, 3 shots detected, 240/240 pose frames).

- **Hardware**: Intel64 Family 6 Model 186 Stepping 2 (12 CPU cores), `device=cpu`, Python `3.12.10`, PyTorch `2.3.1+cpu`

| Stage | Time (s) | Share |
| --- | ---: | ---: |
| Video H.264 Normalization (FFmpeg) | 1.713 | 3.9% |
| Court Auto-Scale (Background) | 3.627 | 8.2% |
| Player Detection & Pose (YOLO11-Pose) | 7.419 | 16.7% |
| Track Stitch & Savitzky-Golay Smooth | 0.059 | 0.1% |
| Shuttle Tracking (TrackNetV3) | 29.250 | 65.9% |
| Shots, Rallies, Metrics & Schema Check | 0.020 | 0.0% |
| JSON Serialization | 0.026 | 0.1% |
| Model Warmup / Unattributed Overhead | 2.282 | 5.1% |
| **Total Pipeline (excl. normalize)** | **42.657** | - |
| **Total End-to-End** | **44.396** | **100.0%** |
| **Realtime Ratio (pipeline / clip duration)** | **5.33x** | - |

`TrackNetV3` dominates CPU runtime (65.9%). For full matches, run the worker on GPU (for example via the included Kaggle T4 notebook `kaggle_badminton_studio.ipynb`).

### Accuracy Evaluation Status (`eval/run.py`, Milestone R0.5)

- **Synthetic Unit Regression Suite (`synthetic_*`)**: All deterministic geometry, tracker, shot detector, schema, and HUD sync tests pass. Synthetic numbers are strictly for regression checks and are **never** counted as real-world accuracy.
- **V3 Shot & Motion Training on Real ShuttleSet Coordinates** (`30/7/7` match-level split across 44 matches, 4 projected camera families):
  - `ShotSeqNetV3 + HGB_v3` (50D, with court meters): **`0.9081` accuracy / `0.9021` macro-F1** (beats V1 `0.8772`; `Serve 1.000`, `Net 0.978`, `Clear 0.957`, `Smash 0.901`, `Drop 0.897`, `Lift 0.857`, `Drive 0.725`).
  - `ShotSeqNetV3 + HGB_v3` (without court meters): **`0.8896` accuracy / `0.8812` macro-F1** (beats V2 `0.8395`).
  - `PlayerMotionNetV3` (`hidden=96`): **`0.4817 m` conditional MAE** (`92.6% <= 1 m`), **`0.5586 m` unconditional MAE** (`88.7% <= 1 m`).
- **Real-Clip End-to-End Evaluation (`real_dev_01..03`, `real_test_01..02` — 5 unedited 8s clips, manually annotated via frame inspection, `real_test_*` frozen per Rule 4)**:

| Clip | Angle / Mode | 4/2-Player Coverage & ID Sw | Shuttle Recall@15px | Shot P / R (±5f) | CPU Speed |
| --- | --- | --- | ---: | --- | ---: |
| `real_dev_01` | BWF rear broadcast, doubles (25fps) | 62.5% / 7 sw | 100.0% (4/4) | 0.29 / 0.29 | 6.23× |
| `real_dev_02` | Club low-angle, doubles (30fps) | 13.8% / 9 sw | 66.7% (2/3) | 0.25 / 0.25 | 4.30× |
| `real_dev_03` | Club 90° side-net, singles (30fps) | 83.3% / 0 sw | 100.0% (6/6) | 0.75 / 0.38 | 6.00× |
| `real_test_01` | BWF rear + side cut, singles (25fps) | 71.0% / 4 sw | 100.0% (4/4) | 0.80 / 0.50 | 4.25× |
| `real_test_02` | Club oblique corner, singles (30fps) | 90.4% / 3 sw | 100.0% (4/4) | 0.50 / 0.50 | 5.27× |

- **Overall Real Shuttle Localization**: **`20/21` (`95.2%`) within 15 px**, mean error **`3.73 px`**, max error **`8.96 px`** (using `shuttle_step=1`, CPU `win_stride=7`, and kinematic-guided hysteresis recovery).
- **Court Calibration & Web Sync**: `0.000 m` reprojection error (`PASS`), `0` frame HUD sync lag (`PASS`), `5/5` (`100%`) automatic singles/doubles mode detection across the 5 full source videos.
- **Hitter Identity at Matched Contacts**: `1.00` (`100%`) on both held-out `real_test_01` and `real_test_02`.
- **Remaining Blocked Item**: `real_walk_test.mp4` (13.4 m straight baseline-to-baseline walk clip) has not been provided yet, so only the `walk_test` row remains `BLOCKED`.
- **Honest Error Analysis & Known Limitations**:
  - Low-angle club doubles (`real_dev_02`) suffers heavy player loss (`13.8%` coverage, `9` ID switches) because the near-left partner exits the frame border ~60% of the time and overlaps adjacent-court players.
  - BWF doubles front/back rotations (`real_dev_01`) trigger `7` ID switches under occlusion.
  - Shot contact timing still misses or shifts borderline hits by ~1–6 frames (for example, the `real_test_02` `Smash` at `f=118` was predicted with the right hitter and right `Smash` label at `f=112`, just 1 frame outside `±5f`). On `real_test_01`, the `f=134` `Smash` occurs inside a genuine mid-rally side-camera cut (`f=120..140`) and is cleanly skipped (`court_visible=False`).
  - CPU runtime is `4.25×–6.23×` realtime (within the `8.0×` CPU budget; run on GPU via `kaggle_badminton_studio.ipynb` to meet the `≤ 2.0×` target).
  - When speed or meter distance cannot be reliably measured, fields return `null` instead of guessing or applying arbitrary multipliers.

---

## Quickstart

### Option 1: Production Multi-Container Stack (1 Command)

```bash
cp .env.example .env
# Optional: place yolo11n-pose.pt and tracknetv3.pt in ./weights/
docker compose up --build
```

- Web App (Nginx): `http://localhost:3001`
- FastAPI Docs: `http://localhost:8000/docs`
- Healthcheck: `http://localhost:8000/api/health`
- MinIO Console: `http://localhost:9001`

### Option 2: Instant Mock UI Demo (No GPU or Weights Needed)

```bash
cd frontend
npm ci
MOCK=1 npm run dev
```

### Option 3: Local CLI AI Pipeline & Test Suite

```bash
# Install dependencies & portable FFmpeg
make setup        # Windows: .\make.bat setup
make weights      # Windows: .\make.bat weights

# Run lint, schema validation & tests
make lint         # Windows: .\make.bat lint
make test         # Windows: .\make.bat test

# Run benchmark on your own clip
python -m scripts.benchmark_pipeline --video path/to/match.mp4 --max-frames 240 --out-json out/bench.json
```

---

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | unset (SQLite) | PostgreSQL DSN for production (`postgresql://...`) |
| `REDIS_URL` | unset (in-process) | Redis URL enabling RQ worker queue and distributed rate limiting |
| `OBJECT_STORAGE_URL` | unset (local disk) | MinIO / S3 endpoint URL (`http://minio:9000`) |
| `OBJECT_STORAGE_BUCKET` | `smashlog` | S3 bucket for videos, match JSON, thumbnails, and PDFs |
| `AUTH_REQUIRED` | `false` | Require Bearer token / `X-API-Key` / HS256 JWT on mutating endpoints |
| `API_AUTH_TOKEN` | empty | Static API token checked with constant-time compare |
| `API_JWT_SECRET` | empty | Optional HS256 JWT secret (stdlib verification) |
| `RATE_LIMIT_ENABLED` | `true` | Toggle sliding-window rate limiting (`429 Retry-After`) |
| `RATE_LIMIT_UPLOAD_PER_HOUR` | `20` | Upload requests allowed per IP per hour |
| `RATE_LIMIT_PROCESS_PER_HOUR` | `20` | AI job submissions allowed per IP per hour |
| `RATE_LIMIT_EXPORT_PER_HOUR` | `30` | PDF / HUD video exports allowed per IP per hour |

---

## Key REST Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Readiness probe checking DB, Redis/RQ, and Object Storage |
| `GET` | `/api/system-status` | Active backends (`sqlite`/`postgres`, `local`/`s3`, `in-process`/`redis-rq`) and queue depth |
| `POST` | `/api/upload-video` | Streamed video upload with `ffprobe` validation (300 MB / 900s) and player probe |
| `POST` | `/api/upload-chunk` / `/api/upload-complete` | Chunked 8 MB upload flow for large recordings |
| `POST` | `/api/process` / `GET /api/process-status` | Enqueue AI pipeline job on RQ worker and poll live progress + result |
| `POST` | `/api/jobs` / `GET /api/jobs/{id}` | Direct multipart job submission, cancel, retry, and match retrieval |
| `GET/POST` | `/api/sessions` | Multi-session library CRUD with non-destructive manual overrides |
| `GET` | `/api/sessions/compare?ids=...` | Side-by-side comparison across sessions with metric deltas |
| `POST` | `/api/sessions/{id}/report/pdf` | Generate printable A4 PDF summary report |
| `POST` | `/api/sessions/{id}/export/video` | Render MP4 with baked-in Game AR HUD |

---

## License

MIT License (see repository guidelines in [AGENTS.md](AGENTS.md) and architecture notes in [docs/STATUS.md](docs/STATUS.md)).
