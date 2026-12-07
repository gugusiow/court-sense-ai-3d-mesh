# Spec: Novel View Synthesis & Capture-to-Cloud Pipeline — V1

**Status**: Proposed (Draft for Review)  
**Date**: 2026-12-07  
**Intent Source**: [`docs/intent/novel-view-synthesis.md`](../docs/intent/novel-view-synthesis.md)  
**Baseline Branch**: `test` (CourtSense AI M2 multi-view pipeline)

---

## Assumptions Surfaced Before Build

1. **Existing 3D mesh model stays canonical**: Multi-view 3D body reconstruction uses the repo's existing Meta **SAM 3D Body / Momentum Human Rig (MHR)** (`model/assets/mhr_model.pt`, 18,439 vertices) and `BallTrajectory3D`. NVS never replaces MHR or acts as biomechanical measurement evidence.
2. **University cloud GPU capacity**: The university cloud server provides at least one Linux NVIDIA GPU with **>= 24 GB VRAM** (e.g., RTX 4090, L40S, A100, or H100) and Python 3.11/3.12 + CUDA 12.x support.
3. **Network topology**: The Jetson capture hub and FastAPI backend can reach each other over LAN or **Cloudflare Tunnel** (`cloudflared`), and the university cloud GPU worker can either pull jobs over HTTPS from the backend or share an S3-compatible staging bucket (MinIO / Cloudflare R2) — no inbound open firewall port required on the university GPU node.
4. **Camera calibration is static per session**: The 3–4 side/rear phones or webcams remain fixed on tripods during a shooting session after running the existing OpenCV ChArUco calibration (`config/calibration.json`, `calibration-v1` schema).
5. **Privacy gate runs before any network hop**: In-memory face anonymization (`InMemoryFaceAnonymizer` / YuNet ONNX) executes on the Jetson hub (or local ingest boundary) *before* frames are written to staging or uploaded to the cloud GPU.

*Correct any of these assumptions before approving this spec.*

---

## 1. Objective

Add a **photorealistic, interactive 360° Novel View Synthesis (NVS)** layer and an end-to-end **Jetson-to-Cloud data pipeline** to CourtSense AI's single-player basketball shooting analysis workflow:

- **User value**: A player records a jump shot with 3–4 fixed side/rear cameras and can freely drag 360° around an isolated photorealistic view of themselves + the basketball at sampled moments (~every 0.5s from shot `load` to `release`), seeing uncaptured angles like the front view — while the existing bare MHR 3D mesh handles NBA pro comparisons and golf-swing-style biomechanics (velocity, release point, follow-through).
- **Hardware & engineering scope**: Incorporates an **NVIDIA Jetson** as the synchronized edge capture and face-anonymization hub, a staged SQLite + object-storage pipeline supporting async cloud GPU inference, and an interactive `<Splat />` 360° web viewer inside the existing React Three Fiber frontend.

---

## 2. System & Data Pipeline Architecture

### 2.1 End-to-End Architecture

```mermaid
flowchart TD
    subgraph Edge["Edge Layer - NVIDIA Jetson Capture Hub"]
        CAMS["3-4 Fixed Cameras (Side + Rear Phones or Webcams)"]
        TRIG["Jetson Sync Coordinator (NTP/HTTP Trigger + V4L2/GStreamer)"]
        ANON["In-Memory Face Anonymizer (YuNet ONNX + Feathered Blur)"]
        CAMS --> TRIG --> ANON
    end

    subgraph Control["Backend Control Plane - FastAPI + Staging"]
        INGEST["POST /api/capture/batches (Chunked / Multipart Upload)"]
        STG_DB[("SQLite Metadata + Staging Tables (capture_staging, nvs_jobs, nvs_keyframes)")]
        STG_BLOB[("Ephemeral Staging Storage (Local Disk / MinIO / Cloudflare R2)")]
        ART_BLOB[("Retained Artifact Store (SHA-256 Verified .splat, mesh JSON, .npz)")]
        INGEST --> STG_DB
        INGEST --> STG_BLOB
    end

    subgraph CloudGPU["University Cloud GPU Worker (Linux CUDA)"]
        POLL["Job Poller + Lease Manager (Idempotent Pull Worker)"]
        SYNC["Multi-View Sync + Calibration Undistortion"]
        MHR["Per-View SAM 3D Body MHR -> Calibrated World Transform + Procrustes Alignment + Shared MHR Fusion"]
        BALL["3D Basketball Tracking (BallTrajectory3D)"]
        SAM2["Foreground Isolation (YOLO + SAM 2.1 Player Mask minus Ball Mask)"]
        KF["Keyframe Sampler (~0.5s Intervals from Load to Release + Exact Release)"]
        NVS_DIFF["Sparse-to-Dense 360 View Synthesis (Diffuman4D demo_3d Mode)"]
        GSPLAT["Per-Keyframe 3DGS Fit (gsplat Initialized from Fused MHR Vertices)"]
        EXPORT["Export Compact .splat (~2-5 MB/keyframe) + Manifest JSON"]
        POLL --> SYNC
        SYNC --> MHR
        SYNC --> BALL
        SYNC --> SAM2
        MHR --> KF
        BALL --> KF
        SAM2 --> KF
        KF --> NVS_DIFF --> GSPLAT --> EXPORT
    end

    subgraph WebApp["Frontend - React Three Fiber App"]
        MESH_UI["MeshReplayViewer (Bare MHR Mesh vs NBA Pro + Metrics + Coaching)"]
        SPLAT_UI["NvsSplatViewer (Drei Splat + OrbitControls + 3D Ball Overlay + 0.5s Scrubber)"]
    end

    ANON -->|"HTTPS / Cloudflare Tunnel (Anonymized Only)"| INGEST
    STG_DB -->|"Claim Job (Lease)"| POLL
    STG_BLOB -->|"Fetch Staged Anonymized Clips"| POLL
    EXPORT -->|"Upload .splat + Manifest (Atomic Rename)"| ART_BLOB
    EXPORT -->|"Mark Completed + Purge Staged Raw Clips"| STG_DB
    MHR -->|"Biomechanics + Pro Comparison + Coaching"| ART_BLOB
    ART_BLOB --> MESH_UI
    ART_BLOB --> SPLAT_UI
```

### 2.2 Staging & Async Job Lifecycle (Idempotent State Machine)

```mermaid
stateDiagram-v2
    [*] --> staging : Jetson starts batch upload
    staging --> queued : All expected cameras uploaded + checksums valid
    staging --> expired : Upload timeout / incomplete TTL
    queued --> claimed : Cloud GPU worker acquires lease
    claimed --> processing_mhr : Sync + MHR mesh + Ball3D + Shot phases
    processing_mhr --> processing_nvs : Sample 4-6 keyframes + SAM 2.1 + Diffuman4D + gsplat
    processing_nvs --> completed : All .splat artifacts verified + retention applied
    claimed --> queued : Worker lease expired (crash recovery)
    processing_mhr --> failed : Unrecoverable calibration/sync error
    processing_nvs --> partial_completed : MHR + analytics succeeded, NVS failed (graceful degradation)
    completed --> purged : Staged videos deleted (immediate for retention=none or post-job)
    partial_completed --> purged : Staged videos deleted
    failed --> purged : Staged videos deleted after TTL
    expired --> purged : Cleanup sweep
```

### 2.3 Request-to-Render Sequence

```mermaid
sequenceDiagram
    participant J as Jetson Hub
    participant B as FastAPI Backend + SQLite
    participant S as Staging / Artifact Store
    participant W as Cloud GPU Worker
    participant U as React Frontend

    J->>J: Capture 3-4 cameras + YuNet face blur in RAM
    J->>B: POST /api/capture/batches (session, calibration, retention)
    loop Per Camera (1..N)
        J->>B: PUT /api/capture/batches/{id}/camera/{cam_id}
        B->>S: Write anonymized clip to staging/{batch_id}/{cam_id}.mp4
    end
    B->>B: All N cameras verified -> enqueue nvs_jobs row (202 Accepted)
    W->>B: POST /api/worker/jobs/claim (worker_id, lease_s=600)
    B-->>W: Job payload + signed/authenticated staging URLs
    W->>S: Download anonymized clips + calibration.json
    W->>W: Run MHR 3D mesh + Ball3D + Biomechanics + Phases
    W->>W: Sample ~0.5s keyframes (load..release) -> SAM 2.1 -> Diffuman4D -> gsplat
    W->>S: Atomic upload of keyframe .splat files + nvs_manifest.json + mesh.json
    W->>B: POST /api/worker/jobs/{job_id}/complete (checksums + metrics)
    B->>S: Purge staging/{batch_id}/* (enforce retention policy)
    U->>B: Poll GET /api/sessions/{session_id}/nvs
    B-->>U: Manifest (timestamps, .splat URLs, ball 3D positions)
    U->>S: Fetch .splat keyframes -> Interactive 360 OrbitControls
```

---

## 3. Recommended NVS Model & Technical Rationale

### 3.1 Why Prior/Conventional Models Do Not Fit CourtSense AI

| Model / Approach | Why It Fails Your Constraints |
|---|---|
| **Neural Body** (tested on `origin/nvs_test`) | Legacy Python 3.7 / PyTorch 1.4 stack; purely photometric NeRF cannot hallucinate an unobserved front view from side + rear cameras; renders slow offline images rather than interactive drag-to-orbit 3D. |
| **Plain 3DGS / 4DGS** (no diffusion prior) | Produces severe floaters, holes, or smeared pixels on the ~120°–180° unobserved front arc when only 3–4 side/rear views exist. |
| **SMPL-locked Gaussian Avatars** (GauHuman, GART, Animatable Gaussians, HumanSplat) | Require SMPL's 24-joint LBS skinning weights. Your repo uses Meta's **MHR** (`mhr_model.pt`), which cannot be cleanly mapped onto SMPL pose parameters (`sam-3d-body#68`), and single-view/LBS models struggle with held basketballs. |

### 3.2 Primary Recommendation: Two-Stage Keyframe NVS (`Diffuman4D` + MHR-Initialized `gsplat`)

Because you only need 360° synthesis at **4–6 discrete frozen timestamps** (~every 0.5s from `load` to `release`), we decouple the problem into per-keyframe **static 360° view generation + fast Gaussian fitting**:

1. **Foreground Segmentation (Player & Ball Separation)**:
   - **Ultralytics YOLO** (player + basketball detection) + **SAM 2.1** (`facebook/sam2.1-hiera-base-plus` or `large`) on the 3–4 anonymized camera views at each sampled timestamp `t_k`.
   - **Ball mask subtraction**: Subtract the dilated basketball mask from the player mask (preserving the key insight from `origin/nvs_test`) so the human diffusion/splat model never smears the basketball into the shooting hand or wrist.
2. **Stage A — Sparse-to-Dense 360° Multi-View Synthesis: `Diffuman4D` (`zju3dv/Diffuman4D`, ICCV 2025)**:
   - Run in **keyframe multi-view mode (`demo_3d` / per-timestamp ring)** across the 4–6 sampled timestamps (or grouped mini-sequence across those 4–6 frames for cross-timestamp appearance consistency).
   - **Inputs**: 3–4 calibrated anonymized foreground-masked RGB images + Plücker camera rays from `MultiCameraCalibration` + 2D projected skeleton cues derived directly from your **existing MHR 3D joints** (zero SMPL conversion needed).
   - **Output**: ~16–20 consistent synthesized RGB views on a 360° orbit around the player at each keyframe `t_k` (filling in the missing front and front-quarter views).
3. **Stage B — Fast Per-Keyframe 3D Gaussian Splatting: `gsplat` (Nerfstudio CUDA)**:
   - **Geometry anchor**: Initialize Gaussians directly on the **18,439 vertices of your reconstructed MHR 3D mesh** at timestamp `t_k`! Because the initial geometry is already metric-accurate in world space, 3DGS converges in ~1,500–2,500 iterations (**~10–20 seconds per keyframe** on an A100/RTX 4090) instead of needing COLMAP SfM from scratch.
   - **Loss weighting**: Weight the 3–4 real camera views higher (e.g., `1.0`) than the diffusion-synthesized virtual views (e.g., `0.4–0.6`) so real filmed angles stay razor-sharp while unseen front angles stay clean and coherent.
   - **Basketball compositing**: Rather than letting diffusion hallucinate an inconsistent orange blob, render the basketball in the exact metric 3D position from `BallTrajectory3D` as a clean textured 3D sphere inside the same Three.js world coordinate frame as the `<Splat />`!
   - **Export**: Prune low-opacity Gaussians and quantize each keyframe `.ply` into a compact **`.splat`** file (~2–5 MB each, ~15–25 MB total for a 5-keyframe shot).
   - **Estimated End-to-End Runtime (5 keyframes on 1x A100 / RTX 4090)**: ~1.5–3.5 minutes total.

### 3.3 Fallback Option (Swappable via `NovelViewSynthesizer` Protocol)

- **SEVA (Stable Virtual Camera)** (`stabilityai/stable-virtual-camera`) for Stage A camera-conditioned multi-view generation if Diffuman4D's environment/VRAM footprint proves too heavy on the university GPU, feeding into the exact same MHR-initialized `gsplat` Stage B.
- **Dev/CI Mock (`MockNovelViewSynthesizer`)**: Deterministic synthetic colored point-cloud `.splat` generated directly from the MHR mesh vertices (runs on CPU in < 1 second so the entire pipeline, staging DB, API, and Three.js `<Splat />` UI can be built and verified without a GPU!).

### 3.4 Non-Negotiable Measurement Boundary

> **NVS outputs are strictly a visual inspection layer.** All quantitative shot analytics (elbow angle, release height, ball velocity, release angle, NBA pro comparison grades, and coaching tips) MUST read exclusively from `ReconstructionSequence` (MHR 3D mesh) and `BallTrajectory3D`, never from NVS pixels or splats.

### 3.5 Multi-View 3D Mesh Alignment & Fusion (Procrustes / Umeyama — Not Blind ICP)

When running SAM 3D Body (`Sam3DBodySingleViewAdapter`) independently on each of the 3–4 calibrated cameras, each view outputs an MHR mesh with **identical 18,439-vertex topology** (vertex `i` in camera A is already the exact same anatomical point as vertex `i` in camera B). Because 1-to-1 correspondences are already known, standard iterative ICP is unnecessary and inferior to closed-form **Procrustes (Umeyama/Kabsch SVD)** alignment:

1. **Calibrated World Transform**: Map every camera's single-view MHR vertices and joints into the shared court world frame using `config/calibration.json` extrinsics (`X_world = R_c^T (X_cam - t_c)`).
2. **Closed-Form Weighted Procrustes Alignment (Umeyama SVD)**: Because single-view SAM 3D Body depth (`cam_t`) and scale can drift slightly per camera, align each non-reference view's mesh to the calibrated triangulated 3D joints (or highest-confidence reference view) by solving the closed-form similarity transform `(s, R, t)` via weighted SVD over known joint/vertex correspondences (`< 1 ms`, globally optimal, zero ICP local minima).
3. **Outlier-Guarded Fusion + Shared MHR Warm-Start**:
   - Compute per-view vertex RMS discrepancy against the reference anchor; views exceeding the outlier threshold (default `0.08 m` RMS) are downweighted or rejected so an occluded rear view never corrupts a clearly visible shooting arm.
   - Pass the aligned multi-view poses as the **warm start** into `MultiViewMHRAdapter` (`src/courtsense/reconstruction/multiview_mhr.py`) to enforce constant limb lengths, temporal smoothing, and multi-view 2D reprojection consistency — producing the canonical `ReconstructionSequence` used both for NBA pro comparison (also aligned via Procrustes on pelvis/yaw/height) and as the 18,439-vertex geometric anchor for Stage B `gsplat`.
4. **Why not rigid/non-rigid ICP**: Rigid ICP ignores known correspondences and still cannot fix non-rigid joint-angle disagreement between cameras; Non-Rigid ICP for clothing/surface detail is unnecessary because Diffuman4D + `gsplat` already captures photorealistic appearance in the NVS layer.

---

## 4. Data Pipeline, Staging Tables & Storage Design

### 4.1 Do You Need a Staging Table?

**Yes — lightweight SQLite staging/job tables + an ephemeral blob staging folder (not Kafka, Spark, or a data warehouse).**

Why staging tables are necessary here:
1. **Asynchronous multi-camera ingest**: 3–4 camera videos uploaded from the Jetson finish at slightly different times or may partially fail; `capture_staging` guarantees we only enqueue GPU work when all expected calibrated cameras pass integrity checks.
2. **Crash-recoverable cloud GPU jobs**: NVS takes minutes on a university GPU server that may preempt or restart. `nvs_jobs` provides atomic lease-based job claiming (`lease_expires_at`), progress reporting (`stage`, `progress_pct`), and safe idempotent retries.
3. **Consent & privacy lifecycle (`none` / `history` / `training`)**: Separating `staging/` (ephemeral anonymized clips, always purged after job completion or 24h TTL) from `artifacts/` (SHA-256 verified derived results controlled by consent) makes deletion deterministic and auditable.

### 4.2 Database Schema Extensions (SQLite WAL Mode)

Unify/extend `MetadataStore` (`src/courtsense/persistence/database.py`) and `backend/db.py` with three tables:

```sql
-- 1. Staging table for incoming multi-camera batches from Jetson or web upload
CREATE TABLE IF NOT EXISTS capture_staging (
    batch_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    device_id TEXT NOT NULL,              -- e.g. 'jetson-court-01' or 'web-upload'
    retention TEXT NOT NULL,              -- 'none' | 'history' | 'training'
    expected_cameras INTEGER NOT NULL,
    received_cameras_json TEXT NOT NULL,  -- JSON map: {cam_id: {path, sha256, anonymized: true}}
    calibration_path TEXT NOT NULL,
    status TEXT NOT NULL,                 -- 'staging' | 'ready' | 'expired' | 'purged'
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL              -- Hard TTL (default +24h) for automatic purge
);

-- 2. Idempotent async job queue for the university cloud GPU worker
CREATE TABLE IF NOT EXISTS nvs_jobs (
    job_id TEXT PRIMARY KEY,
    batch_id TEXT NOT NULL REFERENCES capture_staging(batch_id),
    session_id TEXT NOT NULL,
    nvs_backend TEXT NOT NULL,            -- 'diffuman4d_gsplat' | 'seva_gsplat' | 'mock_splat'
    status TEXT NOT NULL,                 -- 'queued' | 'claimed' | 'processing_mhr' | 'processing_nvs'
                                          -- | 'completed' | 'partial_completed' | 'failed'
    stage_detail TEXT,
    progress_pct INTEGER NOT NULL DEFAULT 0,
    worker_id TEXT,
    lease_expires_at TEXT,                -- Stale lease allows another worker to reclaim safely
    attempt_count INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 3,
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- 3. Derived NVS keyframe manifest index (one row per ~0.5s synthesized snapshot)
CREATE TABLE IF NOT EXISTS nvs_keyframes (
    keyframe_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    frame_index INTEGER NOT NULL,
    timestamp_ns INTEGER NOT NULL,
    shot_phase TEXT NOT NULL,             -- 'load' | 'lift' | 'release' | 'follow_through'
    splat_artifact_id TEXT NOT NULL,      -- Links to artifacts table (SHA-256 verified .splat)
    ball_position_json TEXT,              -- [x, y, z] in world meters from BallTrajectory3D
    gaussian_count INTEGER NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
```

### 4.3 Storage Layout & Retention Policy Matrix

| Storage Zone | Location (Dev / FYP Prod) | What Lives Here | Lifecycle |
|---|---|---|---|
| **Jetson RAM** | In-memory NumPy frames only | Raw unblurred camera frames | Never written to disk; blurred immediately via YuNet before upload. |
| **Staging Blob Store** | `data/staging/{batch_id}/` (or MinIO / Cloudflare R2 bucket `courtsense-staging`) | Anonymized multi-camera `.mp4` clips + `calibration.json` | **Always purged** immediately upon job completion/failure (or 24h TTL sweep). |
| **Derived Artifact Store** | `data/artifacts/{session_id}/nvs/` (or R2 bucket `courtsense-artifacts`) | `manifest.json`, `kf_{idx:04d}.splat`, `mesh.json`, `.npz`, `.parquet` | Controlled by user retention mode (table below). |

| Retention Mode | Staged Anonymized Clips | Derived `.splat` + Mesh + Metrics | Training Export Eligible |
|---|---|---|---|
| `none` | Purged immediately after job finishes | Ephemeral in-memory / temp TTL (auto-deleted on session close or 1h TTL); zero permanent DB artifact rows | No |
| `history` | Purged immediately after job finishes | Persisted in `artifacts/` with SHA-256 checksums; deletable via `withdraw_session` | No |
| `training` | Purged immediately after job finishes | Persisted in `artifacts/`; structured features/meshes eligible for Parquet splits (never raw video) | Derived features/meshes only |

---

## 5. Tech Stack

| Layer | Technology | Version / Notes |
|---|---|---|
| **Edge Capture Hub** | NVIDIA Jetson (JetPack 6 / Ubuntu 22.04), Python 3.11, OpenCV + GStreamer/V4L2, OpenCV YuNet ONNX, `httpx`, `cloudflared` (Cloudflare Tunnel) | Sync trigger + mandatory in-memory face anonymization + resumable HTTPS upload |
| **Backend & Staging** | FastAPI `>=0.109`, Uvicorn `>=0.27`, Pydantic v2, SQLite (WAL mode) via unified `MetadataStore`, optional S3 client (`boto3`) for MinIO / Cloudflare R2 | Async job state machine (`nvs_jobs`), staging TTL janitor, range-enabled `.splat` streaming |
| **Cloud GPU Worker** | Linux CUDA 12.x, Python 3.11/3.12, PyTorch `>=2.2`, existing `sam-3d-body` + `mhr_model.pt`, `ultralytics` (YOLO), `sam2` (SAM 2.1), `Diffuman4D` (`zju3dv/Diffuman4D`) + `gsplat` (Nerfstudio) | Runs in an isolated conda/Docker env on university cloud GPU; communicates strictly via Backend HTTP API + Artifact Store |
| **Frontend 360° Viewer** | React `19.3`, `@react-three/fiber ^9.8.2`, `@react-three/drei ^10.7.9` (`<Splat />`, `<OrbitControls />`), `three` | Reuses existing R3F stack; adds `NvsSplatViewer.js` paired with existing `MeshReplayViewer.js` |
| **Testing & QA** | `pytest >=8.0`, `httpx >=0.27`, React Testing Library (`@testing-library/react`) | CPU-runnable mock NVS backend + privacy/idempotency/contract tests |

---

## 6. Commands

```powershell
# Backend + core library install (local dev / Windows PowerShell)
.\.venv\Scripts\python.exe -m pip install -e ".[dev,cv,api]"

# Run unit & integration tests (core + staging + mock NVS)
.\.venv\Scripts\python.exe -m pytest -v

# Start FastAPI backend (port 8000)
cd backend; ..\.venv\Scripts\python.exe -m uvicorn main:app --reload --host 127.0.0.1 --port 8000

# Frontend install, test, build, and dev server (port 3000)
cd frontend; npm install
cd frontend; npm test -- --watchAll=false
cd frontend; npm run build
cd frontend; npm start
```

```bash
# Cloud GPU Worker (Linux university GPU server — separate NVS conda env)
conda create -n courtsense-nvs python=3.12 -y && conda activate courtsense-nvs
pip install -e ".[cv,ml]" gsplat sam2 ultralytics httpx
# Follow zju3dv/Diffuman4D install inside worker/nvs_env/
python -m courtsense.worker.gpu_worker --api-url https://<backend-or-tunnel> --backend diffuman4d_gsplat

# Jetson Capture Hub (Linux JetPack)
python -m courtsense.edge.jetson_hub --calibration config/calibration.json --api-url https://<backend-or-tunnel> --retention history
```

---

## 7. Project Structure

Extending the existing repository cleanly without disturbing M1/M2 modules:

```text
court-sense-ai-3d-mesh/
├── spec/
│   └── SPEC-novel-view-synthesis.md     # This specification
├── docs/intent/
│   └── novel-view-synthesis.md          # Confirmed statement of intent
├── src/courtsense/
│   ├── domain/models.py                 # + NvsKeyframe, NvsResult, NvsJobRecord, CaptureBatch
│   ├── reconstruction/
│   │   ├── multiview_mhr.py             # Existing shared-MHR optimizer (warm-started by Procrustes)
│   │   └── procrustes.py                # NEW: Closed-form Umeyama/Kabsch alignment & outlier-guarded fusion
│   ├── nvs/                             # NEW: Core NVS domain & adapters
│   │   ├── __init__.py
│   │   ├── protocols.py                 # NovelViewSynthesizer & ForegroundSegmenter protocols
│   │   ├── keyframes.py                 # Pure function: ~0.5s + release keyframe selection
│   │   ├── segmentation.py              # YOLO + SAM 2.1 player-minus-ball mask adapter
│   │   ├── diffuman4d.py                # Diffuman4D demo_3d + MHR-init gsplat adapter
│   │   ├── splat_export.py              # .ply -> quantized web .splat converter + validator
│   │   └── mock.py                      # CPU MockNovelViewSynthesizer (MHR vertices -> .splat)
│   ├── persistence/
│   │   ├── database.py                  # + capture_staging, nvs_jobs, nvs_keyframes tables
│   │   └── staging.py                   # NEW: Atomic staging store + TTL/post-job purge janitor
│   ├── edge/                            # NEW: Jetson capture & anonymization hub CLI/service
│   │   ├── __init__.py
│   │   └── jetson_hub.py                # Multi-cam trigger, YuNet RAM blur, chunked upload
│   └── worker/                          # NEW: Cloud GPU pull-worker loop
│       ├── __init__.py
│       └── gpu_worker.py                # Lease claim, heartbeat, MHR + NVS execution, atomic commit
├── backend/
│   ├── main.py                          # + /api/capture/batches, /api/worker/jobs/*, /api/sessions/{id}/nvs*
│   └── db.py                            # Unified with MetadataStore staging/job schema
├── frontend/src/components/
│   ├── MeshReplayViewer.js              # Existing bare MHR mesh + pro comparison viewer
│   └── NvsSplatViewer.js                # NEW: Drei <Splat /> + 3D ball + 0.5s keyframe scrubber
└── tests/
    ├── test_procrustes_fusion.py        # Umeyama/Kabsch SVD alignment, RMS outlier rejection, warm-start
    ├── test_nvs_keyframes.py            # Pure keyframe sampling & release-pinning tests
    ├── test_nvs_staging_jobs.py         # Staging completeness, lease expiry, idempotency, TTL purge
    ├── test_nvs_mock_pipeline.py        # End-to-end mock NVS + privacy gate + retention tests
    └── test_nvs_api.py                  # FastAPI capture/worker/nvs endpoints
```

---

## 8. Code Style & Key Contracts

Follow existing `src/courtsense/` conventions: Python 3.11+ `from __future__ import annotations`, frozen `@dataclass` domain records, `Protocol` interfaces, pure functions for business logic, and boundary validation at API/edge/worker edges.

### 8.1 Core NVS Contract (`src/courtsense/nvs/protocols.py` & `keyframes.py`)

```python
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from courtsense.domain.models import (
    BallTrajectory3D,
    MultiCameraCalibration,
    MultiViewFrameGroup,
    ReconstructionSequence,
    ShotPhaseSegment,
)


@dataclass(frozen=True)
class NvsKeyframeSpec:
    frame_index: int
    timestamp_ns: int
    shot_phase: str


@dataclass(frozen=True)
class NvsKeyframeArtifact:
    spec: NvsKeyframeSpec
    splat_path: Path
    gaussian_count: int
    file_size_bytes: int
    ball_position_world: tuple[float, float, float] | None


class NovelViewSynthesizer(Protocol):
    backend_name: str

    def synthesize_keyframes(
        self,
        groups: Sequence[MultiViewFrameGroup],
        calibration: MultiCameraCalibration,
        sequence: ReconstructionSequence,
        ball: BallTrajectory3D | None,
        keyframes: Sequence[NvsKeyframeSpec],
        output_dir: Path,
    ) -> tuple[NvsKeyframeArtifact, ...]:
        """Generate one .splat artifact per sampled keyframe from anonymized frames + MHR mesh."""
```

### 8.2 Multi-View Procrustes Alignment Contract (`src/courtsense/reconstruction/procrustes.py`)

```python
@dataclass(frozen=True)
class SimilarityTransform:
    scale: float
    rotation: np.ndarray     # shape [3, 3], det(R) == +1
    translation: np.ndarray  # shape [3]
    rms_error_m: float


def fit_weighted_procrustes(
    source_points: np.ndarray,
    target_points: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    allow_scale: bool = True,
) -> SimilarityTransform:
    """Closed-form Umeyama/Kabsch SVD alignment over known 1-to-1 3D correspondences."""


def align_and_fuse_world_meshes(
    per_view_vertices: dict[str, np.ndarray],
    per_view_confidences: dict[str, float],
    reference_camera_id: str,
    *,
    max_rms_m: float = 0.08,
) -> tuple[np.ndarray, dict[str, SimilarityTransform], tuple[str, ...]]:
    """Align per-camera world MHR meshes via Procrustes and return fused vertices + rejected views."""
```

### 8.3 Frontend Viewer Pattern (`frontend/src/components/NvsSplatViewer.js`)

```jsx
import { Suspense } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls, Splat } from "@react-three/drei";

export function NvsSplatViewer({ activeKeyframe }) {
  return (
    <Canvas camera={{ position: [0, 1.3, 3.0], fov: 42 }}>
      <color attach="background" args={["#0f172a"]} />
      <Suspense fallback={null}>
        {activeKeyframe?.splat_url && <Splat src={activeKeyframe.splat_url} />}
        {activeKeyframe?.ball_position_world && (
          <mesh position={activeKeyframe.ball_position_world}>
            <sphereGeometry args={[0.12, 24, 24]} />
            <meshStandardMaterial color="#f97316" roughness={0.65} />
          </mesh>
        )}
      </Suspense>
      <OrbitControls enablePan={false} minDistance={1.2} maxDistance={6.0} />
    </Canvas>
  );
}
```

---

## 9. Testing Strategy

- **Unit tests (`pytest`)**:
  - `test_procrustes_fusion.py`: Verify `fit_weighted_procrustes()` recovers exact known `(s, R, t)` with `det(R) == +1` (no reflection), rejects corrupted views with RMS `> 0.08 m`, and preserves clean limb geometry when an occluded view disagrees.
  - `test_nvs_keyframes.py`: Verify `select_nvs_keyframes()` picks timestamps spaced ~0.5s apart from `load` to `release`, caps at `max_keyframes` (default 6), always includes exact `release`, and handles short (<0.5s) or missing-phase shots cleanly.
  - `test_splat_export.py`: Verify binary `.splat` serialization (32 bytes/Gaussian: `float32[3]` pos, `float32[3]` scale, `uint8[4]` RGBA, `uint8[4]` quaternion) and SHA-256 checksum stability.
- **Staging & Idempotency tests (`pytest`)**:
  - `test_nvs_staging_jobs.py`: Verify duplicate camera uploads are idempotent, incomplete batches do not enqueue jobs, crashed worker leases expire and are cleanly reclaimed, and staging videos are always purged post-job or past TTL.
- **Privacy & Retention Boundary tests (`pytest`)**:
  - Assert `PrivacyViolationError` is raised if any un-anonymized frame attempts to enter staging or remote worker transfer (`assert_safe_for_remote_transfer`).
  - Assert `retention=none` leaves zero persistent files or DB artifact rows after session cleanup; `history`/`training` persist only derived `.splat` + manifest artifacts.
- **Graceful Degradation test (`pytest`)**:
  - If the NVS stage fails (e.g., GPU OOM), the job transitions to `partial_completed` so the player still receives their MHR 3D mesh, NBA pro comparison, metrics, and coaching tips.
- **Frontend & Real-GPU Verification**:
  - Jest/RTL unit tests for keyframe timeline switching and empty/partial-error UI states.
  - Manual GPU validation checkpoint on 1 real 3–4 camera basketball clip: visually inspect front, left, right, and rear 360° orbit views across all ~0.5s keyframes in the browser at >= 30 FPS.

---

## 10. Boundaries

- **Always**:
  - Run `InMemoryFaceAnonymizer` + `assert_safe_for_remote_transfer` on the Jetson/local boundary before any frame touches staging or the network.
  - Keep NVS strictly visual; compute all biomechanics, ball metrics, pro comparisons, and coaching solely from MHR 3D mesh + `BallTrajectory3D`.
  - Write staged files and `.splat` outputs atomically (temp file → rename) with SHA-256 verification.
  - Keep all existing M1/M2 `pytest` tests passing alongside new NVS tests.
- **Ask first**:
  - Changing the `calibration-v1` schema or existing MHR mesh export JSON contract consumed by `MeshReplayViewer.js`.
  - Adding cloud infrastructure costs (e.g., paid Cloudflare R2 / managed DB) vs using self-hosted MinIO / local backend disk.
  - Switching the primary NVS model away from Diffuman4D + `gsplat` (e.g., to SEVA or a commercial API).
  - Modifying the Jetson OS/hardware camera driver setup beyond Python/GStreamer scripts.
- **Never**:
  - Store or transmit unblurred raw video frames to disk, staging storage, or the university cloud GPU.
  - Commit model checkpoints (`.ckpt`, `.pt`, `.safetensors`, `.onnx`) or large `.splat`/`.ply` test captures to Git.
  - Block MHR 3D mesh + biomechanical analysis on NVS failure (NVS must fail independently).
  - Run Diffuman4D or 3DGS inference on the Jetson device.

---

## 11. Success Criteria

1. **Multi-camera Jetson ingest**: 3–4 synchronized side/rear camera streams are captured, face-anonymized in RAM on Jetson, uploaded to `capture_staging`, and automatically enqueued into `nvs_jobs` only when all expected cameras pass SHA-256 checks.
2. **Multi-view MHR alignment & fusion**: Per-camera world-space MHR meshes align via closed-form Umeyama/Kabsch Procrustes (`rms_error_m <= 0.08 m` for valid views, automatic rejection of outlier views) and warm-start `MultiViewMHRAdapter` without arm/wrist distortion.
3. **Keyframe selection**: Given any jump shot from `load` to `release`, the pipeline deterministically selects 4–6 keyframes (~0.5s spacing, always including `release`) without exceeding the compute budget.
4. **360° photorealistic NVS output**: On a 3–4 camera real basketball clip processed on the university cloud GPU, Diffuman4D + MHR-initialized `gsplat` produces isolated player `.splat` files (each `<= 10 MB`) with legible shooting posture/arms/release across all 360° including the uncaptured front angle, completing in `<= 5 minutes` per shot.
5. **Interactive web playback**: `NvsSplatViewer` renders each `.splat` keyframe with the composited 3D basketball in the existing React Three Fiber app, allowing smooth free-drag 360° orbiting (`>= 30 FPS` on a laptop browser) and instant stepping across keyframes synced to the shot timeline.
6. **Privacy & cleanup guarantee**: Zero unblurred frames are ever persisted or sent over the network; 100% of staged anonymized clips are purged after job completion or TTL expiry; `retention=none` leaves zero permanent artifacts.
7. **Non-regression & fault tolerance**: All existing M1/M2 tests pass; if NVS fails, MHR mesh + NBA pro comparison + shot metrics + coaching still complete (`partial_completed`).

---

## 12. Out of Scope (Deferred — V2 Backlog)

- **Full-framerate (30/60 FPS) 4DGS video playback**: Deferred because per-frame 4D diffusion + dynamic splat streaming exceeds FYP GPU latency and browser payload budgets (~0.5s keyframes deliver the core form-inspection value).
- **Real-time / on-court NVS inference on Jetson**: Deferred; Jetson hardware cannot run diffusion + 3DGS within real-time budgets.
- **Full gym/court background reconstruction**: Deferred; adds massive sparse-view noise and privacy risk (bystanders).
- **Multi-player or live-game 5v5 footage**: Deferred; pipeline assumes single-player isolated shooting sessions (golf-swing model).
- **Photorealistic NVS of NBA pro players**: Deferred; pro comparisons intentionally remain on the bare MHR 3D mesh for clean structural comparison.
- **Multi-node distributed worker orchestration (Kafka / Kubernetes / Celery cluster)**: Deferred; SQLite WAL lease queue + single/few pull workers on the university GPU server covers FYP scale.

---

## 13. Open Questions

1. **University GPU Specs & Access**: What exact GPU model/VRAM (e.g., RTX 4090 24GB, A100 40/80GB) and access method (SSH + Docker/Conda, SLURM job queue, or always-on VM) does your university cloud server provide?
2. **Jetson Model & Camera Transport**: Which Jetson board are you using (e.g., Orin Nano, Orin NX, Xavier NX), and will the 3–4 cameras be **USB webcams plugged directly into the Jetson** or **phones streaming/uploading over Wi-Fi** to the Jetson?
3. **Staging Binary Storage**: Should staged anonymized videos and `.splat` artifacts live on **the FastAPI backend's local filesystem** (simplest over Cloudflare Tunnel) or in an **S3-compatible bucket** (Cloudflare R2 / MinIO)?
4. **Build Order Confirmation**: Should Phase 2 planning start with **Vertical Slice 1 (CPU Mock NVS + SQLite staging/job pipeline + React `<Splat />` UI)** first so the entire pipeline works end-to-end on laptops immediately, followed by **Slice 2 (University GPU Diffuman4D + `gsplat` worker)** and **Slice 3 (Jetson capture hub)**?
