# Project Brief: CourtSense AI — Multi-Camera Basketball Shooting Analytics Platform

## 1. Project Overview & Goal
We are evolving our existing repository (`gugusiow/court-sense-ai-3d-mesh`) from its current M1 synthetic/mock offline pipeline into **CourtSense AI**, a privacy-first, multi-camera computer-vision and analytics platform for analyzing an individual basketball player’s shooting mechanics.

The end-to-end user experience is:
1. Capture a player’s basketball shot from multiple synchronized camera angles (general N-camera multiview, N >= 2).
2. **Anonymize in memory** by detecting and Gaussian-blurring the player’s face immediately after capture, before any downstream analysis, mesh reconstruction, or remote GPU transfer.
3. Reconstruct a single, temporally consistent 3D human body mesh and joint trajectory sequence combining evidence across all calibrated views (using SAM 3D Body / Momentum Human Rig (MHR)).
4. Track the basketball in 3D to estimate release point, release speed, release angle, and trajectory/arc metrics.
5. Compare the player’s reconstructed shooting mechanics against a context-matched reference library (e.g., coach-validated or pro-style references, plus the player’s own shot-to-shot consistency) to produce transparent, criterion-level grading.
6. Pass structured biomechanical findings (not raw meshes) to an AI coaching layer that generates actionable feedback tied to specific replay timestamps.
7. Wrap everything in our FastAPI `backend/` and Node `frontend/` application layer with an interactive 3D replay (fixed-angle, freeze-and-rotate, and virtual camera-orbit views), metrics dashboards, and coaching feedback.

---

## 2. Existing Repository Context (M1 Baseline)
The repo already contains a clean modular structure that we must build on rather than rewrite:
- `src/courtsense/`: `capture/`, `synchronization/`, `reconstruction/`, `quality/`, `features/`, `policy/`, `persistence/`, `dataset/`, `pipeline/`, `domain/`, `cli.py`, `errors.py`.
- `backend/`: FastAPI backend (`uvicorn main:app --reload`).
- `frontend/`: Node/React frontend (`http://localhost:3000`).
- `config/`, `data/`, `docs/`, `tests/`.
- Existing consent/retention modes (`--retention none | history | training`) and `pytest` suite must remain intact.

---

## 3. Core Technical Problems to Solve

### A. Privacy-First In-Memory Face Anonymization (Mandatory Pre-Processing Gate)
- **Requirement**: Blur the player’s face **before** any pose estimation, synchronization, 3D mesh reconstruction, or transmission to the university NVIDIA GPU server.
- **Implementation**:
  - Add a privacy/anonymization module (e.g., `src/courtsense/privacy/anonymizer.py` or under `src/courtsense/policy/`) enforced in `pipeline/` immediately after `capture/`.
  - Use a fast, multi-angle face detector (e.g., OpenCV YuNet or RetinaFace) and apply a **Gaussian blur** inside the face region (avoid solid black boxes so the head contour stays natural for segmentation/pose models).
  - Include a **tracking/interpolation fallback** across frames (or padded head-keypoint fallback) so profile/tilted-head frames do not slip through unblurred.
  - Ensure downstream `synchronization/` and `quality/` modules do not depend on facial landmarks (nose/eyes/ears) and do not reject frames due to low facial-keypoint confidence.
  - Keep raw unblurred frames strictly in-memory and never persist them to disk.

### B. Multi-Camera Capture, Calibration & Temporal Synchronization
- **Context**: Multiple camera devices (N >= 2) record the same shot; currently a primary device triggers secondary devices via an API request over a Cloudflare Tunnel. Audio sync is unreliable on noisy basketball courts.
- **Requirements**:
  - Add multi-camera calibration support (`config/calibration.json` via OpenCV checkerboard or ChArUco calibration: per-camera intrinsics `K`, distortion `D`, and extrinsics `R`, `t` into a shared reference camera or court-world frame for all N cameras).
  - Add a real multi-view video adapter in `src/courtsense/capture/` (supporting N >= 2 camera streams) alongside the existing synthetic adapter.
  - Upgrade `src/courtsense/synchronization/` to perform coarse timestamp grouping + multi-view visual/motion alignment (2D keypoint-velocity cross-correlation against a designated reference camera, inspired by OpenCap’s `utilsSync.py`, with a quick hand-raise sync cue) and output per-camera and overall sync confidence scores.

### C. Multiview 3D Human Mesh Reconstruction
- **Problem**: SAM 3D Body is a single-image model (outputting MHR parameters, vertices, and joints). Running it independently on N views gives N separate hypotheses.
- **Requirements**:
  - Replace `mock_synthetic` in `src/courtsense/reconstruction/` via a clean adapter interface.
  - **Step 1**: Single-view SAM 3D Body baseline with source-camera reprojection overlays to verify coordinate conventions.
  - **Step 2**: Calibrated multi-view fusion—triangulate reliable 2D joints across all visible calibrated views (N >= 2) for initialization, then fit **one shared MHR body model** across all views (constant body shape $\beta$ per shot, per-frame pose $\theta_t$ and root transform $R_t, T_t$, optimized against multi-view 2D joint reprojection, silhouette consistency, and temporal smoothness).
  - Output versioned, frame-consistent mesh sequences (`vertices [T, V, 3]`, shared `faces [F, 3]`, `joints [T, J, 3]`, timestamps, reprojection errors, and quality flags).

### D. 3D Basketball Tracking & Flight Metrics
- Add a separate `src/courtsense/ball/` module: per-view 2D ball detection → synchronized cross-view association → calibrated 3D triangulation → robust trajectory fitting.
- Combine ball and hand/wrist trajectories to estimate the release event (with uncertainty), release height/position, release speed, release angle, and visible trajectory arc.

### E. Reference Comparison, Grading & Grounded AI Coaching
- Upgrade `src/courtsense/features/` to compute real shot phases (load → lift → release → follow-through) and kinematic features (elbow/wrist/knee angles, forearm alignment, timing).
- Compare normalized movement features against a context-matched reference library (and the player’s own previous attempts) for transparent, criterion-level scoring with confidence flags.
- Feed structured JSON findings (measurements, reference deltas, confidence/occlusion limitations, replay timestamps) into an AI coaching layer—never raw mesh coordinates.

### F. Visualization & Optional Novel-View Synthesis
- **MVP**: Interactive 3D mesh + skeleton + ball trajectory viewer in `frontend/`, plus virtual-camera rendering (fixed-angle replay, freeze-and-rotate, and smooth camera-orbit video).
- **Post-MVP Extension**: Geometry-conditioned novel-view synthesis (e.g., Diffuman4D) strictly for visual realism—never as measurement evidence.

---

## 4. Infrastructure, Compute & Privacy Modes
- **Execution Model**: Session-based batch pipeline first (record → anonymize → sync → reconstruct → analyze). No Kafka or distributed streaming.
- **Configurable Privacy Boundary**: Support both local-only processing and institutional NVIDIA GPU server processing, with the mandatory in-memory face-blurring gate running **before** frames leave the capture/local boundary. Honor `none`, `history`, and `training` retention policies in `persistence/` and `dataset/`.

---

## 5. Instructions for You (the Agent)
1. **Plan first, do not write code yet**: Inspect `src/courtsense/`, `backend/`, `frontend/`, and `tests/`.
2. **Preserve M1**: Keep existing tests and consent/retention policies passing while evolving to M2.
3. **Propose a concrete M2 implementation plan** covering:
   - The in-memory face-anonymization gate (`privacy/` or `policy/`) and its pipeline enforcement + tests.
   - OpenCV multi-camera calibration config (N >= 2) and real multi-view video adapter in `capture/`.
   - Multi-view motion-based synchronization in `synchronization/`.
   - The `reconstruction/` adapter interface for single-view SAM 3D Body first, then multi-view (N >= 2) shared-MHR fitting.
4. **Flag assumptions** around face-detector dependencies, calibration formats, SAM 3D Body / MHR outputs, and GPU memory limits before implementing.