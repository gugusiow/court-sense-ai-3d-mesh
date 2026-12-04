# CourtSense AI M2 status and roadmap

This document records the M2 implementation on branch `test`, explains the role of the pretrained Momentum Human Rig model file, and lists remaining work for real court deployment.

## Implemented modules

All M1 tests and consent modes (`none`, `history`, and `training`) remain intact. Regenerate test counts with `.venv\Scripts\python.exe -m pytest -v` (58 tests passed at commit `bbf18b6`).

### Core library (`src/courtsense/`)

- **Domain models and errors**: `src/courtsense/domain/models.py`, `src/courtsense/domain/__init__.py`, and `src/courtsense/errors.py` define typed M2 data contracts (`MultiCameraCalibration`, `AnonymizationReport`, `MultiViewFrameGroup`, `MultiViewSynchronizationResult`, `BallTrajectory3D`, `ShotPhaseSegment`, `CriterionGrade`, `ComparisonReport`, `CoachingTip`, `CoachingReport`, and `ComputeBoundary`) and error classes (`PrivacyViolationError`, `CalibrationError`, `SynchronizationError`, `ReconstructionError`).
- **Privacy gate**: `src/courtsense/privacy/anonymizer.py` blurs faces in memory with a feathered elliptical Gaussian blur before downstream processing or remote transfer. It supports `YuNetFaceDetector`, `HaarCascadeFaceDetector`, `CompositeFaceDetector`, bounding-box interpolation across missed frames (up to 15 frames), head-keypoint fallback boxes, and boundary guards (`ensure_anonymized`, `assert_safe_for_remote_transfer`).
- **Calibration and multi-view capture**: `src/courtsense/capture/calibration.py` validates `calibration-v1` JSON rigs (`config/calibration.example.json`), wraps OpenCV checkerboard and ChArUco intrinsics calibration, chains pairwise stereo extrinsics into a shared reference frame, and provides projection, weighted multi-view DLT triangulation, and symmetric epipolar distance. `src/courtsense/capture/video.py` loads multiple video streams strictly into memory.
- **Temporal synchronization**: `src/courtsense/synchronization/multiview_sync.py` groups frames across cameras and estimates sub-frame lag via normalized cross-correlation on arm-weighted non-facial motion signals (keypoint velocity or OpenCV frame difference). Facial landmarks (`nose`, `left_eye`, `right_eye`, `left_ear`, `right_ear`, `mouth_left`, `mouth_right`) are excluded.
- **3D body reconstruction**: `src/courtsense/reconstruction/sam3d_body.py` implements the single-view SAM 3D Body adapter and camera reprojection overlay verifier. `src/courtsense/reconstruction/multiview_mhr.py` triangulates 2D joints across calibrated views and optimizes one shared body model across views with constant limb lengths and temporal smoothing. `src/courtsense/reconstruction/exporter.py` exports ASCII PLY files, viewer mesh JSON payloads, and software-rendered virtual camera orbit frames (`fixed`, `freeze_rotate`, `orbit`).
- **3D basketball tracking**: `src/courtsense/ball/detector.py` provides an HSV orange-circle baseline detector and a lazy-loaded `UltralyticsBallDetector` hook. `src/courtsense/ball/tracker.py` matches detections across views by epipolar distance, triangulates 3D positions, and fits a gravity-constrained parabola with RANSAC. `src/courtsense/ball/metrics.py` combines the 3D ball trajectory with the reconstructed shooting wrist to compute release timestamp, uncertainty, height, speed, angle, and apex.
- **Quality and persistence**: `src/courtsense/quality/checks.py` validates shapes, timestamps, anonymization, sync confidence, reprojection error, and mesh integrity without depending on facial landmarks. `src/courtsense/persistence/artifacts.py` writes derived artifacts only (`.npz`, `.parquet`, `.json`) with atomic replacement and SHA-256 checksums.
- **Biomechanics, grading, and coaching**: `src/courtsense/features/biomechanics.py` segments shots into `load`, `lift`, `release`, and `follow_through` and extracts 10 body features plus 4 ball features. `src/courtsense/features/comparison.py` grades shots against height-matched profiles in `config/references/default_references.json` and computes shot-to-shot consistency deltas. `src/courtsense/coaching/payload.py` blocks raw mesh coordinates from reaching coaching providers, and `src/courtsense/coaching/coach.py` implements `RuleGroundedCoach` and optional `HttpLLMCoach`.
- **Pipeline and CLI**: `src/courtsense/pipeline/runner.py` wires the batch workflow in `run_multiview_analysis`, and `src/courtsense/cli.py` adds `--mode multiview`, `--videos`, `--calibration`, `--compute-boundary`, `--data-dir`, and `--max-frames`.

### Web application (`backend/` and `frontend/`)

- **FastAPI backend**: `backend/main.py` and `backend/db.py` support single-video (`video`) and multi-camera (`videos`) uploads, optional `calibration` JSON, retention enforcement (`none` stays strictly in memory with zero disk writes; `history` and `training` persist only re-encoded anonymized preview videos and mesh JSON), `GET /api/sessions/{session_id}/mesh`, and `GET /api/calibration/default`.
- **React Three Fiber frontend**: `frontend/src/App.js`, `frontend/src/App.css`, `frontend/src/components/MeshReplayViewer.js`, `frontend/src/components/MetricsDashboard.js`, and `frontend/src/components/CoachingPanel.js` add multi-camera upload controls, retention and compute-boundary selectors, animated 3D mesh, skeleton, and ball replay with three camera modes, criterion grading tables, and clickable timestamped coaching jumps.

## Pretrained model assets

Both `model/model.ckpt` and `model/assets/mhr_model.pt` are byte-for-byte identical copies of Meta's pretrained TorchScript Momentum Human Rig (`MHRDemo`) body decoder (696,110,248 bytes, SHA-256 `352e271a6c42729c68554ceaea0c955e866970160c31e35506d782dc0f7377bc`).

You do not need to retrain `mhr_model.pt` or SAM 3D Body.

- `mhr_model.pt` maps body parameters (`identity_coeffs`, `model_parameters`, `face_expr_coeffs`) to an 18,439-vertex mesh and skeleton. During multi-view fitting, the optimizer adjusts those input parameters per shot rather than retraining network weights.
- `mhr_model.pt` does not predict poses from raw RGB images on its own. For image-to-MHR inference on a GPU server, download Meta's pretrained SAM 3D Body encoder weights (`facebook/sam-3d-body-dinov3`) and install `torch` plus `sam-3d-body`. No training is required.
- Keep `model/*.ckpt`, `model/**/*.pt`, and `model/*.onnx` out of Git because they exceed GitHub file limits.

## Future implementation TODO

### Priority 1: Real court computer vision

- [ ] Add a real 2D human keypoint detector (RTMPose, MMPose, MediaPipe, or YOLO-Pose) and wire it into `src/courtsense/pipeline/runner.py` to replace the resting-pose projection fallback (`_derive_keypoints_2d_by_group`).
- [ ] Install `torch` (`pip install -e ".[dev,cv,api,ml]"`) and `sam-3d-body` on the NVIDIA GPU server, download the pretrained `facebook/sam-3d-body-dinov3` encoder checkpoint alongside `model/assets/mhr_model.pt`, and verify `Sam3DBodySingleViewAdapter` and `MultiViewMHRAdapter` on real court clips with reprojection overlays.
- [ ] Download the OpenCV YuNet ONNX face-detection weights (or wire RetinaFace on GPU) and configure its default path in `InMemoryFaceAnonymizer` so real footage is anonymized automatically without relying on absent Haar XMLs.
- [ ] Install `ultralytics` (or a fine-tuned basketball detector) and enable `UltralyticsBallDetector` by default on GPU to replace HSV orange thresholding under gym lighting.
- [ ] Run `npm install`, `npm test`, and `npm start` on a machine with Node.js to verify the Three.js replay viewer, video seek synchronization, and multi-camera upload UI in a live browser.

### Priority 2: Multi-camera hardware, GPU offload, and reference data

- [ ] Build a CLI or UI calibration capture utility around `src/courtsense/capture/calibration.py` to generate a real `config/calibration.json` from physical court cameras.
- [ ] Implement the remote GPU worker service and client transport for `ComputeBoundary.REMOTE_GPU` so anonymized frames transfer to the university NVIDIA server after `assert_safe_for_remote_transfer`.
- [ ] Integrate the multi-device recording trigger over Cloudflare Tunnel into the capture workflow.
- [ ] Calibrate `config/references/default_references.json` targets and acceptable ranges against coach-validated or pro MHR reconstructions.
- [ ] Configure `COURTSENSE_LLM_API_URL`, `COURTSENSE_LLM_API_KEY`, and `COURTSENSE_LLM_MODEL` in deployment environments to test `HttpLLMCoach` live.

### Priority 3: Backend cleanup and post-MVP

- [ ] Unify `backend/main.py` persistence with `src/courtsense/persistence/` (`MetadataStore`, `ArtifactStore`, `withdraw_session`) and expose Parquet training dataset export (`src/courtsense/dataset/splits.py`).
- [ ] Remove duplicate face anonymization in `backend/main.py` multi-view runs (currently anonymized once for preview encoding and again inside `run_multiview_analysis`).
- [ ] Move the FastAPI JWT `SECRET_KEY` out of `backend/main.py` into an environment variable with a length of at least 32 bytes.
- [ ] Update `README.md` for M2 usage and populate `dockerfile` for reproducible backend and worker deployment.
- [ ] Evaluate geometry-conditioned novel-view synthesis (for example Diffuman4D or `origin/nvs_test`) as a post-MVP visual layer only, never as measurement evidence.

## Running the backend and frontend

Install Node.js LTS (18 or 20) on the machine running the frontend. Open two terminals at the repository root.

Terminal 1 (FastAPI backend on port 8000):

```powershell
cd backend
..\.venv\Scripts\python.exe -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Terminal 2 (React frontend on port 3000):

```powershell
cd frontend
npm install
npm start
```

Open `http://localhost:3000`. The frontend development server forwards `/api` requests to `http://127.0.0.1:8000`.
