"""CourtSense FastAPI backend wiring the M2 privacy-first multi-camera pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))
_SRC = _BACKEND_DIR.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import json
import os
import sqlite3
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from typing import Any

import cv2
import jwt
import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

import db
from courtsense.capture.calibration import load_calibration, validate_calibration
from courtsense.capture.video import MultiViewVideoCaptureAdapter
from courtsense.coaching import RuleGroundedCoach, build_coaching_payload
from courtsense.domain.models import (
    BallTrajectory3D,
    CameraCalibration,
    CoachingReport,
    ComparisonReport,
    ComputeBoundary,
    ConsentRecord,
    FeatureRecord,
    FramePacket,
    MultiCameraCalibration,
    MultiViewSynchronizationResult,
    QualityReport,
    QualityStatus,
    ReconstructionSequence,
    Session,
    ShotPhaseSegment,
)
from courtsense.errors import CalibrationError, CourtSenseError
from courtsense.features.biomechanics import extract_biomechanical_features
from courtsense.features.comparison import compare_against_reference
from courtsense.features.segmentation import segment_single_shot
from courtsense.pipeline.runner import run_multiview_analysis, run_synthetic_analysis
from courtsense.privacy.anonymizer import InMemoryFaceAnonymizer
from courtsense.quality.checks import validate_sequence
from courtsense.reconstruction.exporter import build_viewer_mesh_payload
from courtsense.reconstruction.sam3d_body import Sam3DBodySingleViewAdapter

app = FastAPI(title="CourtSense API")
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+",
    allow_methods=["*"],
    allow_headers=["*"],
)

SECRET_KEY = "courtsense-demo-secret-key-123"
ALGORITHM = "HS256"
security = HTTPBearer()

_DATA_ROOT = Path(__file__).resolve().parent / "data"
VIDEO_DIR = _DATA_ROOT / "videos"
MESH_DIR = _DATA_ROOT / "meshes"
DEFAULT_CALIBRATION_PATH = Path(__file__).resolve().parents[1] / "config" / "calibration.example.json"

VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".m4v", ".avi"}
MEDIA_TYPES = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".m4v": "video/mp4",
    ".avi": "video/x-msvideo",
}
VALID_RETENTION = {"none", "history", "training"}
VALID_COMPUTE_BOUNDARIES = {"local", "remote_gpu"}

_EPHEMERAL_LOCK = threading.Lock()
_EPHEMERAL_SESSIONS: dict[tuple[str, str], dict[str, Any]] = {}


class SignupRequest(BaseModel):
    first_name: str = Field(min_length=1)
    last_name: str = Field(min_length=1)
    email: str
    password: str = Field(min_length=8)
    age: int = Field(ge=1, le=120)
    height_cm: float = Field(gt=0, le=300)
    weight_kg: float = Field(gt=0, le=500)


class LoginRequest(BaseModel):
    email: str
    password: str


class ProfileUpdate(BaseModel):
    first_name: str = Field(min_length=1)
    last_name: str = Field(min_length=1)
    age: int = Field(ge=1, le=120)
    height_cm: float = Field(gt=0, le=300)
    weight_kg: float = Field(gt=0, le=500)


def clean_email(email: str) -> str:
    cleaned = email.strip().lower()
    if "@" not in cleaned or cleaned.startswith("@") or cleaned.endswith("@"):
        raise HTTPException(status_code=400, detail="Enter a valid email")
    return cleaned


def issue_token(user_id: str) -> str:
    return jwt.encode({"user_id": user_id}, SECRET_KEY, algorithm=ALGORITHM)


def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)) -> str:
    try:
        payload = jwt.decode(credentials.credentials, SECRET_KEY, algorithms=[ALGORITHM])
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")
    with db.connect() as connection:
        row = connection.execute(
            "SELECT user_id FROM users WHERE user_id = ?", (payload["user_id"],)
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=401, detail="Invalid token")
    return payload["user_id"]


def _consent_for_retention(user_id: str, retention: str) -> ConsentRecord:
    return ConsentRecord(
        participant_id=user_id,
        analysis_allowed=True,
        history_retention_allowed=retention in {"history", "training"},
        training_retention_allowed=retention == "training",
    )


def _finite_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    val = float(value)
    return val if np.isfinite(val) else None


def _look_at_rotation(cam_pos: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    forward = target - cam_pos
    forward = forward / max(float(np.linalg.norm(forward)), 1e-9)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(world_up, forward)
    norm_r = float(np.linalg.norm(right))
    if norm_r < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right = right / norm_r
    down = np.cross(forward, right)
    down = down / max(float(np.linalg.norm(down)), 1e-9)
    rot = np.vstack([right, down, forward])
    if np.linalg.det(rot) < 0.0:
        rot[0] *= -1.0
    trans = -rot @ cam_pos
    return rot, trans


def _build_dynamic_calibration(
    camera_ids: list[str],
    frame_sizes: dict[str, tuple[int, int]],
) -> MultiCameraCalibration:
    """Create a valid N-camera calibration matching decoded stream dimensions."""
    n_cams = len(camera_ids)
    target = np.array([0.0, 0.0, 4.5], dtype=np.float64)
    cameras: dict[str, CameraCalibration] = {}

    for idx, cam_id in enumerate(camera_ids):
        width, height = frame_sizes[cam_id]
        focal = float(max(width, height))
        K = np.array(
            [[focal, 0.0, 0.5 * width], [0.0, focal, 0.5 * height], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        D = np.zeros(5, dtype=np.float64)
        if idx == 0:
            R = np.eye(3, dtype=np.float64)
            t = np.zeros(3, dtype=np.float64)
        else:
            offset_idx = (idx + 1) // 2
            side = -1.0 if idx % 2 == 1 else 1.0
            cam_pos = np.array([side * 2.2 * offset_idx, 0.0, 0.6], dtype=np.float64)
            R, t = _look_at_rotation(cam_pos, target)

        cameras[cam_id] = CameraCalibration(
            camera_id=cam_id,
            view_name=f"view_{idx + 1}",
            width=width,
            height=height,
            K=K,
            D=D,
            R=R,
            t=t,
        )

    return validate_calibration(
        MultiCameraCalibration(
            cameras=cameras,
            reference_camera_id=camera_ids[0],
        )
    )


def _align_uploaded_calibration(
    uploaded: MultiCameraCalibration,
    decoded_streams: list[tuple[str, list[FramePacket]]],
) -> MultiCameraCalibration:
    """Align an uploaded calibration-v1 rig with the uploaded stream count."""
    cam_order = [uploaded.reference_camera_id] + [
        cid for cid in uploaded.cameras if cid != uploaded.reference_camera_id
    ]
    n_streams = len(decoded_streams)
    if n_streams == len(cam_order):
        return uploaded

    if n_streams < len(cam_order):
        selected_ids = cam_order[:n_streams]
        return validate_calibration(
            MultiCameraCalibration(
                cameras={cid: uploaded.cameras[cid] for cid in selected_ids},
                reference_camera_id=uploaded.reference_camera_id,
                world_frame=uploaded.world_frame,
                units=uploaded.units,
                calibration_version=uploaded.calibration_version,
            )
        )

    # More streams than cameras in calibration: extend with dynamic cameras for extras.
    frame_sizes = {}
    for idx, (_orig_id, pkts) in enumerate(decoded_streams):
        h, w = pkts[0].payload.shape[:2]
        cid = cam_order[idx] if idx < len(cam_order) else f"cam_{idx}"
        frame_sizes[cid] = (int(w), int(h))

    extra_cal = _build_dynamic_calibration(list(frame_sizes.keys()), frame_sizes)
    merged = {cid: uploaded.cameras[cid] for cid in cam_order}
    for cid, cam in extra_cal.cameras.items():
        if cid not in merged:
            merged[cid] = cam
    return validate_calibration(
        MultiCameraCalibration(
            cameras=merged,
            reference_camera_id=uploaded.reference_camera_id,
            world_frame=uploaded.world_frame,
            units=uploaded.units,
            calibration_version=uploaded.calibration_version,
        )
    )


def _decode_video_bytes_in_memory(raw_clips: list[tuple[str, str, bytes]]) -> list[tuple[str, list[FramePacket]]]:
    """Decode uploaded video bytes transiently in memory and immediately unlink temp files."""
    adapter = MultiViewVideoCaptureAdapter()
    decoded: list[tuple[str, list[FramePacket]]] = []
    for idx, (filename, suffix, data) in enumerate(raw_clips):
        cam_id = f"cam_{idx}"
        tmp_path: Path | None = None
        try:
            fd, tmp_name = tempfile.mkstemp(suffix=suffix)
            os.close(fd)
            tmp_path = Path(tmp_name)
            tmp_path.write_bytes(data)
            packets = adapter.capture_single_video(cam_id, tmp_path, max_frames=180)
            if not packets:
                raise ValueError(f"Video '{filename}' produced zero frames")
            decoded.append((cam_id, packets))
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
    return decoded


def _write_anonymized_preview_video(
    packets: list[FramePacket],
    out_dir: Path,
    session_id: str,
) -> Path | None:
    """Persist ONLY Gaussian-anonymized frames to disk for retained sessions."""
    frames = [pkt for pkt in packets if pkt.anonymized and isinstance(pkt.payload, np.ndarray)]
    if not frames:
        return None

    first = frames[0].payload
    height, width = int(first.shape[0]), int(first.shape[1])
    if height <= 0 or width <= 0:
        return None

    fps = 30.0
    if len(frames) >= 2:
        dt_ns = int(frames[-1].timestamp_ns - frames[0].timestamp_ns)
        if dt_ns > 0:
            fps = float(np.clip((len(frames) - 1) * 1e9 / dt_ns, 5.0, 60.0))

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext, fourcc in ((".mp4", "mp4v"), (".avi", "MJPG")):
        candidate = out_dir / f"{session_id}{ext}"
        writer = cv2.VideoWriter(str(candidate), cv2.VideoWriter_fourcc(*fourcc), fps, (width, height))
        if writer.isOpened():
            try:
                for pkt in frames:
                    img = pkt.payload
                    if img.shape[:2] != (height, width):
                        img = cv2.resize(img, (width, height))
                    writer.write(img)
            finally:
                writer.release()
            if candidate.is_file() and candidate.stat().st_size > 0:
                return candidate
            candidate.unlink(missing_ok=True)
        else:
            writer.release()
    return None


def _format_analysis_result(
    *,
    provenance: str,
    anonymized_reports: dict[str, Any],
    sync: MultiViewSynchronizationResult | None,
    single_cam_id: str | None,
    sequence: ReconstructionSequence,
    features: tuple[FeatureRecord, ...] | list[FeatureRecord],
    phases: tuple[ShotPhaseSegment, ...] | list[ShotPhaseSegment],
    ball: BallTrajectory3D | None,
    comparison: ComparisonReport,
    coaching: CoachingReport,
    extra_limitations: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    timestamps = np.asarray(sequence.timestamps_ns, dtype=np.int64)
    t0_ns = int(timestamps[0]) if timestamps.size > 0 else 0

    n_cams = max(1, len(anonymized_reports))
    total_frames = sum(int(getattr(rep, "total_frames", 0)) for rep in anonymized_reports.values())
    unblurred_total = sum(int(getattr(rep, "unblurred_frames", 0)) for rep in anonymized_reports.values())
    blurred_total = max(0, total_frames - unblurred_total)
    if anonymized_reports:
        privacy_summary = (
            f"Faces anonymized in-memory across {n_cams} camera(s) "
            f"({blurred_total} blurred, {unblurred_total} no-face/unblurred frames)."
        )
    else:
        privacy_summary = "Synthetic baseline processed in-memory (0 raw video frames)."

    if sync is not None:
        sync_dict = {
            "overall_confidence": round(float(sync.overall_confidence), 4),
            "cameras": {
                cid: {
                    "offset_ns": int(metrics.offset_ns),
                    "confidence": round(float(metrics.confidence), 4),
                }
                for cid, metrics in sync.per_camera.items()
            },
        }
    else:
        cam_key = single_cam_id or "cam_0"
        sync_dict = {
            "overall_confidence": 1.0,
            "cameras": {cam_key: {"offset_ns": 0, "confidence": 1.0}},
        }

    ball_dict: dict[str, Any] | None = None
    if ball is not None:
        rel_ts_s = (
            round(max(0, int(ball.release_timestamp_ns) - t0_ns) * 1e-9, 4)
            if ball.release_timestamp_ns is not None
            else None
        )
        ball_dict = {
            "release_height_m": _finite_or_none(ball.release_height_m),
            "release_speed_mps": _finite_or_none(ball.release_speed_mps),
            "release_angle_deg": _finite_or_none(ball.release_angle_deg),
            "apex_height_m": _finite_or_none(ball.apex_height_m),
            "release_timestamp_s": rel_ts_s,
            "confidence": round(float(ball.confidence), 4),
        }

    limitations = list(dict.fromkeys([*(coaching.limitations or ()), *(extra_limitations or [])]))
    mesh_payload = build_viewer_mesh_payload(sequence, ball=ball, phases=phases)

    result_dict = {
        "provenance": provenance,
        "privacy": {
            "anonymized": True,
            "summary": privacy_summary,
        },
        "synchronization": sync_dict,
        "features": [
            {
                "name": feat.feature_name,
                "value": _finite_or_none(feat.value),
                "units": feat.units,
                "valid": bool(feat.valid),
            }
            for feat in features
        ],
        "phases": [
            {
                "phase": seg.phase.value,
                "start_s": round(max(0, int(seg.start_timestamp_ns) - t0_ns) * 1e-9, 4),
                "end_s": round(max(0, int(seg.end_timestamp_ns) - t0_ns) * 1e-9, 4),
            }
            for seg in phases
        ],
        "ball_metrics": ball_dict,
        "comparison": {
            "reference_profile_name": comparison.reference_profile_name,
            "overall_score": round(float(comparison.overall_score), 2),
            "grades": [
                {
                    "feature_name": g.feature_name,
                    "display_name": g.display_name,
                    "player_value": _finite_or_none(g.player_value),
                    "reference_target": round(float(g.reference_target), 4),
                    "acceptable_min": round(float(g.acceptable_min), 4),
                    "acceptable_max": round(float(g.acceptable_max), 4),
                    "units": g.units,
                    "delta": _finite_or_none(g.delta),
                    "score": round(float(g.score), 2),
                    "band": g.band,
                    "confidence": round(float(g.confidence), 3),
                    "replay_timestamp_s": round(float(g.replay_timestamp_s), 4),
                    "caveat": g.caveat,
                }
                for g in comparison.grades
            ],
        },
        "tips": [
            {
                "criterion": tip.criterion,
                "title": tip.title,
                "text": tip.text,
                "drill": tip.drill,
                "replay_timestamp_s": round(float(tip.replay_timestamp_s), 4),
                "confidence": round(float(tip.confidence), 3),
                "source": tip.source,
            }
            for tip in coaching.tips
        ],
        "limitations": limitations,
        "has_mesh": True,
    }
    return result_dict, mesh_payload


def _run_pipeline_from_memory(
    *,
    session_id: str,
    user_id: str,
    player_height_cm: float | None,
    retention: str,
    compute_boundary: str,
    raw_clips: list[tuple[str, str, bytes]],
    uploaded_calibration: MultiCameraCalibration | None,
) -> tuple[dict[str, Any], dict[str, Any], list[FramePacket]]:
    """Run M2 multi-view, single-view, or synthetic fallback pipeline purely in memory."""
    consent = _consent_for_retention(user_id, retention)
    boundary = ComputeBoundary(compute_boundary)
    session = Session(session_id=session_id, participant_id=user_id)

    try:
        decoded_streams = _decode_video_bytes_in_memory(raw_clips)
    except Exception:
        decoded_streams = []

    if len(decoded_streams) >= 2:
        if uploaded_calibration is not None:
            calibration = _align_uploaded_calibration(uploaded_calibration, decoded_streams)
            target_cam_ids = [calibration.reference_camera_id] + [
                cid for cid in calibration.cameras if cid != calibration.reference_camera_id
            ]
            streams = {
                target_cam_ids[idx]: [
                    FramePacket(
                        camera_id=target_cam_ids[idx],
                        timestamp_ns=pkt.timestamp_ns,
                        sequence_number=pkt.sequence_number,
                        synthetic=pkt.synthetic,
                        payload=pkt.payload,
                        anonymized=pkt.anonymized,
                        face_regions=pkt.face_regions,
                    )
                    for pkt in pkts
                ]
                for idx, (_orig_id, pkts) in enumerate(decoded_streams)
            }
        else:
            frame_sizes = {
                cam_id: (int(pkts[0].payload.shape[1]), int(pkts[0].payload.shape[0]))
                for cam_id, pkts in decoded_streams
            }
            calibration = _build_dynamic_calibration(list(frame_sizes.keys()), frame_sizes)
            streams = dict(decoded_streams)

        # Anonymize upfront so we retain blurred frames for preview export without duplicating anonymization.
        anonymizer = InMemoryFaceAnonymizer()
        anon_streams, _ = anonymizer.anonymize_multiview(streams)
        mv_result = run_multiview_analysis(
            session,
            consent,
            calibration,
            streams=anon_streams,
            compute_boundary=boundary,
            player_height_cm=player_height_cm,
            data_dir=None,
        )
        preview_frames = list(anon_streams[calibration.reference_camera_id])
        result_dict, mesh_payload = _format_analysis_result(
            provenance=mv_result.sequence.provenance.value,
            anonymized_reports=mv_result.anonymization_reports,
            sync=mv_result.synchronization,
            single_cam_id=None,
            sequence=mv_result.sequence,
            features=mv_result.features,
            phases=mv_result.phases,
            ball=mv_result.ball,
            comparison=mv_result.comparison,
            coaching=mv_result.coaching,
        )
        return result_dict, mesh_payload, preview_frames

    if len(decoded_streams) == 1:
        cam_id, raw_packets = decoded_streams[0]
        h, w = raw_packets[0].payload.shape[:2]
        focal = float(max(w, h))
        cam_cal = CameraCalibration(
            camera_id=cam_id,
            view_name="single_view",
            width=int(w),
            height=int(h),
            K=np.array([[focal, 0.0, 0.5 * w], [0.0, focal, 0.5 * h], [0.0, 0.0, 1.0]], dtype=np.float64),
            D=np.zeros(5, dtype=np.float64),
            R=np.eye(3, dtype=np.float64),
            t=np.zeros(3, dtype=np.float64),
        )
        anonymizer = InMemoryFaceAnonymizer()
        anon_packets, anon_report = anonymizer.anonymize_stream(raw_packets)
        sequence = Sam3DBodySingleViewAdapter().reconstruct_single_view(
            anon_packets,
            cam_cal,
            f"{session_id}:sequence-001",
        )
        quality = validate_sequence(sequence, anonymization_reports={cam_id: anon_report})
        shot = segment_single_shot(sequence, session_id)
        features_list, phases = extract_biomechanical_features(shot, sequence)
        features = tuple(features_list)
        comparison = compare_against_reference(
            features,
            phases,
            player_height_cm=player_height_cm,
            quality=quality,
        )
        coaching_payload = build_coaching_payload(comparison, quality, phases=phases)
        coaching = RuleGroundedCoach().generate(coaching_payload)
        extra_note = [
            "Single-camera upload: 3D pose uses single-view estimation; ball flight triangulation requires 2+ camera views."
        ]
        result_dict, mesh_payload = _format_analysis_result(
            provenance=sequence.provenance.value,
            anonymized_reports={cam_id: anon_report},
            sync=None,
            single_cam_id=cam_id,
            sequence=sequence,
            features=features,
            phases=phases,
            ball=None,
            comparison=comparison,
            coaching=coaching,
            extra_limitations=extra_note,
        )
        return result_dict, mesh_payload, list(anon_packets)

    # Undecodable dummy upload fallback: keep endpoint resilient while flagging limitation.
    synth = run_synthetic_analysis(session, consent)
    phases = (
        ShotPhaseSegment(
            phase=ShotPhaseSegment.__annotations__["phase"] if False else __import__("courtsense.domain.models", fromlist=["ShotPhase"]).ShotPhase.RELEASE,
            start_frame=0,
            end_frame=max(0, len(synth.sequence.timestamps_ns) - 1),
            start_timestamp_ns=int(synth.sequence.timestamps_ns[0]),
            end_timestamp_ns=int(synth.sequence.timestamps_ns[-1]),
            confidence=0.5,
        ),
    )
    comparison = compare_against_reference(
        synth.features,
        phases,
        player_height_cm=player_height_cm,
        quality=synth.quality,
    )
    coaching_payload = build_coaching_payload(comparison, synth.quality, phases=phases)
    coaching = RuleGroundedCoach().generate(coaching_payload)
    extra_note = [
        "Uploaded video container could not be decoded by OpenCV; returned synthetic baseline fallback."
    ]
    result_dict, mesh_payload = _format_analysis_result(
        provenance=synth.sequence.provenance.value,
        anonymized_reports={},
        sync=None,
        single_cam_id="cam_0",
        sequence=synth.sequence,
        features=synth.features,
        phases=phases,
        ball=None,
        comparison=comparison,
        coaching=coaching,
        extra_limitations=extra_note,
    )
    return result_dict, mesh_payload, []


def video_response(path: Path) -> FileResponse:
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Video file is missing")
    return FileResponse(path, media_type=MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream"))


def session_view(row: sqlite3.Row, include_result: bool) -> dict[str, Any]:
    view: dict[str, Any] = {
        "session_id": row["session_id"],
        "retention": row["retention"],
        "compute_boundary": row["compute_boundary"] if "compute_boundary" in row.keys() else "local",
        "camera_count": row["camera_count"] if "camera_count" in row.keys() else 1,
        "status": row["status"],
        "video_name": row["video_name"],
        "error": row["error"],
        "created_at": row["created_at"],
        "result": None,
    }
    if include_result and row["result_json"]:
        view["result"] = json.loads(row["result_json"])
    return view


def run_analysis_job(
    *,
    session_id: str,
    user_id: str,
    player_height_cm: float | None,
    retention: str,
    compute_boundary: str,
    raw_clips: list[tuple[str, str, bytes]],
    uploaded_calibration: MultiCameraCalibration | None,
) -> None:
    try:
        if retention == "none":
            with _EPHEMERAL_LOCK:
                if (user_id, session_id) in _EPHEMERAL_SESSIONS:
                    _EPHEMERAL_SESSIONS[(user_id, session_id)]["status"] = "analyzing"
                    _EPHEMERAL_SESSIONS[(user_id, session_id)]["error"] = None
        else:
            with db.connect() as connection:
                connection.execute(
                    "UPDATE sessions SET status = 'analyzing', error = NULL WHERE session_id = ?",
                    (session_id,),
                )

        result_dict, mesh_payload, anon_frames = _run_pipeline_from_memory(
            session_id=session_id,
            user_id=user_id,
            player_height_cm=player_height_cm,
            retention=retention,
            compute_boundary=compute_boundary,
            raw_clips=raw_clips,
            uploaded_calibration=uploaded_calibration,
        )

        if retention == "none":
            with _EPHEMERAL_LOCK:
                entry = _EPHEMERAL_SESSIONS.get((user_id, session_id))
                if entry is not None:
                    entry["status"] = "ready"
                    entry["error"] = None
                    entry["result"] = result_dict
                    entry["mesh_payload"] = mesh_payload
            return

        video_path = _write_anonymized_preview_video(anon_frames, VIDEO_DIR / user_id, session_id)
        mesh_folder = MESH_DIR / user_id
        mesh_folder.mkdir(parents=True, exist_ok=True)
        mesh_path = mesh_folder / f"{session_id}.mesh.json"
        mesh_path.write_text(json.dumps(mesh_payload), encoding="utf-8")

        with db.connect() as connection:
            connection.execute(
                """
                UPDATE sessions
                SET status = 'ready',
                    video_path = ?,
                    mesh_path = ?,
                    result_json = ?,
                    error = NULL
                WHERE session_id = ?
                """,
                (
                    str(video_path) if video_path is not None else None,
                    str(mesh_path),
                    json.dumps(result_dict),
                    session_id,
                ),
            )
    except Exception as exc:
        if retention == "none":
            with _EPHEMERAL_LOCK:
                entry = _EPHEMERAL_SESSIONS.get((user_id, session_id))
                if entry is not None:
                    entry["status"] = "failed"
                    entry["error"] = str(exc)
        else:
            with db.connect() as connection:
                connection.execute(
                    "UPDATE sessions SET status = 'failed', error = ? WHERE session_id = ?",
                    (str(exc), session_id),
                )


db.init()


@app.post("/api/signup")
def signup(body: SignupRequest):
    email = clean_email(body.email)
    user_id = f"user-{uuid.uuid4().hex[:12]}"
    try:
        with db.connect() as connection:
            connection.execute(
                """
                INSERT INTO users (
                    user_id, email, password_hash, first_name, last_name, age, height_cm, weight_kg
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    email,
                    db.hash_password(body.password),
                    body.first_name.strip(),
                    body.last_name.strip(),
                    body.age,
                    body.height_cm,
                    body.weight_kg,
                ),
            )
            row = connection.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="An account with that email already exists")
    return {"access_token": issue_token(user_id), "user": db.public_user(row)}


@app.post("/api/login")
def login(body: LoginRequest):
    email = clean_email(body.email)
    with db.connect() as connection:
        row = connection.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    if row is None or not db.verify_password(body.password, row["password_hash"]):
        raise HTTPException(status_code=401, detail="Email or password is incorrect")
    return {"access_token": issue_token(row["user_id"]), "user": db.public_user(row)}


@app.get("/api/me")
def me(user_id: str = Depends(verify_token)):
    with db.connect() as connection:
        row = connection.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
    return db.public_user(row)


@app.patch("/api/me")
def update_me(body: ProfileUpdate, user_id: str = Depends(verify_token)):
    with db.connect() as connection:
        connection.execute(
            """
            UPDATE users
            SET first_name = ?, last_name = ?, age = ?, height_cm = ?, weight_kg = ?
            WHERE user_id = ?
            """,
            (body.first_name.strip(), body.last_name.strip(), body.age, body.height_cm, body.weight_kg, user_id),
        )
        row = connection.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
    return db.public_user(row)


@app.delete("/api/me")
def delete_me(user_id: str = Depends(verify_token)):
    with _EPHEMERAL_LOCK:
        for key in [k for k in _EPHEMERAL_SESSIONS if k[0] == user_id]:
            _EPHEMERAL_SESSIONS.pop(key, None)
    with db.connect() as connection:
        rows = connection.execute(
            "SELECT video_path, mesh_path FROM sessions WHERE user_id = ?", (user_id,)
        ).fetchall()
        connection.execute("DELETE FROM users WHERE user_id = ?", (user_id,))
    for row in rows:
        if row["video_path"]:
            Path(row["video_path"]).unlink(missing_ok=True)
        if row["mesh_path"]:
            Path(row["mesh_path"]).unlink(missing_ok=True)
    return {"deleted": True}


@app.get("/api/calibration/default")
def default_calibration():
    if not DEFAULT_CALIBRATION_PATH.is_file():
        raise HTTPException(status_code=404, detail="Default calibration file not found")
    try:
        raw = json.loads(DEFAULT_CALIBRATION_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read default calibration: {exc}")
    return raw


@app.get("/api/sessions")
def list_sessions(user_id: str = Depends(verify_token)):
    with db.connect() as connection:
        rows = connection.execute(
            """
            SELECT * FROM sessions
            WHERE user_id = ?
            ORDER BY created_at DESC
            """,
            (user_id,),
        ).fetchall()
    return [session_view(row, include_result=False) for row in rows]


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str, user_id: str = Depends(verify_token)):
    with _EPHEMERAL_LOCK:
        ephemeral = _EPHEMERAL_SESSIONS.get((user_id, session_id))
        if ephemeral is not None:
            return {
                "session_id": ephemeral["session_id"],
                "retention": ephemeral["retention"],
                "compute_boundary": ephemeral["compute_boundary"],
                "camera_count": ephemeral["camera_count"],
                "status": ephemeral["status"],
                "video_name": ephemeral["video_name"],
                "error": ephemeral["error"],
                "created_at": ephemeral["created_at"],
                "result": ephemeral["result"],
            }
    with db.connect() as connection:
        row = connection.execute(
            "SELECT * FROM sessions WHERE session_id = ? AND user_id = ?",
            (session_id, user_id),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return session_view(row, include_result=True)


@app.get("/api/sessions/{session_id}/mesh")
def session_mesh(session_id: str, user_id: str = Depends(verify_token)):
    with _EPHEMERAL_LOCK:
        ephemeral = _EPHEMERAL_SESSIONS.get((user_id, session_id))
        if ephemeral is not None:
            mesh_payload = ephemeral.get("mesh_payload")
            if mesh_payload is None:
                raise HTTPException(status_code=404, detail="Mesh payload is not ready")
            return mesh_payload
    with db.connect() as connection:
        row = connection.execute(
            "SELECT mesh_path FROM sessions WHERE session_id = ? AND user_id = ?",
            (session_id, user_id),
        ).fetchone()
    if row is None or not row["mesh_path"]:
        raise HTTPException(status_code=404, detail="This run has no saved 3D mesh")
    mesh_file = Path(row["mesh_path"])
    if not mesh_file.is_file():
        raise HTTPException(status_code=404, detail="Mesh file is missing")
    return json.loads(mesh_file.read_text(encoding="utf-8"))


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str, user_id: str = Depends(verify_token)):
    with _EPHEMERAL_LOCK:
        existed_ephemeral = _EPHEMERAL_SESSIONS.pop((user_id, session_id), None) is not None
    if existed_ephemeral:
        return {"deleted": True}

    with db.connect() as connection:
        row = connection.execute(
            "SELECT video_path, mesh_path FROM sessions WHERE session_id = ? AND user_id = ?",
            (session_id, user_id),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Session not found")
        connection.execute(
            "DELETE FROM sessions WHERE session_id = ? AND user_id = ?",
            (session_id, user_id),
        )
    if row["video_path"]:
        Path(row["video_path"]).unlink(missing_ok=True)
    if row["mesh_path"]:
        Path(row["mesh_path"]).unlink(missing_ok=True)
    return {"deleted": True}


@app.get("/api/sessions/{session_id}/video")
def session_video(session_id: str, user_id: str = Depends(verify_token)):
    with db.connect() as connection:
        row = connection.execute(
            "SELECT video_path FROM sessions WHERE session_id = ? AND user_id = ?",
            (session_id, user_id),
        ).fetchone()
    if row is None or not row["video_path"]:
        raise HTTPException(status_code=404, detail="This run has no saved video")
    return video_response(Path(row["video_path"]))


@app.post("/api/sessions")
async def create_session(
    video: UploadFile | None = File(default=None),
    videos: list[UploadFile] | None = File(default=None),
    calibration: UploadFile | None = File(default=None),
    retention: str = Form("history"),
    compute_boundary: str = Form("local"),
    user_id: str = Depends(verify_token),
):
    retention_norm = retention.strip().lower()
    if retention_norm not in VALID_RETENTION:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid retention '{retention}'; expected one of {sorted(VALID_RETENTION)}",
        )
    boundary_norm = compute_boundary.strip().lower()
    if boundary_norm not in VALID_COMPUTE_BOUNDARIES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid compute_boundary '{compute_boundary}'; expected one of {sorted(VALID_COMPUTE_BOUNDARIES)}",
        )

    uploads: list[UploadFile] = []
    if video is not None:
        uploads.append(video)
    if videos:
        uploads.extend(videos)
    if not uploads:
        raise HTTPException(status_code=400, detail="Upload at least one video clip")

    raw_clips: list[tuple[str, str, bytes]] = []
    for upload in uploads:
        filename = upload.filename or "clip.mp4"
        suffix = Path(filename).suffix.lower()
        if suffix not in VIDEO_SUFFIXES:
            raise HTTPException(
                status_code=400,
                detail="Upload an mp4, mov, webm, m4v, or avi video",
            )
        contents = await upload.read()
        if not contents:
            raise HTTPException(status_code=400, detail=f"Video file '{filename}' is empty")
        raw_clips.append((filename, suffix, contents))

    uploaded_calibration: MultiCameraCalibration | None = None
    if calibration is not None and calibration.filename:
        cal_bytes = await calibration.read()
        if cal_bytes:
            tmp_cal: Path | None = None
            try:
                fd, tmp_name = tempfile.mkstemp(suffix=".json")
                os.close(fd)
                tmp_cal = Path(tmp_name)
                tmp_cal.write_bytes(cal_bytes)
                uploaded_calibration = load_calibration(tmp_cal)
            except (CalibrationError, CourtSenseError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=f"Invalid calibration JSON: {exc}")
            finally:
                if tmp_cal is not None:
                    tmp_cal.unlink(missing_ok=True)

    with db.connect() as connection:
        user_row = connection.execute(
            "SELECT height_cm FROM users WHERE user_id = ?", (user_id,)
        ).fetchone()
    player_height_cm = float(user_row["height_cm"]) if user_row is not None else None

    session_id = f"session-{uuid.uuid4().hex[:12]}"
    created_at = datetime.now(timezone.utc).isoformat()
    camera_count = len(raw_clips)
    video_name = (
        raw_clips[0][0]
        if camera_count == 1
        else f"{raw_clips[0][0]} (+{camera_count - 1} more)"
    )

    if retention_norm == "none":
        with _EPHEMERAL_LOCK:
            _EPHEMERAL_SESSIONS[(user_id, session_id)] = {
                "session_id": session_id,
                "retention": retention_norm,
                "compute_boundary": boundary_norm,
                "camera_count": camera_count,
                "status": "received",
                "video_name": video_name,
                "error": None,
                "created_at": created_at,
                "result": None,
                "mesh_payload": None,
            }
    else:
        with db.connect() as connection:
            connection.execute(
                """
                INSERT INTO sessions (
                    session_id, user_id, retention, compute_boundary, camera_count,
                    status, video_name, video_path, mesh_path, created_at
                ) VALUES (?, ?, ?, ?, ?, 'received', ?, NULL, NULL, ?)
                """,
                (
                    session_id,
                    user_id,
                    retention_norm,
                    boundary_norm,
                    camera_count,
                    video_name,
                    created_at,
                ),
            )

    threading.Thread(
        target=run_analysis_job,
        kwargs={
            "session_id": session_id,
            "user_id": user_id,
            "player_height_cm": player_height_cm,
            "retention": retention_norm,
            "compute_boundary": boundary_norm,
            "raw_clips": raw_clips,
            "uploaded_calibration": uploaded_calibration,
        },
        daemon=True,
    ).start()

    return {
        "session_id": session_id,
        "retention": retention_norm,
        "compute_boundary": boundary_norm,
        "camera_count": camera_count,
        "status": "received",
        "video_name": video_name,
        "error": None,
        "created_at": created_at,
        "result": None,
    }
