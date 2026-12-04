"""Unit tests for 2D ball detection, 3D multi-view tracking, and flight metrics."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from courtsense.ball import (
    BallDetector2D,
    ColorCircleBallDetector,
    UltralyticsBallDetector,
    estimate_release_and_flight_metrics,
    track_ball_3d,
)
from courtsense.capture.calibration import project_points
from courtsense.domain.models import (
    BallDetection2D,
    BallTrajectory3D,
    CameraCalibration,
    FramePacket,
    MultiCameraCalibration,
    MultiViewFrameGroup,
)
from courtsense.errors import ValidationError


def _look_at_camera(
    camera_id: str,
    view_name: str,
    position_world: np.ndarray,
    target_world: np.ndarray,
    *,
    width: int = 1280,
    height: int = 720,
    focal_px: float = 900.0,
) -> CameraCalibration:
    forward = target_world - position_world
    forward = forward / np.linalg.norm(forward)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right = right / np.linalg.norm(right)
    cam_down = np.cross(forward, right)
    cam_down = cam_down / np.linalg.norm(cam_down)

    # Rows of R map world vectors into OpenCV camera frame (+X right, +Y down, +Z forward).
    R = np.vstack([right, cam_down, forward])
    if np.linalg.det(R) < 0:
        R[0] *= -1.0
    t = -R @ position_world
    K = np.array(
        [
            [focal_px, 0.0, width * 0.5],
            [0.0, focal_px, height * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    D = np.zeros(5, dtype=np.float64)
    return CameraCalibration(
        camera_id=camera_id,
        view_name=view_name,
        width=width,
        height=height,
        K=K,
        D=D,
        R=R,
        t=t,
    )


def _make_three_camera_rig() -> MultiCameraCalibration:
    target = np.array([0.0, 2.6, 2.0], dtype=np.float64)
    cams = {
        "cam_left": _look_at_camera(
            "cam_left", "left", np.array([-3.6, 1.8, -1.2]), target
        ),
        "cam_center": _look_at_camera(
            "cam_center", "center", np.array([0.2, 1.5, -2.8]), target
        ),
        "cam_right": _look_at_camera(
            "cam_right", "right", np.array([3.9, 2.1, 1.2]), target
        ),
    }
    return MultiCameraCalibration(cameras=cams, reference_camera_id="cam_center")


def _generate_synthetic_shot(
    *,
    fps: float = 60.0,
    pre_release_frames: int = 12,
    flight_frames: int = 36,
    v0_mps: float = 7.4,
    angle_deg: float = 52.0,
    release_height_m: float = 2.15,
    gravity_mps2: float = 9.80665,
) -> dict[str, object]:
    dt_s = 1.0 / fps
    dt_ns = round(dt_s * 1e9)
    n_frames = pre_release_frames + flight_frames
    release_idx = pre_release_frames
    timestamps_ns = np.arange(n_frames, dtype=np.int64) * dt_ns

    angle_rad = math.radians(angle_deg)
    vx = 0.25
    vy = v0_mps * math.sin(angle_rad)
    vz = math.sqrt(max(0.0, (v0_mps * math.cos(angle_rad)) ** 2 - vx * vx))
    v_release = np.array([vx, vy, vz], dtype=np.float64)
    p_release = np.array([0.0, release_height_m, 0.2], dtype=np.float64)

    ball_gt = np.zeros((n_frames, 3), dtype=np.float64)
    wrist_gt = np.zeros((n_frames, 3), dtype=np.float64)

    for i in range(n_frames):
        if i < release_idx:
            # Lift phase: ball travels smoothly upward with the wrist.
            tau = (i - release_idx) * dt_s
            pos = p_release + np.array([0.0, 2.2 * tau, 0.3 * tau], dtype=np.float64)
            ball_gt[i] = pos
            wrist_gt[i] = pos + np.array([0.0, -0.04, 0.0], dtype=np.float64)
        else:
            tau = (i - release_idx) * dt_s
            ball_gt[i] = p_release + v_release * tau
            ball_gt[i, 1] -= 0.5 * gravity_mps2 * (tau ** 2)
            # Wrist decelerates and stays near release position during follow-through.
            follow_tau = min(tau, 0.12)
            wrist_gt[i] = p_release + np.array([0.0, 0.35 * follow_tau - 0.04, 0.15 * follow_tau])

    expected_apex_m = release_height_m + (vy ** 2) / (2.0 * gravity_mps2)
    return {
        "timestamps_ns": timestamps_ns,
        "ball_gt": ball_gt,
        "wrist_gt": wrist_gt,
        "release_idx": release_idx,
        "v0_mps": v0_mps,
        "angle_deg": angle_deg,
        "release_height_m": release_height_m,
        "apex_height_m": expected_apex_m,
    }


def _make_groups(
    timestamps_ns: np.ndarray,
    camera_ids: list[str],
    payloads: dict[int, dict[str, np.ndarray]] | None = None,
) -> list[MultiViewFrameGroup]:
    groups: list[MultiViewFrameGroup] = []
    for idx, ts in enumerate(timestamps_ns):
        frames = {}
        for cam_id in camera_ids:
            payload = payloads[idx][cam_id] if payloads is not None else None
            frames[cam_id] = FramePacket(
                camera_id=cam_id,
                timestamp_ns=int(ts),
                sequence_number=idx,
                synthetic=True,
                payload=payload,
                anonymized=True,
            )
        groups.append(
            MultiViewFrameGroup(
                group_index=idx,
                timestamp_ns=int(ts),
                frames=frames,
                max_timestamp_spread_ns=0,
            )
        )
    return groups


def test_color_circle_detector_detects_orange_circle_and_ignores_blue_square():
    frame = np.full((480, 640, 3), 210, dtype=np.uint8)
    # Blue square distractor
    cv2.rectangle(frame, (80, 100), (160, 180), (235, 60, 20), -1)
    # Orange basketball circle
    cv2.circle(frame, (410, 225), 22, (0, 130, 255), -1)

    detector = ColorCircleBallDetector()
    assert isinstance(detector, BallDetector2D)

    detections = detector.detect(frame, camera_id="cam_0", frame_index=4, timestamp_ns=40_000_000)
    assert len(detections) == 1
    det = detections[0]
    assert det.camera_id == "cam_0"
    assert det.frame_index == 4
    assert det.source == "color_circle"
    assert abs(det.center_px[0] - 410.0) <= 1.5
    assert abs(det.center_px[1] - 225.0) <= 1.5
    assert abs(det.radius_px - 22.0) <= 2.0
    assert det.confidence > 0.7


def test_ultralytics_detector_lazy_import_error():
    detector = UltralyticsBallDetector()
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    with pytest.raises(ImportError, match="ultralytics"):
        detector.detect(frame, camera_id="cam_0", frame_index=0, timestamp_ns=0)


def test_track_ball_3d_and_flight_metrics_with_rogue_detections():
    rig = _make_three_camera_rig()
    shot = _generate_synthetic_shot()
    timestamps_ns = shot["timestamps_ns"]
    ball_gt = shot["ball_gt"]
    wrist_gt = shot["wrist_gt"]
    release_idx = int(shot["release_idx"])
    n_frames = len(timestamps_ns)

    rng = np.random.default_rng(42)
    cam_ids = sorted(rig.cameras.keys())
    groups = _make_groups(timestamps_ns, cam_ids)

    # Rogue 3D outlier point used on selected frames to produce epipolar-consistent 2D false positives.
    rogue_3d_frames = {release_idx + 8, release_idx + 20}
    rogue_point_3d = np.array([2.2, 0.8, 3.5], dtype=np.float64)

    detections_by_frame: list[dict[str, list[BallDetection2D]]] = []
    for frame_idx in range(n_frames):
        frame_dets: dict[str, list[BallDetection2D]] = {}
        for cam_id in cam_ids:
            cam = rig.cameras[cam_id]
            proj_gt = project_points(ball_gt[frame_idx][None, :], cam)[0]
            noisy_uv = proj_gt + rng.normal(0.0, 0.75, size=2)
            cands = [
                BallDetection2D(
                    camera_id=cam_id,
                    frame_index=frame_idx,
                    timestamp_ns=int(timestamps_ns[frame_idx]),
                    center_px=(float(noisy_uv[0]), float(noisy_uv[1])),
                    radius_px=14.0,
                    confidence=0.82,
                    source="synthetic",
                ),
                # Inject random un-associated false positive per camera per frame.
                BallDetection2D(
                    camera_id=cam_id,
                    frame_index=frame_idx,
                    timestamp_ns=int(timestamps_ns[frame_idx]),
                    center_px=(
                        float(rng.uniform(40.0, cam.width - 40.0)),
                        float(rng.uniform(40.0, cam.height - 40.0)),
                    ),
                    radius_px=12.0,
                    confidence=0.95,
                    source="rogue_fp",
                ),
            ]
            if frame_idx in rogue_3d_frames:
                # Replace true detection on rogue frames with a consistent 3D outlier across all views.
                rogue_uv = project_points(rogue_point_3d[None, :], cam)[0]
                cands = [
                    BallDetection2D(
                        camera_id=cam_id,
                        frame_index=frame_idx,
                        timestamp_ns=int(timestamps_ns[frame_idx]),
                        center_px=(float(rogue_uv[0]), float(rogue_uv[1])),
                        radius_px=14.0,
                        confidence=0.98,
                        source="rogue_3d",
                    )
                ]
            frame_dets[cam_id] = cands
        detections_by_frame.append(frame_dets)

    traj = track_ball_3d(groups, rig, detections_by_frame=detections_by_frame)

    for rogue_idx in rogue_3d_frames:
        assert not traj.validity_mask[rogue_idx]

    inlier_post = np.arange(n_frames) >= release_idx
    inlier_post &= traj.validity_mask
    assert np.sum(inlier_post) >= 30
    pos_errors = np.linalg.norm(traj.positions_m[inlier_post] - ball_gt[inlier_post], axis=1)
    assert float(np.max(pos_errors)) < 0.05
    assert traj.fit_residual_m is not None
    assert traj.fit_residual_m < 0.05

    metrics = estimate_release_and_flight_metrics(traj, wrist_positions_3d=wrist_gt)
    assert metrics.release_frame_index is not None
    assert abs(metrics.release_frame_index - release_idx) <= 1
    assert metrics.release_uncertainty_ns is not None and metrics.release_uncertainty_ns > 0
    assert metrics.release_speed_mps is not None
    assert abs(metrics.release_speed_mps - float(shot["v0_mps"])) < 0.25
    assert metrics.release_angle_deg is not None
    assert abs(metrics.release_angle_deg - float(shot["angle_deg"])) < 1.5
    assert metrics.release_height_m is not None
    assert abs(metrics.release_height_m - float(shot["release_height_m"])) < 0.05
    assert metrics.apex_height_m is not None
    assert abs(metrics.apex_height_m - float(shot["apex_height_m"])) < 0.05
    assert metrics.arc_length_m is not None and metrics.arc_length_m > 3.0
    assert 0.7 <= metrics.confidence <= 1.0


def test_end_to_end_rendered_frames_and_wristless_fallback():
    rig = _make_three_camera_rig()
    shot = _generate_synthetic_shot(fps=40.0, pre_release_frames=0, flight_frames=28)
    timestamps_ns = shot["timestamps_ns"]
    ball_gt = shot["ball_gt"]
    cam_ids = sorted(rig.cameras.keys())

    payloads: dict[int, dict[str, np.ndarray]] = {}
    for frame_idx in range(len(timestamps_ns)):
        payloads[frame_idx] = {}
        for cam_id in cam_ids:
            cam = rig.cameras[cam_id]
            frame = np.full((cam.height, cam.width, 3), 220, dtype=np.uint8)
            # Distractor blue square in every frame.
            cv2.rectangle(frame, (40, 40), (90, 90), (240, 50, 10), -1)
            uv = project_points(ball_gt[frame_idx][None, :], cam)[0]
            cv2.circle(frame, (int(round(uv[0])), int(round(uv[1]))), 14, (0, 130, 255), -1)
            payloads[frame_idx][cam_id] = frame

    groups = _make_groups(timestamps_ns, cam_ids, payloads=payloads)
    traj = track_ball_3d(groups, rig, detector=ColorCircleBallDetector())
    assert int(np.sum(traj.validity_mask)) >= 25

    metrics = estimate_release_and_flight_metrics(traj)
    assert metrics.release_frame_index == 0
    assert abs(metrics.release_speed_mps - float(shot["v0_mps"])) < 0.25
    assert abs(metrics.release_angle_deg - float(shot["angle_deg"])) < 1.5
    assert abs(metrics.release_height_m - float(shot["release_height_m"])) < 0.05
    assert abs(metrics.apex_height_m - float(shot["apex_height_m"])) < 0.05


def test_wristless_fallback_skips_pre_crouch_and_lift_frames():
    shot = _generate_synthetic_shot(fps=50.0, pre_release_frames=10, flight_frames=30)
    timestamps_ns = shot["timestamps_ns"]
    ball_gt = shot["ball_gt"].copy()
    # Add a dip (crouch) in the first 4 frames before lifting to release height.
    ball_gt[0:4, 1] -= np.array([0.0, 0.12, 0.18, 0.10])
    release_idx = int(shot["release_idx"])

    traj = BallTrajectory3D(
        timestamps_ns=timestamps_ns,
        positions_m=ball_gt,
        validity_mask=np.ones(len(timestamps_ns), dtype=bool),
        reprojection_errors_px=np.full(len(timestamps_ns), 0.5, dtype=np.float64),
    )
    metrics = estimate_release_and_flight_metrics(traj)
    assert metrics.release_frame_index is not None
    assert abs(metrics.release_frame_index - release_idx) <= 1
    assert metrics.release_speed_mps is not None
    assert abs(metrics.release_speed_mps - float(shot["v0_mps"])) < 0.25
    assert metrics.apex_height_m is not None
    assert abs(metrics.apex_height_m - float(shot["apex_height_m"])) < 0.05


def test_two_of_three_views_and_validation_boundaries():
    rig = _make_three_camera_rig()
    shot = _generate_synthetic_shot(fps=50.0, pre_release_frames=0, flight_frames=12)
    timestamps_ns = shot["timestamps_ns"]
    ball_gt = shot["ball_gt"]
    cam_ids = sorted(rig.cameras.keys())
    groups = _make_groups(timestamps_ns, cam_ids)

    # Drop cam_right on every other frame to verify 2-view fallback association.
    dets_by_frame: list[dict[str, list[BallDetection2D]]] = []
    for frame_idx in range(len(timestamps_ns)):
        frame_dets: dict[str, list[BallDetection2D]] = {}
        for cam_idx, cam_id in enumerate(cam_ids):
            if cam_idx == 2 and frame_idx % 2 == 0:
                frame_dets[cam_id] = []
                continue
            uv = project_points(ball_gt[frame_idx][None, :], rig.cameras[cam_id])[0]
            frame_dets[cam_id] = [
                BallDetection2D(
                    camera_id=cam_id,
                    frame_index=frame_idx,
                    timestamp_ns=int(timestamps_ns[frame_idx]),
                    center_px=(float(uv[0]), float(uv[1])),
                    radius_px=14.0,
                    confidence=0.9,
                )
            ]
        dets_by_frame.append(frame_dets)

    traj = track_ball_3d(groups, rig, detections_by_frame=dets_by_frame)
    assert int(np.sum(traj.validity_mask)) == len(timestamps_ns)

    with pytest.raises(ValidationError):
        track_ball_3d(groups, rig, up_axis=3)
    with pytest.raises(ValidationError):
        estimate_release_and_flight_metrics(traj, separation_threshold_m=0.0)

