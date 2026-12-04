from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from courtsense.capture.calibration import project_points, save_calibration
from courtsense.cli import main as cli_main
from courtsense.domain.models import (
    CameraCalibration,
    ComputeBoundary,
    ConsentRecord,
    MultiCameraCalibration,
    Provenance,
    QualityStatus,
    Session,
)
from courtsense.pipeline.runner import run_multiview_analysis
from courtsense.privacy import FaceDetection, InMemoryFaceAnonymizer
from courtsense.reconstruction.sam3d_body import BASE_BONE_SPECS, DEFAULT_RESTING_JOINTS_Y_UP


def _look_at_camera(
    camera_id: str,
    view_name: str,
    position_world: np.ndarray,
    target_world: np.ndarray,
    *,
    width: int = 640,
    height: int = 360,
    focal_px: float = 540.0,
) -> CameraCalibration:
    forward = target_world - position_world
    forward = forward / np.linalg.norm(forward)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right = right / np.linalg.norm(right)
    cam_down = np.cross(forward, right)
    cam_down = cam_down / np.linalg.norm(cam_down)
    rot = np.vstack([right, cam_down, forward])
    if np.linalg.det(rot) < 0.0:
        rot[0] *= -1.0
    trans = -rot @ position_world
    k_mat = np.array(
        [
            [focal_px, 0.0, width * 0.5],
            [0.0, focal_px, height * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return CameraCalibration(
        camera_id=camera_id,
        view_name=view_name,
        width=width,
        height=height,
        K=k_mat,
        D=np.zeros(5, dtype=np.float64),
        R=rot,
        t=trans,
    )


def _make_three_camera_rig() -> MultiCameraCalibration:
    target = np.array([0.0, 1.4, 0.0], dtype=np.float64)
    cams = {
        "cam_center": _look_at_camera(
            "cam_center", "center", np.array([0.0, 1.6, -4.2]), target
        ),
        "cam_left": _look_at_camera(
            "cam_left", "left", np.array([-3.3, 1.7, -2.5]), target
        ),
        "cam_right": _look_at_camera(
            "cam_right", "right", np.array([3.4, 1.7, -2.4]), target
        ),
    }
    return MultiCameraCalibration(cameras=cams, reference_camera_id="cam_center")


def _generate_synthetic_shot_scene(
    tmp_path: Path,
    *,
    num_frames: int = 24,
    fps: float = 30.0,
) -> dict[str, object]:
    rig = _make_three_camera_rig()
    dt_s = 1.0 / fps
    release_idx = 10

    joints_gt = np.zeros((num_frames, 15, 3), dtype=np.float64)
    head_centers = np.zeros((num_frames, 3), dtype=np.float64)
    ball_gt = np.zeros((num_frames, 3), dtype=np.float64)

    base = DEFAULT_RESTING_JOINTS_Y_UP[:15].copy()
    bone_lengths = np.array(
        [np.linalg.norm(base[c] - base[p]) for p, c, _, _, _ in BASE_BONE_SPECS],
        dtype=np.float64,
    )

    for t in range(num_frames):
        u = t / float(max(1, num_frames - 1))
        pose = base.copy()
        # Realistic basketball load -> lift -> release -> follow-through motion.
        if t < 6:
            crouch = -0.14 * math.sin(math.pi * (t / 5.0))
        else:
            crouch = 0.16 * min(1.0, (t - 5) / 8.0)
        pose[:, 1] += crouch

        # Shooting arm right shoulder -> elbow -> wrist.
        if t < release_idx:
            phase = t / float(release_idx)
            elbow_dir = np.array([0.22, -0.3 + 0.55 * phase, 0.35 + 0.25 * phase])
            wrist_dir = np.array([-0.05, 0.5 + 0.45 * phase, 0.25 - 0.1 * phase])
        else:
            elbow_dir = np.array([0.20, 0.35, 0.55])
            wrist_dir = np.array([-0.04, 0.92, 0.18])
        elbow_dir /= np.linalg.norm(elbow_dir)
        wrist_dir /= np.linalg.norm(wrist_dir)
        pose[12] = pose[10] + bone_lengths[11] * elbow_dir
        pose[14] = pose[12] + bone_lengths[13] * wrist_dir

        joints_gt[t] = pose
        head_centers[t] = pose[8] + np.array([0.0, 0.18, 0.0], dtype=np.float64)

        if t < release_idx:
            ball_gt[t] = pose[14] + np.array([0.0, 0.06, 0.04], dtype=np.float64)
        else:
            tau = (t - release_idx) * dt_s
            p_rel = joints_gt[release_idx, 14] + np.array([0.0, 0.12, 0.08])
            v_rel = np.array([0.15, 5.8, 3.6], dtype=np.float64)
            ball_gt[t] = p_rel + v_rel * tau
            ball_gt[t, 1] -= 0.5 * 9.80665 * (tau ** 2)

    video_paths: dict[str, Path] = {}
    keypoints_2d_by_group: list[dict[str, tuple[np.ndarray, np.ndarray]]] = [
        {} for _ in range(num_frames)
    ]
    head_keypoints_by_camera: dict[str, list[tuple[float, float] | None]] = {
        cam_id: [] for cam_id in rig.cameras
    }

    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    for cam_id, cam in rig.cameras.items():
        avi_path = tmp_path / f"{cam_id}.avi"
        writer = cv2.VideoWriter(str(avi_path), fourcc, fps, (cam.width, cam.height))
        assert writer.isOpened()
        try:
            for t in range(num_frames):
                frame = np.full((cam.height, cam.width, 3), (36, 40, 46), dtype=np.uint8)
                uv_joints = project_points(joints_gt[t], cam, use_distortion=True)
                conf = np.full(15, 0.95, dtype=np.float64)
                keypoints_2d_by_group[t][cam_id] = (uv_joints, conf)

                # Draw body skeleton segments in bright cyan/blue (outside orange HSV range).
                for p_idx, c_idx, _, _, _ in BASE_BONE_SPECS:
                    p0 = (int(round(uv_joints[p_idx, 0])), int(round(uv_joints[p_idx, 1])))
                    p1 = (int(round(uv_joints[c_idx, 0])), int(round(uv_joints[c_idx, 1])))
                    cv2.line(frame, p0, p1, (220, 175, 80), 6, lineType=cv2.LINE_AA)

                # Draw a high-contrast synthetic bright face box at the projected head center.
                head_uv = project_points(head_centers[t], cam, use_distortion=True)
                hx, hy = int(round(float(head_uv[0]))), int(round(float(head_uv[1])))
                head_keypoints_by_camera[cam_id].append((float(head_uv[0]), float(head_uv[1])))
                cv2.rectangle(frame, (hx - 14, hy - 14), (hx + 14, hy + 14), (245, 245, 250), -1)
                cv2.rectangle(frame, (hx - 8, hy - 6), (hx - 2, hy), (40, 40, 50), -1)
                cv2.rectangle(frame, (hx + 2, hy - 6), (hx + 8, hy), (40, 40, 50), -1)

                # Draw orange basketball (BGR (0, 120, 255) -> HSV hue ~14).
                ball_uv = project_points(ball_gt[t], cam, use_distortion=True)
                bx, by = int(round(float(ball_uv[0]))), int(round(float(ball_uv[1])))
                if 0 <= bx < cam.width and 0 <= by < cam.height:
                    cv2.circle(frame, (bx, by), 10, (0, 120, 255), -1, lineType=cv2.LINE_AA)

                writer.write(frame)
        finally:
            writer.release()

        video_paths[cam_id] = avi_path

    return {
        "rig": rig,
        "video_paths": video_paths,
        "keypoints_2d_by_group": keypoints_2d_by_group,
        "head_keypoints_by_camera": head_keypoints_by_camera,
    }


class _BrightFaceBoxDetector:
    """Test detector finding the bright white face marker rectangle in synthetic clips."""

    backend_name = "bright_face_box"

    def detect(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        bright_mask = (
            (frame_bgr[:, :, 0] > 220)
            & (frame_bgr[:, :, 1] > 220)
            & (frame_bgr[:, :, 2] > 220)
        ).astype(np.uint8)
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(bright_mask)
        detections: list[FaceDetection] = []
        for idx in range(1, num_labels):
            x, y, w, h, area = [int(v) for v in stats[idx]]
            if area >= 60 and 10 <= w <= 80 and 10 <= h <= 80:
                detections.append(FaceDetection(bbox=(x - 4, y - 4, w + 8, h + 8), confidence=0.98, source="bright_box"))
        return detections


def test_m2_end_to_end_pipeline_privacy_remote_gpu_and_retention(tmp_path: Path):
    scene_dir = tmp_path / "videos"
    scene_dir.mkdir()
    scene = _generate_synthetic_shot_scene(scene_dir, num_frames=24)
    rig: MultiCameraCalibration = scene["rig"]  # type: ignore[assignment]
    video_paths: dict[str, Path] = scene["video_paths"]  # type: ignore[assignment]
    kp_groups = scene["keypoints_2d_by_group"]  # type: ignore[assignment]

    anonymizer = InMemoryFaceAnonymizer(detector=_BrightFaceBoxDetector())

    # 1. NO_RETENTION + REMOTE_GPU boundary must write ZERO files to data_dir.
    no_ret_dir = tmp_path / "no_retention_data"
    res_none = run_multiview_analysis(
        Session("m2-none", "p-m2"),
        ConsentRecord("p-m2"),
        rig,
        video_paths=video_paths,
        compute_boundary=ComputeBoundary.REMOTE_GPU,
        anonymizer=anonymizer,
        keypoints_2d_by_group=kp_groups,
        data_dir=no_ret_dir,
    )

    assert res_none.compute_boundary is ComputeBoundary.REMOTE_GPU
    assert res_none.retained_artifact_ids == ()
    assert not no_ret_dir.exists() or list(no_ret_dir.rglob("*")) == []

    # Privacy gate must have blurred every frame in all 3 cameras before downstream stages.
    assert set(res_none.anonymization_reports.keys()) == {"cam_center", "cam_left", "cam_right"}
    for report in res_none.anonymization_reports.values():
        assert report.unblurred_frames == 0
        assert report.total_frames == 24

    for group in res_none.synchronization.groups:
        for pkt in group.frames.values():
            assert pkt.anonymized is True
            assert len(pkt.face_regions) >= 1

    # Sync, reconstruction, ball tracking, quality, features, comparison, and coaching all succeed.
    assert len(res_none.synchronization.groups) >= 20
    assert res_none.sequence.provenance is Provenance.MHR_MULTIVIEW
    assert res_none.sequence.vertices is not None and res_none.sequence.faces is not None
    assert res_none.quality.status is QualityStatus.PASS
    assert res_none.ball is not None and res_none.ball.release_frame_index is not None
    assert len(res_none.phases) >= 1
    assert len(res_none.features) >= 10
    assert res_none.comparison.overall_score > 0.0
    assert len(res_none.coaching.tips) >= 1
    assert len(res_none.coaching.structured_input_hash) == 64

    # 2. HISTORY_ONLY and TRAINING persist derived artifacts only (zero raw frames).
    for mode_name, consent in (
        ("history", ConsentRecord("p-m2", history_retention_allowed=True)),
        ("training", ConsentRecord("p-m2", training_retention_allowed=True)),
    ):
        ret_dir = tmp_path / f"data_{mode_name}"
        res_ret = run_multiview_analysis(
            Session(f"m2-{mode_name}", "p-m2"),
            consent,
            rig,
            video_paths=video_paths,
            compute_boundary=ComputeBoundary.REMOTE_GPU,
            anonymizer=anonymizer,
            keypoints_2d_by_group=kp_groups,
            data_dir=ret_dir,
        )
        assert len(res_ret.retained_artifact_ids) == 6
        assert (ret_dir / "metadata.db").is_file()

        artifact_files = [p for p in (ret_dir / "artifacts").rglob("*") if p.is_file()]
        suffixes = {p.suffix for p in artifact_files}
        assert ".npz" in suffixes
        assert ".parquet" in suffixes
        assert ".json" in suffixes
        assert suffixes.isdisjoint({".avi", ".mp4", ".png", ".jpg", ".jpeg"})


def test_cli_supports_synthetic_and_multiview_modes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    # M1 synthetic mode preserved.
    cli_main(["--mode", "synthetic", "--session-id", "cli-m1", "--frame-count", "12"])
    out_m1 = capsys.readouterr().out
    assert "session=cli-m1" in out_m1
    assert "provenance=mock_synthetic" in out_m1
    assert "quality=pass" in out_m1
    assert "retained_artifacts=0" in out_m1

    # M2 multiview mode with calibration JSON + .avi videos + training persistence.
    scene_dir = tmp_path / "cli_videos"
    scene_dir.mkdir()
    scene = _generate_synthetic_shot_scene(scene_dir, num_frames=12)
    rig: MultiCameraCalibration = scene["rig"]  # type: ignore[assignment]
    video_paths: dict[str, Path] = scene["video_paths"]  # type: ignore[assignment]

    cal_path = tmp_path / "calibration.json"
    save_calibration(rig, cal_path)
    data_dir = tmp_path / "cli_data"

    cli_main(
        [
            "--mode",
            "multiview",
            "--session-id",
            "cli-m2",
            "--participant-id",
            "cli-player",
            "--retention",
            "history",
            "--compute-boundary",
            "remote_gpu",
            "--calibration",
            str(cal_path),
            "--data-dir",
            str(data_dir),
            "--max-frames",
            "12",
            "--videos",
            *[f"{cam_id}={path}" for cam_id, path in video_paths.items()],
        ]
    )
    out_m2 = capsys.readouterr().out
    for expected in (
        "session=cli-m2",
        "retention=history",
        "compute_boundary=remote_gpu",
        "provenance=mhr_multiview",
        "anonymized_cameras=3",
        "sync_groups=",
        "sync_confidence=",
        "quality=",
        "overall_score=",
        "coaching_tips=",
        "retained_artifacts=6",
    ):
        assert expected in out_m2

    assert (data_dir / "metadata.db").is_file()
    artifact_suffixes = {p.suffix for p in (data_dir / "artifacts").rglob("*") if p.is_file()}
    assert {".npz", ".parquet", ".json"}.issubset(artifact_suffixes)
    assert artifact_suffixes.isdisjoint({".avi", ".mp4", ".png", ".jpg"})
