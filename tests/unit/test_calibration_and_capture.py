from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from courtsense.capture.calibration import (
    calibrate_intrinsics_charuco,
    calibrate_intrinsics_checkerboard,
    calibrate_multicamera_rig,
    epipolar_distance,
    load_calibration,
    project_points,
    projection_matrix,
    save_calibration,
    triangulate_point_multiview,
)
from courtsense.capture.video import MultiViewVideoCaptureAdapter
from courtsense.domain.models import CameraCalibration, MultiCameraCalibration
from courtsense.errors import CalibrationError

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_CALIBRATION_PATH = REPO_ROOT / "config" / "calibration.example.json"


def _rotation_y(angle_rad: float) -> np.ndarray:
    c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rotation_x(angle_rad: float) -> np.ndarray:
    c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _write_synthetic_video(
    path: Path,
    *,
    fourcc: str,
    fps: float,
    frame_count: int,
    width: int = 96,
    height: int = 72,
    color_offset: int = 0,
) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, (width, height))
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"
    try:
        for idx in range(frame_count):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :, 0] = (idx * 17 + color_offset) % 255
            frame[:, :, 1] = (idx * 31 + 40) % 255
            frame[:, :, 2] = (idx * 47 + 80) % 255
            writer.write(frame)
    finally:
        writer.release()


def test_load_example_calibration_and_round_trip(tmp_path: Path) -> None:
    loaded = load_calibration(EXAMPLE_CALIBRATION_PATH)
    assert loaded.calibration_version == "calibration-v1"
    assert loaded.reference_camera_id == "cam_center"
    assert len(loaded.cameras) == 3

    out_path = tmp_path / "round_trip.json"
    save_calibration(loaded, out_path)
    reloaded = load_calibration(out_path)

    assert reloaded.reference_camera_id == loaded.reference_camera_id
    assert set(reloaded.cameras.keys()) == set(loaded.cameras.keys())
    for cam_id, cam in loaded.cameras.items():
        other = reloaded.cameras[cam_id]
        assert other.view_name == cam.view_name
        assert (other.width, other.height) == (cam.width, cam.height)
        np.testing.assert_allclose(other.K, cam.K, atol=1e-12)
        np.testing.assert_allclose(other.D, cam.D, atol=1e-12)
        np.testing.assert_allclose(other.R, cam.R, atol=1e-12)
        np.testing.assert_allclose(other.t, cam.t, atol=1e-12)


def test_load_calibration_accepts_dict_cameras_schema(tmp_path: Path) -> None:
    raw = json.loads(EXAMPLE_CALIBRATION_PATH.read_text(encoding="utf-8"))
    raw["cameras"] = {cam["camera_id"]: cam for cam in raw["cameras"]}
    dict_path = tmp_path / "dict_schema.json"
    dict_path.write_text(json.dumps(raw), encoding="utf-8")

    loaded = load_calibration(dict_path)
    assert len(loaded.cameras) == 3
    assert "cam_left" in loaded.cameras


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d["cameras"][1]["R"].__setitem__(0, [2.0, 0.0, 0.0]),
        lambda d: d["cameras"][1]["R"].__setitem__(0, [-1.0, 0.0, 0.0]),
        lambda d: d.__setitem__("reference_camera_id", "missing_cam"),
        lambda d: d.__setitem__("cameras", d["cameras"][:1]),
        lambda d: d["cameras"][0].__setitem__("D", [0.0, 0.0, 0.0]),
    ],
)
def test_load_calibration_rejects_invalid_data(tmp_path: Path, mutator) -> None:
    raw = json.loads(EXAMPLE_CALIBRATION_PATH.read_text(encoding="utf-8"))
    mutator(raw)
    bad_path = tmp_path / "invalid.json"
    bad_path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(CalibrationError):
        load_calibration(bad_path)


def test_projection_triangulation_and_epipolar_geometry() -> None:
    calibration = load_calibration(EXAMPLE_CALIBRATION_PATH)

    P_center = projection_matrix(calibration.cameras["cam_center"])
    assert P_center.shape == (3, 4)
    assert P_center.dtype == np.float64

    world_points = np.array(
        [
            [0.0, 0.0, 6.0],
            [0.75, -0.45, 5.5],
            [-0.9, 0.6, 7.2],
            [0.15, 0.85, 6.4],
        ],
        dtype=np.float64,
    )

    projected_by_cam = {
        cam_id: project_points(world_points, cam, use_distortion=True)
        for cam_id, cam in calibration.cameras.items()
    }
    assert projected_by_cam["cam_center"].shape == (4, 2)

    for idx, gt_point in enumerate(world_points):
        observations = {
            cam_id: (float(uv[idx, 0]), float(uv[idx, 1]))
            for cam_id, uv in projected_by_cam.items()
        }
        est_point, mean_reproj_px = triangulate_point_multiview(observations, calibration, undistort=True)
        err_m = float(np.linalg.norm(est_point - gt_point))
        assert err_m < 1e-4
        assert mean_reproj_px < 0.05

        cam_a = calibration.cameras["cam_center"]
        cam_b = calibration.cameras["cam_left"]
        dist_true = epipolar_distance(observations["cam_center"], observations["cam_left"], cam_a, cam_b)
        assert dist_true < 0.05

        mismatched = (observations["cam_left"][0] + 80.0, observations["cam_left"][1] - 65.0)
        dist_bad = epipolar_distance(observations["cam_center"], mismatched, cam_a, cam_b)
        assert dist_bad > 20.0

    # Weighted triangulation and < 2 observation validation
    obs_first = {cam_id: (float(uv[0, 0]), float(uv[0, 1])) for cam_id, uv in projected_by_cam.items()}
    weighted_pt, weighted_err = triangulate_point_multiview(
        obs_first,
        calibration,
        weights={"cam_center": 2.0, "cam_left": 1.0, "cam_right": 1.5},
    )
    assert float(np.linalg.norm(weighted_pt - world_points[0])) < 1e-4
    assert weighted_err < 0.05

    with pytest.raises(CalibrationError):
        triangulate_point_multiview({"cam_center": obs_first["cam_center"]}, calibration)


def test_project_points_pinhole_mode() -> None:
    calibration = load_calibration(EXAMPLE_CALIBRATION_PATH)
    cam = calibration.cameras["cam_left"]
    pts = np.array([[0.2, -0.3, 6.0], [-0.4, 0.1, 5.2]], dtype=np.float64)

    uv_pinhole = project_points(pts, cam, use_distortion=False)
    P = projection_matrix(cam)
    homog = (P @ np.hstack([pts, np.ones((2, 1))]).T).T
    expected = homog[:, :2] / homog[:, 2:3]
    np.testing.assert_allclose(uv_pinhole, expected, atol=1e-10)


def test_calibrate_intrinsics_checkerboard_and_rig_chaining() -> None:
    image_size = (1280, 720)
    K_true = np.array([[980.0, 0.0, 640.0], [0.0, 985.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D_true = np.array([-0.04, 0.01, 0.0, 0.0, 0.0], dtype=np.float64)

    board_size = (8, 6)
    square_size_m = 0.04
    objp = np.zeros((board_size[0] * board_size[1], 3), dtype=np.float64)
    objp[:, :2] = np.mgrid[0 : board_size[0], 0 : board_size[1]].T.reshape(-1, 2) * square_size_m

    board_poses = [
        (_rotation_x(0.15) @ _rotation_y(-0.2), np.array([-0.15, -0.1, 1.8])),
        (_rotation_x(-0.2) @ _rotation_y(0.25), np.array([0.05, 0.05, 2.0])),
        (_rotation_x(0.25) @ _rotation_y(0.1), np.array([-0.1, 0.12, 1.7])),
        (_rotation_x(-0.15) @ _rotation_y(-0.25), np.array([0.1, -0.08, 2.2])),
        (_rotation_x(0.1) @ _rotation_y(0.18), np.array([-0.05, -0.02, 1.9])),
        (_rotation_x(-0.22) @ _rotation_y(0.05), np.array([0.02, 0.08, 2.1])),
    ]

    # Define 3-camera rig ground truth in cam0 frame
    gt_cams = {
        "cam0": CameraCalibration("cam0", "cam0", 1280, 720, K_true, D_true, np.eye(3), np.zeros(3)),
        "cam1": CameraCalibration(
            "cam1", "cam1", 1280, 720, K_true, D_true, _rotation_y(0.22), np.array([0.55, 0.02, 0.08])
        ),
        "cam2": CameraCalibration(
            "cam2", "cam2", 1280, 720, K_true, D_true, _rotation_y(-0.20), np.array([-0.50, -0.03, 0.10])
        ),
    }

    img_pts_per_cam: dict[str, list[np.ndarray]] = {cid: [] for cid in gt_cams}
    obj_pts_list: list[np.ndarray] = []
    for R_board, t_board in board_poses:
        pts_world = (R_board @ objp.T).T + t_board
        obj_pts_list.append(objp.astype(np.float32))
        for cid, cam in gt_cams.items():
            uv = project_points(pts_world, cam, use_distortion=True)
            img_pts_per_cam[cid].append(uv.astype(np.float32))

    K_est, D_est, rms = calibrate_intrinsics_checkerboard(
        board_size, img_pts_per_cam["cam0"], image_size, square_size_m=square_size_m
    )
    assert rms < 0.05
    np.testing.assert_allclose(K_est, K_true, rtol=1e-2, atol=5.0)
    assert D_est.ndim == 1 and D_est.shape[0] >= 4

    # Chain cam0 -> cam1 and cam1 -> cam2 (two-hop chain from reference cam0)
    rig = calibrate_multicamera_rig(
        camera_ids=["cam0", "cam1", "cam2"],
        intrinsics_map={cid: (K_true, D_true) for cid in gt_cams},
        pairwise_correspondences={
            ("cam0", "cam1"): (obj_pts_list, img_pts_per_cam["cam0"], img_pts_per_cam["cam1"]),
            ("cam2", "cam1"): (obj_pts_list, img_pts_per_cam["cam2"], img_pts_per_cam["cam1"]),
        },
        reference_camera_id="cam0",
        image_sizes={cid: image_size for cid in gt_cams},
    )
    assert isinstance(rig, MultiCameraCalibration)
    for cid, gt_cam in gt_cams.items():
        np.testing.assert_allclose(rig.cameras[cid].R, gt_cam.R, atol=1e-3)
        np.testing.assert_allclose(rig.cameras[cid].t, gt_cam.t, atol=1e-3)


def test_calibrate_intrinsics_charuco() -> None:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board = cv2.aruco.CharucoBoard((5, 4), 0.04, 0.03, dictionary)
    chess_corners = np.asarray(board.getChessboardCorners(), dtype=np.float64)
    corner_ids = np.arange(len(chess_corners), dtype=np.int32)

    image_size = (1280, 720)
    K_true = np.array([[950.0, 0.0, 640.0], [0.0, 950.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D_true = np.zeros(5, dtype=np.float64)

    poses = [
        (_rotation_x(0.18) @ _rotation_y(-0.15), np.array([-0.1, -0.05, 1.2])),
        (_rotation_x(-0.2) @ _rotation_y(0.22), np.array([0.05, 0.05, 1.3])),
        (_rotation_x(0.12) @ _rotation_y(0.25), np.array([-0.08, 0.06, 1.15])),
        (_rotation_x(-0.16) @ _rotation_y(-0.2), np.array([0.08, -0.06, 1.35])),
        (_rotation_x(0.22) @ _rotation_y(0.05), np.array([0.0, 0.0, 1.25])),
    ]

    all_corners: list[np.ndarray] = []
    all_ids: list[np.ndarray] = []
    for R_b, t_b in poses:
        pts_cam = (R_b @ chess_corners.T).T + t_b
        cam = CameraCalibration("c", "c", 1280, 720, K_true, D_true, np.eye(3), np.zeros(3))
        uv = project_points(pts_cam, cam, use_distortion=False)
        all_corners.append(uv.astype(np.float32))
        all_ids.append(corner_ids)

    K_est, D_est, rms = calibrate_intrinsics_charuco(all_corners, all_ids, board, image_size)
    assert rms < 0.05
    np.testing.assert_allclose(K_est, K_true, rtol=1e-2, atol=5.0)
    assert D_est.ndim == 1 and D_est.shape[0] >= 4


def test_multiview_video_capture_adapter_reads_3_cameras_and_controls_rate(tmp_path: Path) -> None:
    clips = {
        "cam_0": tmp_path / "cam0.avi",
        "cam_1": tmp_path / "cam1.avi",
        "cam_2": tmp_path / "cam2.mp4",
    }
    _write_synthetic_video(clips["cam_0"], fourcc="MJPG", fps=30.0, frame_count=12, color_offset=0)
    _write_synthetic_video(clips["cam_1"], fourcc="MJPG", fps=30.0, frame_count=12, color_offset=30)
    _write_synthetic_video(clips["cam_2"], fourcc="mp4v", fps=30.0, frame_count=12, color_offset=60)

    adapter = MultiViewVideoCaptureAdapter()
    offsets = {"cam_0": 1_000_000, "cam_1": 2_000_000, "cam_2": 3_000_000}

    result = adapter.capture_videos(clips, start_timestamps_ns=offsets)
    assert set(result.keys()) == {"cam_0", "cam_1", "cam_2"}
    for cam_id, packets in result.items():
        assert len(packets) == 12
        assert packets[0].timestamp_ns == offsets[cam_id]
        for idx, pkt in enumerate(packets):
            assert pkt.camera_id == cam_id
            assert pkt.sequence_number == idx
            assert pkt.synthetic is False
            assert pkt.anonymized is False
            assert isinstance(pkt.payload, np.ndarray)
            assert pkt.payload.shape == (72, 96, 3)
        timestamps = [pkt.timestamp_ns for pkt in packets]
        assert all(b > a for a, b in zip(timestamps, timestamps[1:]))

    # Verify max_frames and target_fps downsampling
    downsampled = adapter.capture_videos(clips, max_frames=4, target_fps=15.0)
    for packets in downsampled.values():
        assert len(packets) == 4
        deltas = [b.timestamp_ns - a.timestamp_ns for a, b in zip(packets, packets[1:])]
        assert all(abs(d - 66_666_667) < 2_000_000 for d in deltas)

    # Single-view helper works and multi-view rejects < 2 streams
    single = adapter.capture_single_video("cam_0", clips["cam_0"], max_frames=3)
    assert len(single) == 3

    with pytest.raises(ValueError):
        adapter.capture_videos({"cam_0": clips["cam_0"]})
