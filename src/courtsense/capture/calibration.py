"""Multi-camera calibration, persistence, and multi-view geometry primitives."""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from courtsense.domain.models import CameraCalibration, MultiCameraCalibration
from courtsense.errors import CalibrationError

CALIBRATION_VERSION = "calibration-v1"
_ORTHONORMAL_ATOL = 1e-4


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _as_float64_array(value: Any, name: str, expected_shape: tuple[int, ...] | None = None) -> np.ndarray:
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise CalibrationError(f"{name} must be numeric") from exc

    if expected_shape is not None and arr.shape != expected_shape:
        raise CalibrationError(f"{name} must have shape {expected_shape}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise CalibrationError(f"{name} must contain only finite values")
    return arr


def validate_camera_calibration(camera: CameraCalibration) -> CameraCalibration:
    """Validate a single camera calibration and normalize array dtypes."""
    if not isinstance(camera.camera_id, str) or not camera.camera_id.strip():
        raise CalibrationError("camera_id must be a non-empty string")
    if not isinstance(camera.view_name, str) or not camera.view_name.strip():
        raise CalibrationError("view_name must be a non-empty string")
    if not _is_int(camera.width) or camera.width <= 0:
        raise CalibrationError(f"camera '{camera.camera_id}' width must be a positive integer")
    if not _is_int(camera.height) or camera.height <= 0:
        raise CalibrationError(f"camera '{camera.camera_id}' height must be a positive integer")

    K = _as_float64_array(camera.K, f"camera '{camera.camera_id}' K", (3, 3))
    if K[0, 0] <= 0.0 or K[1, 1] <= 0.0:
        raise CalibrationError(f"camera '{camera.camera_id}' K must have positive focal lengths")

    D = _as_float64_array(camera.D, f"camera '{camera.camera_id}' D")
    if D.ndim != 1 or D.shape[0] < 4:
        raise CalibrationError(
            f"camera '{camera.camera_id}' D must be 1D with length >= 4, got shape {D.shape}"
        )

    R = _as_float64_array(camera.R, f"camera '{camera.camera_id}' R", (3, 3))
    if not np.allclose(R.T @ R, np.eye(3, dtype=np.float64), atol=_ORTHONORMAL_ATOL):
        raise CalibrationError(f"camera '{camera.camera_id}' R must be orthonormal (R.T @ R != I)")
    det_r = float(np.linalg.det(R))
    if not np.isclose(det_r, 1.0, atol=_ORTHONORMAL_ATOL):
        raise CalibrationError(
            f"camera '{camera.camera_id}' R must be a proper rotation with det(R) == +1, got {det_r:.6f}"
        )

    t = _as_float64_array(camera.t, f"camera '{camera.camera_id}' t", (3,))

    return CameraCalibration(
        camera_id=camera.camera_id,
        view_name=camera.view_name,
        width=camera.width,
        height=camera.height,
        K=K,
        D=D,
        R=R,
        t=t,
    )


def validate_calibration(calibration: MultiCameraCalibration) -> MultiCameraCalibration:
    """Validate a multi-camera calibration rig."""
    if calibration.calibration_version != CALIBRATION_VERSION:
        raise CalibrationError(
            f"Unsupported calibration_version '{calibration.calibration_version}', "
            f"expected '{CALIBRATION_VERSION}'"
        )
    if not isinstance(calibration.world_frame, str) or not calibration.world_frame.strip():
        raise CalibrationError("world_frame must be a non-empty string")
    if not isinstance(calibration.units, str) or not calibration.units.strip():
        raise CalibrationError("units must be a non-empty string")
    if len(calibration.cameras) < 2:
        raise CalibrationError(f"Multi-camera calibration requires at least 2 cameras, got {len(calibration.cameras)}")
    if calibration.reference_camera_id not in calibration.cameras:
        raise CalibrationError(
            f"reference_camera_id '{calibration.reference_camera_id}' not found in cameras"
        )

    validated_cameras: dict[str, CameraCalibration] = {}
    for key_id, cam in calibration.cameras.items():
        if key_id != cam.camera_id:
            raise CalibrationError(
                f"Camera map key '{key_id}' does not match camera_id '{cam.camera_id}'"
            )
        validated_cameras[key_id] = validate_camera_calibration(cam)

    return MultiCameraCalibration(
        cameras=validated_cameras,
        reference_camera_id=calibration.reference_camera_id,
        world_frame=calibration.world_frame,
        units=calibration.units,
        calibration_version=calibration.calibration_version,
    )


def _parse_camera_entry(raw: Mapping[str, Any], expected_id: str | None = None) -> CameraCalibration:
    if not isinstance(raw, Mapping):
        raise CalibrationError("Each camera entry must be a JSON object")

    camera_id = raw.get("camera_id", expected_id)
    if expected_id is not None and "camera_id" in raw and raw["camera_id"] != expected_id:
        raise CalibrationError(f"Camera key '{expected_id}' does not match camera_id '{raw['camera_id']}'")

    required_keys = ("view_name", "width", "height", "K", "D", "R", "t")
    for key in required_keys:
        if key not in raw:
            raise CalibrationError(f"Missing required camera field '{key}'")

    return validate_camera_calibration(
        CameraCalibration(
            camera_id=camera_id,
            view_name=raw["view_name"],
            width=raw["width"],
            height=raw["height"],
            K=np.asarray(raw["K"]),
            D=np.asarray(raw["D"]),
            R=np.asarray(raw["R"]),
            t=np.asarray(raw["t"]),
        )
    )


def load_calibration(path: str | Path) -> MultiCameraCalibration:
    """Load and validate a calibration-v1 JSON file."""
    file_path = Path(path)
    try:
        raw_text = file_path.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        raise CalibrationError(f"Failed to read calibration file '{file_path}': {exc}") from exc

    if not isinstance(payload, Mapping):
        raise CalibrationError("Calibration JSON root must be an object")

    version = payload.get("calibration_version")
    if version != CALIBRATION_VERSION:
        raise CalibrationError(f"Unsupported calibration_version '{version}', expected '{CALIBRATION_VERSION}'")

    raw_cameras = payload.get("cameras")
    cameras: dict[str, CameraCalibration] = {}
    if isinstance(raw_cameras, list):
        for entry in raw_cameras:
            cam = _parse_camera_entry(entry)
            if cam.camera_id in cameras:
                raise CalibrationError(f"Duplicate camera_id '{cam.camera_id}' in cameras list")
            cameras[cam.camera_id] = cam
    elif isinstance(raw_cameras, Mapping):
        for key_id, entry in raw_cameras.items():
            if not isinstance(key_id, str):
                raise CalibrationError("Camera keys must be strings")
            cam = _parse_camera_entry(entry, expected_id=key_id)
            cameras[cam.camera_id] = cam
    else:
        raise CalibrationError("'cameras' must be a list or object mapping camera_id to camera data")

    reference_camera_id = payload.get("reference_camera_id")
    if not isinstance(reference_camera_id, str):
        raise CalibrationError("'reference_camera_id' must be a string")

    calibration = MultiCameraCalibration(
        cameras=cameras,
        reference_camera_id=reference_camera_id,
        world_frame=payload.get("world_frame", "reference_camera"),
        units=payload.get("units", "metres"),
        calibration_version=version,
    )
    return validate_calibration(calibration)


def save_calibration(calibration: MultiCameraCalibration, path: str | Path) -> None:
    """Validate and save a multi-camera calibration to calibration-v1 JSON."""
    validated = validate_calibration(calibration)
    payload = {
        "calibration_version": validated.calibration_version,
        "reference_camera_id": validated.reference_camera_id,
        "world_frame": validated.world_frame,
        "units": validated.units,
        "cameras": [
            {
                "camera_id": cam.camera_id,
                "view_name": cam.view_name,
                "width": int(cam.width),
                "height": int(cam.height),
                "K": cam.K.tolist(),
                "D": cam.D.tolist(),
                "R": cam.R.tolist(),
                "t": cam.t.tolist(),
            }
            for cam in validated.cameras.values()
        ],
    }
    file_path = Path(path)
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        raise CalibrationError(f"Failed to write calibration file '{file_path}': {exc}") from exc


def _validate_image_size(image_size: tuple[int, int]) -> tuple[int, int]:
    if len(image_size) != 2 or not _is_int(image_size[0]) or not _is_int(image_size[1]):
        raise CalibrationError(f"image_size must be a tuple of two integers (width, height), got {image_size}")
    width, height = int(image_size[0]), int(image_size[1])
    if width <= 0 or height <= 0:
        raise CalibrationError(f"image_size dimensions must be positive, got {image_size}")
    return width, height


def _is_board_size_spec(value: Any) -> bool:
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, np.ndarray))
        and len(value) == 2
        and _is_int(value[0])
        and _is_int(value[1])
    )


def _format_object_points_view(points: Any) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[1:] == (1, 3):
        arr = arr.reshape(-1, 3)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 4:
        raise CalibrationError(f"Each object_points view must have shape (N >= 4, 3), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise CalibrationError("object_points must contain only finite values")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _format_image_points_view(points: Any) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[1:] == (1, 2):
        arr = arr.reshape(-1, 2)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 4:
        raise CalibrationError(f"Each image_points view must have shape (N >= 4, 2), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise CalibrationError("image_points must contain only finite values")
    return np.ascontiguousarray(arr, dtype=np.float32)


def calibrate_intrinsics_checkerboard(
    object_points_or_board_size: Sequence[np.ndarray] | tuple[int, int],
    image_points: Sequence[np.ndarray],
    image_size: tuple[int, int],
    square_size_m: float = 0.025,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Calibrate camera intrinsics from checkerboard 2D-3D correspondences."""
    width, height = _validate_image_size(image_size)
    if len(image_points) == 0:
        raise CalibrationError("At least one calibration view is required")

    img_pts_list = [_format_image_points_view(pts) for pts in image_points]

    if _is_board_size_spec(object_points_or_board_size):
        cols, rows = int(object_points_or_board_size[0]), int(object_points_or_board_size[1])
        if cols < 2 or rows < 2:
            raise CalibrationError(f"Checkerboard dimensions must be >= 2, got {(cols, rows)}")
        if not np.isfinite(square_size_m) or square_size_m <= 0.0:
            raise CalibrationError(f"square_size_m must be positive, got {square_size_m}")
        grid = np.zeros((cols * rows, 3), dtype=np.float32)
        grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2).astype(np.float32) * float(square_size_m)
        expected_count = cols * rows
        for idx, pts in enumerate(img_pts_list):
            if pts.shape[0] != expected_count:
                raise CalibrationError(
                    f"View {idx} has {pts.shape[0]} corners, expected {expected_count} for board {(cols, rows)}"
                )
        obj_pts_list = [grid for _ in img_pts_list]
    else:
        if len(object_points_or_board_size) != len(img_pts_list):
            raise CalibrationError(
                f"object_points length ({len(object_points_or_board_size)}) must match "
                f"image_points length ({len(img_pts_list)})"
            )
        obj_pts_list = [_format_object_points_view(pts) for pts in object_points_or_board_size]
        for idx, (obj_pts, img_pts) in enumerate(zip(obj_pts_list, img_pts_list)):
            if obj_pts.shape[0] != img_pts.shape[0]:
                raise CalibrationError(
                    f"View {idx} point count mismatch: {obj_pts.shape[0]} object vs {img_pts.shape[0]} image"
                )

    try:
        rms, K, D, _, _ = cv2.calibrateCamera(obj_pts_list, img_pts_list, (width, height), None, None)
    except cv2.error as exc:
        raise CalibrationError(f"OpenCV checkerboard calibration failed: {exc}") from exc

    return (
        np.asarray(K, dtype=np.float64),
        np.asarray(D, dtype=np.float64).reshape(-1),
        float(rms),
    )


def calibrate_intrinsics_charuco(
    all_corners: Sequence[np.ndarray],
    all_ids: Sequence[np.ndarray],
    board: cv2.aruco.CharucoBoard,
    image_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Calibrate camera intrinsics from detected ChArUco corners and IDs."""
    width, height = _validate_image_size(image_size)
    if len(all_corners) == 0 or len(all_corners) != len(all_ids):
        raise CalibrationError("all_corners and all_ids must be non-empty sequences of equal length")

    obj_pts_list: list[np.ndarray] = []
    img_pts_list: list[np.ndarray] = []

    for corners, ids in zip(all_corners, all_ids):
        if corners is None or ids is None:
            continue
        corners_arr = np.asarray(corners, dtype=np.float32)
        ids_arr = np.asarray(ids, dtype=np.int32)
        if corners_arr.size == 0 or ids_arr.size == 0:
            continue
        corners_fmt = corners_arr.reshape(-1, 1, 2)
        ids_fmt = ids_arr.reshape(-1, 1)
        if corners_fmt.shape[0] != ids_fmt.shape[0]:
            raise CalibrationError(
                f"ChArUco corner count ({corners_fmt.shape[0]}) does not match id count ({ids_fmt.shape[0]})"
            )
        if corners_fmt.shape[0] < 4:
            continue
        if board.checkCharucoCornersCollinear(ids_fmt):
            continue
        obj_pts, img_pts = board.matchImagePoints(corners_fmt, ids_fmt)
        if obj_pts is None or img_pts is None or len(obj_pts) < 4:
            continue
        obj_pts_list.append(np.ascontiguousarray(obj_pts, dtype=np.float32).reshape(-1, 3))
        img_pts_list.append(np.ascontiguousarray(img_pts, dtype=np.float32).reshape(-1, 2))

    if not obj_pts_list:
        raise CalibrationError("No valid non-collinear ChArUco views with >= 4 corners available")

    try:
        rms, K, D, _, _ = cv2.calibrateCamera(obj_pts_list, img_pts_list, (width, height), None, None)
    except cv2.error as exc:
        raise CalibrationError(f"OpenCV ChArUco calibration failed: {exc}") from exc

    return (
        np.asarray(K, dtype=np.float64),
        np.asarray(D, dtype=np.float64).reshape(-1),
        float(rms),
    )


def _unpack_pair_correspondences(
    entry: Any,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    if isinstance(entry, Mapping):
        obj_raw = entry.get("object_points")
        img_a_raw = entry.get("image_points_a", entry.get("image_points_1"))
        img_b_raw = entry.get("image_points_b", entry.get("image_points_2"))
    elif isinstance(entry, Sequence) and not isinstance(entry, (str, bytes)) and len(entry) == 3:
        obj_raw, img_a_raw, img_b_raw = entry
    else:
        raise CalibrationError(
            "Each pairwise correspondence must be (object_points, image_points_a, image_points_b) "
            "or a dict with those keys"
        )

    if obj_raw is None or img_a_raw is None or img_b_raw is None:
        raise CalibrationError("Pairwise correspondence is missing object or image points")
    if not (len(obj_raw) == len(img_a_raw) == len(img_b_raw)) or len(obj_raw) == 0:
        raise CalibrationError("Pairwise correspondence point sequences must be non-empty and equal length")

    obj_list = [_format_object_points_view(v) for v in obj_raw]
    img_a_list = [_format_image_points_view(v) for v in img_a_raw]
    img_b_list = [_format_image_points_view(v) for v in img_b_raw]

    for idx, (o, a, b) in enumerate(zip(obj_list, img_a_list, img_b_list)):
        if not (o.shape[0] == a.shape[0] == b.shape[0]):
            raise CalibrationError(
                f"Stereo view {idx} point count mismatch: {o.shape[0]} vs {a.shape[0]} vs {b.shape[0]}"
            )
    return obj_list, img_a_list, img_b_list


def calibrate_multicamera_rig(
    camera_ids: Sequence[str],
    intrinsics_map: Mapping[str, tuple[np.ndarray, np.ndarray]],
    pairwise_correspondences: Mapping[tuple[str, str], Any],
    reference_camera_id: str,
    *,
    image_sizes: Mapping[str, tuple[int, int]] | None = None,
    view_names: Mapping[str, str] | None = None,
) -> MultiCameraCalibration:
    """Calibrate an N-camera rig by chaining pairwise stereo extrinsics into the reference camera frame."""
    ordered_ids = list(camera_ids)
    if len(ordered_ids) < 2:
        raise CalibrationError(f"At least 2 cameras are required, got {len(ordered_ids)}")
    if len(set(ordered_ids)) != len(ordered_ids):
        raise CalibrationError("Duplicate camera_ids are not allowed")
    if reference_camera_id not in ordered_ids:
        raise CalibrationError(f"reference_camera_id '{reference_camera_id}' not in camera_ids")

    parsed_intrinsics: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    resolved_sizes: dict[str, tuple[int, int]] = {}
    for cam_id in ordered_ids:
        if cam_id not in intrinsics_map:
            raise CalibrationError(f"Missing intrinsics for camera '{cam_id}'")
        K_raw, D_raw = intrinsics_map[cam_id]
        K = _as_float64_array(K_raw, f"camera '{cam_id}' K", (3, 3))
        if K[0, 0] <= 0.0 or K[1, 1] <= 0.0:
            raise CalibrationError(f"camera '{cam_id}' K must have positive focal lengths")
        D = _as_float64_array(D_raw, f"camera '{cam_id}' D")
        if D.ndim != 1 or D.shape[0] < 4:
            raise CalibrationError(f"camera '{cam_id}' D must be 1D with length >= 4")
        parsed_intrinsics[cam_id] = (K, D)

        if image_sizes is not None and cam_id in image_sizes:
            resolved_sizes[cam_id] = _validate_image_size(image_sizes[cam_id])
        else:
            inferred_w = max(1, int(round(2.0 * K[0, 2])))
            inferred_h = max(1, int(round(2.0 * K[1, 2])))
            resolved_sizes[cam_id] = (inferred_w, inferred_h)

    # Build undirected adjacency of available pairwise stereo observations.
    # Each entry stores (src_cam, dst_cam, raw_entry, reversed_flag).
    adjacency: dict[str, list[tuple[str, str, Any, bool]]] = {cam_id: [] for cam_id in ordered_ids}
    known_ids = set(ordered_ids)
    for pair_key, raw_corr in pairwise_correspondences.items():
        if not isinstance(pair_key, tuple) or len(pair_key) != 2:
            raise CalibrationError(f"Pair key must be (cam_a, cam_b), got {pair_key!r}")
        cam_a, cam_b = pair_key
        if cam_a not in known_ids or cam_b not in known_ids or cam_a == cam_b:
            raise CalibrationError(f"Invalid camera pair {pair_key!r}")
        adjacency[cam_a].append((cam_a, cam_b, raw_corr, False))
        adjacency[cam_b].append((cam_a, cam_b, raw_corr, True))

    extrinsics: dict[str, tuple[np.ndarray, np.ndarray]] = {
        reference_camera_id: (np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))
    }
    queue: deque[str] = deque([reference_camera_id])

    while queue:
        current = queue.popleft()
        R_cur, t_cur = extrinsics[current]
        for cam_a, cam_b, raw_corr, is_reversed in adjacency[current]:
            neighbor = cam_a if is_reversed else cam_b
            if neighbor in extrinsics:
                continue

            obj_list, img_a_list, img_b_list = _unpack_pair_correspondences(raw_corr)
            K_a, D_a = parsed_intrinsics[cam_a]
            K_b, D_b = parsed_intrinsics[cam_b]
            stereo_size = resolved_sizes[cam_a]

            try:
                _, _, _, _, _, R_ab, t_ab, _, _ = cv2.stereoCalibrate(
                    obj_list,
                    img_a_list,
                    img_b_list,
                    K_a.copy(),
                    D_a.copy(),
                    K_b.copy(),
                    D_b.copy(),
                    stereo_size,
                    flags=cv2.CALIB_FIX_INTRINSIC,
                )
            except cv2.error as exc:
                raise CalibrationError(f"OpenCV stereoCalibrate failed for pair ({cam_a}, {cam_b}): {exc}") from exc

            R_ab = np.asarray(R_ab, dtype=np.float64)
            t_ab = np.asarray(t_ab, dtype=np.float64).reshape(3)

            if is_reversed:
                # X_a = R_ab.T @ X_b - R_ab.T @ t_ab
                R_step = R_ab.T
                t_step = -R_ab.T @ t_ab
            else:
                # X_b = R_ab @ X_a + t_ab
                R_step = R_ab
                t_step = t_ab

            R_neighbor = R_step @ R_cur
            t_neighbor = R_step @ t_cur + t_step
            extrinsics[neighbor] = (R_neighbor, t_neighbor)
            queue.append(neighbor)

    missing = [cam_id for cam_id in ordered_ids if cam_id not in extrinsics]
    if missing:
        raise CalibrationError(
            f"Cameras {missing} are not connected to reference_camera_id '{reference_camera_id}' "
            "via pairwise_correspondences"
        )

    cameras: dict[str, CameraCalibration] = {}
    for cam_id in ordered_ids:
        K, D = parsed_intrinsics[cam_id]
        R, t = extrinsics[cam_id]
        width, height = resolved_sizes[cam_id]
        view_name = view_names[cam_id] if view_names is not None and cam_id in view_names else cam_id
        cameras[cam_id] = CameraCalibration(
            camera_id=cam_id,
            view_name=view_name,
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
            reference_camera_id=reference_camera_id,
            world_frame="reference_camera",
            units="metres",
            calibration_version=CALIBRATION_VERSION,
        )
    )


def projection_matrix(camera: CameraCalibration) -> np.ndarray:
    """Return the 3x4 pinhole projection matrix P = K [R | t]."""
    K = _as_float64_array(camera.K, f"camera '{camera.camera_id}' K", (3, 3))
    R = _as_float64_array(camera.R, f"camera '{camera.camera_id}' R", (3, 3))
    t = _as_float64_array(camera.t, f"camera '{camera.camera_id}' t", (3,)).reshape(3, 1)
    return np.asarray(K @ np.hstack([R, t]), dtype=np.float64)


def project_points(
    points_3d: np.ndarray,
    camera: CameraCalibration,
    use_distortion: bool = True,
) -> np.ndarray:
    """Project [..., 3] world 3D points into [..., 2] pixel coordinates."""
    pts = np.asarray(points_3d, dtype=np.float64)
    if pts.ndim == 0 or pts.shape[-1] != 3:
        raise CalibrationError(f"points_3d must have shape [..., 3], got {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise CalibrationError("points_3d must contain only finite values")

    out_shape = pts.shape[:-1] + (2,)
    pts_flat = pts.reshape(-1, 3)
    if pts_flat.shape[0] == 0:
        return np.empty(out_shape, dtype=np.float64)

    K = _as_float64_array(camera.K, f"camera '{camera.camera_id}' K", (3, 3))
    R = _as_float64_array(camera.R, f"camera '{camera.camera_id}' R", (3, 3))
    t = _as_float64_array(camera.t, f"camera '{camera.camera_id}' t", (3,))

    if use_distortion:
        D = _as_float64_array(camera.D, f"camera '{camera.camera_id}' D")
        rvec, _ = cv2.Rodrigues(R)
        projected, _ = cv2.projectPoints(pts_flat, rvec, t.reshape(3, 1), K, D)
        uv = np.asarray(projected, dtype=np.float64).reshape(-1, 2)
    else:
        P = K @ np.hstack([R, t.reshape(3, 1)])
        homog = pts_flat @ P[:, :3].T + P[:, 3]
        depths = homog[:, 2]
        if np.any(np.abs(depths) < 1e-12):
            raise CalibrationError("Cannot project point lying on camera principal plane (depth ~ 0)")
        uv = homog[:, :2] / depths[:, np.newaxis]

    return uv.reshape(out_shape)


def _undistort_pixel_normalized(
    pt: tuple[float, float],
    camera: CameraCalibration,
    undistort: bool,
) -> tuple[float, float]:
    u, v = float(pt[0]), float(pt[1])
    K = camera.K
    if undistort:
        pts_in = np.array([[[u, v]]], dtype=np.float64)
        norm = cv2.undistortPoints(pts_in, K, camera.D)
        x_n, y_n = float(norm[0, 0, 0]), float(norm[0, 0, 1])
        return x_n, y_n
    homog = np.linalg.solve(K, np.array([u, v, 1.0], dtype=np.float64))
    return float(homog[0] / homog[2]), float(homog[1] / homog[2])


def triangulate_point_multiview(
    observations: dict[str, tuple[float, float]],
    calibration: MultiCameraCalibration,
    weights: dict[str, float] | None = None,
    undistort: bool = True,
) -> tuple[np.ndarray, float]:
    """Triangulate a 3D world point across N >= 2 calibrated views via weighted linear DLT."""
    valid_obs: list[tuple[CameraCalibration, np.ndarray, float]] = []
    for cam_id, pt in observations.items():
        cam = calibration.cameras.get(cam_id)
        if cam is None:
            continue
        if len(pt) != 2:
            continue
        u, v = float(pt[0]), float(pt[1])
        if not (np.isfinite(u) and np.isfinite(v)):
            continue
        weight = 1.0 if weights is None else float(weights.get(cam_id, 1.0))
        if not np.isfinite(weight) or weight <= 0.0:
            continue
        valid_obs.append((cam, np.array([u, v], dtype=np.float64), weight))

    if len(valid_obs) < 2:
        raise CalibrationError(
            f"Triangulation requires at least 2 valid camera observations, got {len(valid_obs)}"
        )

    rows: list[np.ndarray] = []
    for cam, obs_uv, weight in valid_obs:
        x_n, y_n = _undistort_pixel_normalized((obs_uv[0], obs_uv[1]), cam, undistort=undistort)
        extrinsic = np.hstack([cam.R, cam.t.reshape(3, 1)])
        scale = float(np.sqrt(weight))
        rows.append(scale * (x_n * extrinsic[2, :] - extrinsic[0, :]))
        rows.append(scale * (y_n * extrinsic[2, :] - extrinsic[1, :]))

    design = np.vstack(rows)
    _, _, vt = np.linalg.svd(design)
    homog_point = vt[-1]
    if abs(float(homog_point[3])) < 1e-12:
        raise CalibrationError("Degenerate triangulation: homogeneous scale is near zero")

    point_3d = np.asarray(homog_point[:3] / homog_point[3], dtype=np.float64)

    errors_px: list[float] = []
    for cam, obs_uv, _ in valid_obs:
        reproj_uv = project_points(point_3d, cam, use_distortion=undistort)
        errors_px.append(float(np.linalg.norm(reproj_uv - obs_uv)))

    return point_3d, float(np.mean(errors_px))


def _skew(vec: np.ndarray) -> np.ndarray:
    vx, vy, vz = float(vec[0]), float(vec[1]), float(vec[2])
    return np.array(
        [
            [0.0, -vz, vy],
            [vz, 0.0, -vx],
            [-vy, vx, 0.0],
        ],
        dtype=np.float64,
    )


def epipolar_distance(
    pt_a: tuple[float, float],
    pt_b: tuple[float, float],
    cam_a: CameraCalibration,
    cam_b: CameraCalibration,
) -> float:
    """Compute symmetric point-to-epipolar-line distance in pixels between two calibrated views."""
    if len(pt_a) != 2 or len(pt_b) != 2:
        raise CalibrationError("pt_a and pt_b must be 2D pixel coordinates")
    ua, va = float(pt_a[0]), float(pt_a[1])
    ub, vb = float(pt_b[0]), float(pt_b[1])
    if not (np.isfinite(ua) and np.isfinite(va) and np.isfinite(ub) and np.isfinite(vb)):
        raise CalibrationError("pt_a and pt_b must contain finite coordinates")

    K_a = _as_float64_array(cam_a.K, f"camera '{cam_a.camera_id}' K", (3, 3))
    K_b = _as_float64_array(cam_b.K, f"camera '{cam_b.camera_id}' K", (3, 3))
    R_a = _as_float64_array(cam_a.R, f"camera '{cam_a.camera_id}' R", (3, 3))
    R_b = _as_float64_array(cam_b.R, f"camera '{cam_b.camera_id}' R", (3, 3))
    t_a = _as_float64_array(cam_a.t, f"camera '{cam_a.camera_id}' t", (3,))
    t_b = _as_float64_array(cam_b.t, f"camera '{cam_b.camera_id}' t", (3,))
    D_a = _as_float64_array(cam_a.D, f"camera '{cam_a.camera_id}' D")
    D_b = _as_float64_array(cam_b.D, f"camera '{cam_b.camera_id}' D")

    R_ab = R_b @ R_a.T
    t_ab = t_b - R_ab @ t_a
    if float(np.linalg.norm(t_ab)) < 1e-12:
        raise CalibrationError("Cameras have near-zero baseline; epipolar distance is undefined")

    E = _skew(t_ab) @ R_ab
    F = np.linalg.inv(K_b).T @ E @ np.linalg.inv(K_a)

    # Undistort into each camera's pinhole pixel frame so F applies accurately even with non-zero D.
    undist_a = cv2.undistortPoints(np.array([[[ua, va]]], dtype=np.float64), K_a, D_a, P=K_a)[0, 0]
    undist_b = cv2.undistortPoints(np.array([[[ub, vb]]], dtype=np.float64), K_b, D_b, P=K_b)[0, 0]

    x_a = np.array([float(undist_a[0]), float(undist_a[1]), 1.0], dtype=np.float64)
    x_b = np.array([float(undist_b[0]), float(undist_b[1]), 1.0], dtype=np.float64)

    line_b = F @ x_a
    line_a = F.T @ x_b

    norm_b = float(np.hypot(line_b[0], line_b[1]))
    norm_a = float(np.hypot(line_a[0], line_a[1]))

    dist_b = abs(float(x_b @ line_b)) / norm_b if norm_b >= 1e-12 else 0.0
    dist_a = abs(float(x_a @ line_a)) / norm_a if norm_a >= 1e-12 else 0.0
    return 0.5 * (dist_a + dist_b)
