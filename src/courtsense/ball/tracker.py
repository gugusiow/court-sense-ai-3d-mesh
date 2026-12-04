"""Multi-view 3D basketball triangulation and ballistic trajectory fitting."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import numpy as np

from courtsense.ball.detector import BallDetector2D, ColorCircleBallDetector
from courtsense.capture.calibration import (
    epipolar_distance,
    project_points,
    triangulate_point_multiview,
)
from courtsense.domain.models import (
    BallDetection2D,
    BallTrajectory3D,
    CameraCalibration,
    MultiCameraCalibration,
    MultiViewFrameGroup,
)
from courtsense.errors import CalibrationError, ValidationError

_MAX_CANDIDATES_PER_VIEW = 8
_RANSAC_MAX_HYPOTHESES = 300
_RANSAC_INLIER_THRESHOLD_M = 0.15
_MAX_BALLISTIC_SPEED_MPS = 40.0


def _positive_depth_in_views(
    point_3d: np.ndarray,
    view_ids: Sequence[str],
    calibration: MultiCameraCalibration,
) -> bool:
    for cam_id in view_ids:
        cam = calibration.cameras[cam_id]
        cam_pt = np.asarray(cam.R, dtype=np.float64) @ point_3d + np.asarray(
            cam.t, dtype=np.float64
        ).reshape(3)
        if float(cam_pt[2]) <= 0.0:
            return False
    return True


def _point_2d(det: BallDetection2D) -> np.ndarray:
    return np.array(det.center_px, dtype=np.float64)


def _select_best_frame_triangulation(
    frame_dets: dict[str, list[BallDetection2D]],
    calibration: MultiCameraCalibration,
    *,
    epipolar_threshold_px: float,
    max_reproj_error_px: float,
) -> tuple[np.ndarray, float] | None:
    usable_cams = sorted(
        cam_id for cam_id, dets in frame_dets.items() if dets and cam_id in calibration.cameras
    )
    if len(usable_cams) < 2:
        return None

    trimmed: dict[str, list[BallDetection2D]] = {
        cam_id: sorted(frame_dets[cam_id], key=lambda d: d.confidence, reverse=True)[
            :_MAX_CANDIDATES_PER_VIEW
        ]
        for cam_id in usable_cams
    }

    best_score: tuple[int, float, float] | None = None
    best_result: tuple[np.ndarray, float] | None = None

    for cam_a, cam_b in combinations(usable_cams, 2):
        cal_a: CameraCalibration = calibration.cameras[cam_a]
        cal_b: CameraCalibration = calibration.cameras[cam_b]

        for det_a in trimmed[cam_a]:
            pt_a = _point_2d(det_a)
            for det_b in trimmed[cam_b]:
                pt_b = _point_2d(det_b)
                try:
                    if float(epipolar_distance(pt_a, pt_b, cal_a, cal_b)) > epipolar_threshold_px:
                        continue
                    seed_obs = {cam_a: det_a.center_px, cam_b: det_b.center_px}
                    seed_pt, seed_err = triangulate_point_multiview(seed_obs, calibration)
                except CalibrationError:
                    continue
                seed_pt = np.asarray(seed_pt, dtype=np.float64).reshape(3)
                seed_err = float(seed_err)
                if not np.all(np.isfinite(seed_pt)) or not np.isfinite(seed_err):
                    continue
                if seed_err > max_reproj_error_px * 1.5:
                    continue
                if not _positive_depth_in_views(seed_pt, (cam_a, cam_b), calibration):
                    continue

                matched: dict[str, BallDetection2D] = {cam_a: det_a, cam_b: det_b}
                for cam_c in usable_cams:
                    if cam_c in matched:
                        continue
                    cal_c = calibration.cameras[cam_c]
                    try:
                        proj_c = np.asarray(
                            project_points(seed_pt[None, :], cal_c, use_distortion=True),
                            dtype=np.float64,
                        ).reshape(-1, 2)[0]
                    except CalibrationError:
                        continue
                    best_det_c: BallDetection2D | None = None
                    best_proj_dist = float("inf")
                    for det_c in trimmed[cam_c]:
                        pt_c = _point_2d(det_c)
                        try:
                            if float(epipolar_distance(pt_a, pt_c, cal_a, cal_c)) > epipolar_threshold_px:
                                continue
                            if float(epipolar_distance(pt_b, pt_c, cal_b, cal_c)) > epipolar_threshold_px:
                                continue
                        except CalibrationError:
                            continue
                        dist_c = float(np.linalg.norm(pt_c - proj_c))
                        if dist_c <= max_reproj_error_px * 1.5 and dist_c < best_proj_dist:
                            best_proj_dist = dist_c
                            best_det_c = det_c
                    if best_det_c is not None:
                        matched[cam_c] = best_det_c

                candidate_sets = [matched]
                if len(matched) > 2:
                    candidate_sets.append({cam_a: det_a, cam_b: det_b})

                for cand in candidate_sets:
                    obs = {c: d.center_px for c, d in cand.items()}
                    try:
                        pt_3d, reproj_err = triangulate_point_multiview(obs, calibration)
                    except CalibrationError:
                        continue
                    pt_3d = np.asarray(pt_3d, dtype=np.float64).reshape(3)
                    reproj_err = float(reproj_err)
                    if not np.all(np.isfinite(pt_3d)) or not np.isfinite(reproj_err):
                        continue
                    if reproj_err > max_reproj_error_px:
                        continue
                    if not _positive_depth_in_views(pt_3d, tuple(cand.keys()), calibration):
                        continue

                    mean_conf = float(np.mean([d.confidence for d in cand.values()]))
                    score = (len(cand), -reproj_err, mean_conf)
                    if best_score is None or score > best_score:
                        best_score = score
                        best_result = (pt_3d, reproj_err)
                    if len(cand) > 2:
                        break

    return best_result


def _fit_ballistic_ols(
    t_s: np.ndarray,
    positions_m: np.ndarray,
    *,
    up_axis: int,
    gravity_mps2: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit x(t)=x0+vx*t, z(t)=z0+vz*t, up(t)=u0+vu*t - 0.5*g*t^2 via least squares."""
    design = np.column_stack([np.ones(len(t_s), dtype=np.float64), t_s])

    p0 = np.zeros(3, dtype=np.float64)
    v0 = np.zeros(3, dtype=np.float64)
    for axis in range(3):
        target = positions_m[:, axis]
        if axis == up_axis:
            target = target + 0.5 * gravity_mps2 * (t_s ** 2)
        coeffs, *_ = np.linalg.lstsq(design, target, rcond=None)
        p0[axis] = float(coeffs[0])
        v0[axis] = float(coeffs[1])
    return p0, v0


def _fit_ballistic_from_indices(
    t_s: np.ndarray,
    positions_m: np.ndarray,
    indices: np.ndarray,
    *,
    up_axis: int,
    gravity_mps2: float,
) -> tuple[np.ndarray, np.ndarray]:
    return _fit_ballistic_ols(
        t_s[indices],
        positions_m[indices],
        up_axis=up_axis,
        gravity_mps2=gravity_mps2,
    )


def _evaluate_ballistic_positions(
    t_s: np.ndarray,
    p0: np.ndarray,
    v0: np.ndarray,
    *,
    up_axis: int,
    gravity_mps2: float,
) -> np.ndarray:
    pred = p0[None, :] + t_s[:, None] * v0[None, :]
    pred[:, up_axis] -= 0.5 * gravity_mps2 * (t_s ** 2)
    return pred


def _ransac_ballistic_inliers(
    timestamps_ns: np.ndarray,
    positions_m: np.ndarray,
    triangulated_mask: np.ndarray,
    *,
    up_axis: int,
    gravity_mps2: float,
    inlier_threshold_m: float = _RANSAC_INLIER_THRESHOLD_M,
) -> tuple[np.ndarray, float | None]:
    tri_idx = np.flatnonzero(triangulated_mask)
    n_tri = len(tri_idx)
    if n_tri == 0:
        return np.zeros(len(timestamps_ns), dtype=bool), None
    if n_tri == 1:
        out_mask = np.zeros(len(timestamps_ns), dtype=bool)
        out_mask[tri_idx[0]] = True
        return out_mask, None

    t_tri = (timestamps_ns[tri_idx] - timestamps_ns[tri_idx[0]]).astype(np.float64) * 1e-9
    pos_tri = positions_m[tri_idx]

    if n_tri == 2:
        dt = float(t_tri[1] - t_tri[0])
        if dt <= 0.0:
            return triangulated_mask.copy(), None
        p0, v0 = _fit_ballistic_from_indices(
            t_tri, pos_tri, np.array([0, 1]), up_axis=up_axis, gravity_mps2=gravity_mps2
        )
        if np.linalg.norm(v0) > _MAX_BALLISTIC_SPEED_MPS:
            return np.zeros(len(timestamps_ns), dtype=bool), None
        return triangulated_mask.copy(), 0.0

    all_pairs = [(i, j) for i in range(n_tri) for j in range(i + 1, n_tri) if t_tri[j] > t_tri[i]]
    if not all_pairs:
        return triangulated_mask.copy(), None

    if len(all_pairs) > _RANSAC_MAX_HYPOTHESES:
        rng = np.random.default_rng(0)
        chosen = rng.choice(len(all_pairs), size=_RANSAC_MAX_HYPOTHESES, replace=False)
        candidate_pairs = [all_pairs[int(k)] for k in chosen]
    else:
        candidate_pairs = all_pairs

    best_score: tuple[int, float] | None = None
    best_inliers: np.ndarray | None = None

    for i, j in candidate_pairs:
        dt = float(t_tri[j] - t_tri[i])
        if dt < 1e-4:
            continue
        pair_idx = np.array([i, j], dtype=np.intp)
        p0, v0 = _fit_ballistic_from_indices(
            t_tri, pos_tri, pair_idx, up_axis=up_axis, gravity_mps2=gravity_mps2
        )
        if float(np.linalg.norm(v0)) > _MAX_BALLISTIC_SPEED_MPS:
            continue

        pred = _evaluate_ballistic_positions(
            t_tri, p0, v0, up_axis=up_axis, gravity_mps2=gravity_mps2
        )
        dists = np.linalg.norm(pred - pos_tri, axis=1)
        inliers = dists <= inlier_threshold_m
        count = int(np.sum(inliers))
        if count < 2:
            continue
        sse = float(np.sum(dists[inliers] ** 2))
        score = (count, -sse)
        if best_score is None or score > best_score:
            best_score = score
            best_inliers = inliers

    if best_inliers is None:
        return np.zeros(len(timestamps_ns), dtype=bool), None

    inlier_local = np.flatnonzero(best_inliers)
    p0, v0 = _fit_ballistic_from_indices(
        t_tri, pos_tri, inlier_local, up_axis=up_axis, gravity_mps2=gravity_mps2
    )
    pred = _evaluate_ballistic_positions(
        t_tri, p0, v0, up_axis=up_axis, gravity_mps2=gravity_mps2
    )
    dists = np.linalg.norm(pred - pos_tri, axis=1)
    refined_inliers = dists <= inlier_threshold_m
    if int(np.sum(refined_inliers)) >= 2 and not np.array_equal(refined_inliers, best_inliers):
        inlier_local = np.flatnonzero(refined_inliers)
        p0, v0 = _fit_ballistic_from_indices(
            t_tri, pos_tri, inlier_local, up_axis=up_axis, gravity_mps2=gravity_mps2
        )
        pred = _evaluate_ballistic_positions(
            t_tri, p0, v0, up_axis=up_axis, gravity_mps2=gravity_mps2
        )
        dists = np.linalg.norm(pred - pos_tri, axis=1)
    else:
        refined_inliers = best_inliers

    final_mask = np.zeros(len(timestamps_ns), dtype=bool)
    final_mask[tri_idx[refined_inliers]] = True
    fit_residual_m = float(np.sqrt(np.mean(dists[refined_inliers] ** 2)))
    return final_mask, fit_residual_m


def track_ball_3d(
    groups: Sequence[MultiViewFrameGroup],
    calibration: MultiCameraCalibration,
    *,
    detections_by_frame: list[dict[str, list[BallDetection2D]]] | None = None,
    detector: BallDetector2D | None = None,
    epipolar_threshold_px: float = 15.0,
    max_reproj_error_px: float = 20.0,
    up_axis: int = 1,
    gravity_mps2: float = 9.80665,
) -> BallTrajectory3D:
    """Triangulate multi-view 2D ball detections and filter 3D outliers with ballistic RANSAC."""
    if up_axis not in (0, 1, 2):
        raise ValidationError("up_axis must be 0, 1, or 2")
    if epipolar_threshold_px <= 0.0 or max_reproj_error_px <= 0.0:
        raise ValidationError("epipolar_threshold_px and max_reproj_error_px must be positive")
    if gravity_mps2 < 0.0:
        raise ValidationError("gravity_mps2 must be non-negative")

    n_frames = len(groups)
    if detections_by_frame is not None and len(detections_by_frame) != n_frames:
        raise ValidationError("detections_by_frame length must match groups length")

    if n_frames == 0:
        return BallTrajectory3D(
            timestamps_ns=np.zeros(0, dtype=np.int64),
            positions_m=np.zeros((0, 3), dtype=np.float64),
            validity_mask=np.zeros(0, dtype=bool),
            reprojection_errors_px=np.zeros(0, dtype=np.float64),
        )

    active_detector = detector or ColorCircleBallDetector()
    timestamps_ns = np.array([g.timestamp_ns for g in groups], dtype=np.int64)
    positions_m = np.full((n_frames, 3), np.nan, dtype=np.float64)
    triangulated_mask = np.zeros(n_frames, dtype=bool)
    reprojection_errors_px = np.full(n_frames, np.nan, dtype=np.float64)

    for idx, group in enumerate(groups):
        if detections_by_frame is not None:
            frame_dets = detections_by_frame[idx]
        else:
            frame_dets = {}
            for cam_id, packet in group.frames.items():
                if isinstance(packet.payload, np.ndarray):
                    frame_dets[cam_id] = active_detector.detect(
                        packet.payload,
                        cam_id,
                        group.group_index,
                        group.timestamp_ns,
                    )
                else:
                    frame_dets[cam_id] = []

        match = _select_best_frame_triangulation(
            frame_dets,
            calibration,
            epipolar_threshold_px=epipolar_threshold_px,
            max_reproj_error_px=max_reproj_error_px,
        )
        if match is not None:
            pt_3d, reproj_err = match
            positions_m[idx] = pt_3d
            reprojection_errors_px[idx] = reproj_err
            triangulated_mask[idx] = True

    validity_mask, fit_residual_m = _ransac_ballistic_inliers(
        timestamps_ns,
        positions_m,
        triangulated_mask,
        up_axis=up_axis,
        gravity_mps2=gravity_mps2,
    )

    valid_ratio = float(np.mean(validity_mask))
    if fit_residual_m is not None:
        fit_score = float(np.exp(-fit_residual_m / 0.10))
        confidence = float(np.clip(0.5 * valid_ratio + 0.5 * fit_score, 0.0, 1.0))
    else:
        confidence = 0.0

    return BallTrajectory3D(
        timestamps_ns=timestamps_ns,
        positions_m=positions_m,
        validity_mask=validity_mask,
        reprojection_errors_px=reprojection_errors_px,
        fit_residual_m=fit_residual_m,
        confidence=confidence,
    )
