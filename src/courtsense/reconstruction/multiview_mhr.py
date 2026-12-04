"""Calibrated multi-view shared-MHR 3D human mesh reconstruction."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import cv2
import numpy as np

from courtsense.capture.calibration import (
    project_points,
    triangulate_point_multiview,
    validate_calibration,
)
from courtsense.domain.models import (
    CameraCalibration,
    MultiCameraCalibration,
    MultiViewFrameGroup,
    Provenance,
    ReconstructionSequence,
)
from courtsense.errors import CalibrationError, ReconstructionError, ValidationError
from courtsense.privacy.anonymizer import ensure_anonymized
from courtsense.reconstruction.sam3d_body import (
    BASE_BONE_SPECS,
    CANONICAL_JOINT_NAMES,
    DEFAULT_RESTING_JOINTS_Y_UP,
    _try_load_torchscript_mhr,
    skin_parametric_body_mesh,
)

# Symmetric left/right bone index pairs in BASE_BONE_SPECS.
_SYMMETRIC_BONE_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1),    # pelvis -> left/right hip
    (2, 3),    # hip -> knee
    (4, 5),    # knee -> ankle
    (8, 9),    # neck -> shoulder
    (10, 11),  # shoulder -> elbow
    (12, 13),  # elbow -> wrist
)

_NUM_BASE_JOINTS = 15
_IDENTITY_DIM = 45
_MODEL_PARAMS_DIM = 45


@runtime_checkable
class MultiViewReconstructionAdapter(Protocol):
    """Protocol for calibrated multi-view 3D body reconstruction adapters."""

    def reconstruct_multiview(
        self,
        groups: Sequence[MultiViewFrameGroup],
        calibration: MultiCameraCalibration,
        sequence_id: str,
        *,
        keypoints_2d_by_group: list[dict[str, tuple[np.ndarray, np.ndarray]]] | None = None,
        silhouettes_by_group: list[dict[str, np.ndarray]] | None = None,
    ) -> ReconstructionSequence: ...


def _temporal_ridge_smooth(
    trajectory: np.ndarray,
    weights: np.ndarray,
    smooth_weight: float,
) -> np.ndarray:
    """Apply zero-phase second-difference ridge smoothing to a ``[T, 3]`` trajectory."""
    num_frames = trajectory.shape[0]
    if num_frames < 3 or smooth_weight <= 0.0:
        return trajectory.copy()

    d2 = np.zeros((num_frames - 2, num_frames), dtype=np.float64)
    idx = np.arange(num_frames - 2)
    d2[idx, idx] = 1.0
    d2[idx, idx + 1] = -2.0
    d2[idx, idx + 2] = 1.0

    w_diag = np.diag(np.maximum(weights, 1e-3))
    system = w_diag + smooth_weight * (d2.T @ d2)
    rhs = w_diag @ trajectory
    return np.linalg.solve(system, rhs)


def _interpolate_missing_joints(
    raw_joints: np.ndarray,
    raw_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fill missing triangulated joints via temporal linear interpolation and kinematic fallback."""
    num_frames, num_joints, _ = raw_joints.shape
    filled = raw_joints.copy()
    valid = raw_valid.copy()

    for j in range(num_joints):
        valid_indices = np.flatnonzero(valid[:, j])
        if valid_indices.size == 0:
            continue
        if valid_indices.size == num_frames:
            continue

        # Linear interpolation inside observed span, nearest-endpoint outside.
        first = int(valid_indices[0])
        last = int(valid_indices[-1])
        for t in range(first):
            filled[t, j] = filled[first, j]
            valid[t, j] = True
        for t in range(last + 1, num_frames):
            filled[t, j] = filled[last, j]
            valid[t, j] = True

        for seg_idx in range(len(valid_indices) - 1):
            t0 = int(valid_indices[seg_idx])
            t1 = int(valid_indices[seg_idx + 1])
            if t1 - t0 <= 1:
                continue
            for t in range(t0 + 1, t1):
                alpha = (t - t0) / float(t1 - t0)
                filled[t, j] = (1.0 - alpha) * filled[t0, j] + alpha * filled[t1, j]
                valid[t, j] = True

    # Ensure pelvis root has finite coordinates everywhere before parent-child fallback.
    for t in range(num_frames):
        if not valid[t, 0] or not np.all(np.isfinite(filled[t, 0])):
            if valid[t, 1] and valid[t, 2]:
                filled[t, 0] = 0.5 * (filled[t, 1] + filled[t, 2])
            elif valid[t, 7]:
                filled[t, 0] = filled[t, 7] - (
                    DEFAULT_RESTING_JOINTS_Y_UP[7] - DEFAULT_RESTING_JOINTS_Y_UP[0]
                )
            else:
                filled[t, 0] = DEFAULT_RESTING_JOINTS_Y_UP[0].copy()
            valid[t, 0] = True

    # Reconstruct any totally unobserved child joint from its parent + resting offset.
    for p_idx, c_idx, _, _, _ in BASE_BONE_SPECS:
        if np.any(valid[:, c_idx]):
            continue
        offset = DEFAULT_RESTING_JOINTS_Y_UP[c_idx] - DEFAULT_RESTING_JOINTS_Y_UP[p_idx]
        for t in range(num_frames):
            filled[t, c_idx] = filled[t, p_idx] + offset
            valid[t, c_idx] = True

    return filled, valid


def _estimate_constant_bone_lengths(
    raw_joints: np.ndarray,
    raw_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate symmetric constant bone lengths and log-scale ``beta`` across the shot."""
    default_lengths = np.array([spec[2] for spec in BASE_BONE_SPECS], dtype=np.float64)
    observed_lengths = default_lengths.copy()

    for b_idx, (p_idx, c_idx, default_len, _, _) in enumerate(BASE_BONE_SPECS):
        mask = raw_valid[:, p_idx] & raw_valid[:, c_idx]
        if np.any(mask):
            diffs = raw_joints[mask, c_idx] - raw_joints[mask, p_idx]
            dists = np.linalg.norm(diffs, axis=1)
            finite_dists = dists[np.isfinite(dists) & (dists > 1e-4)]
            if finite_dists.size > 0:
                observed_lengths[b_idx] = float(np.median(finite_dists))
            else:
                observed_lengths[b_idx] = default_len

    for left_idx, right_idx in _SYMMETRIC_BONE_PAIRS:
        left_mask = raw_valid[:, BASE_BONE_SPECS[left_idx][0]] & raw_valid[:, BASE_BONE_SPECS[left_idx][1]]
        right_mask = raw_valid[:, BASE_BONE_SPECS[right_idx][0]] & raw_valid[:, BASE_BONE_SPECS[right_idx][1]]
        if np.any(left_mask) and np.any(right_mask):
            avg_len = 0.5 * (observed_lengths[left_idx] + observed_lengths[right_idx])
        elif np.any(left_mask):
            avg_len = observed_lengths[left_idx]
        elif np.any(right_mask):
            avg_len = observed_lengths[right_idx]
        else:
            avg_len = 0.5 * (default_lengths[left_idx] + default_lengths[right_idx])
        observed_lengths[left_idx] = avg_len
        observed_lengths[right_idx] = avg_len

    scale_ratios = np.clip(observed_lengths / default_lengths, 0.5, 2.0)
    beta_bones = np.log(scale_ratios)
    target_lengths = default_lengths * np.exp(beta_bones)
    return target_lengths, beta_bones


def _project_fk_constant_lengths(
    joints_frame: np.ndarray,
    target_lengths: np.ndarray,
    anchor_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project a single-frame ``[15, 3]`` pose onto exact constant limb lengths."""
    fk = np.zeros_like(joints_frame)
    fk[0] = joints_frame[0]
    bone_dirs = np.zeros((len(BASE_BONE_SPECS), 3), dtype=np.float64)

    for b_idx, (p_idx, c_idx, _, _, _) in enumerate(BASE_BONE_SPECS):
        vec = joints_frame[c_idx] - joints_frame[p_idx]
        norm = float(np.linalg.norm(vec))
        if norm < 1e-7:
            fallback = DEFAULT_RESTING_JOINTS_Y_UP[c_idx] - DEFAULT_RESTING_JOINTS_Y_UP[p_idx]
            direction = fallback / max(float(np.linalg.norm(fallback)), 1e-9)
        else:
            direction = vec / norm
        bone_dirs[b_idx] = direction
        fk[c_idx] = fk[p_idx] + target_lengths[b_idx] * direction

    w = np.maximum(anchor_weights, 0.1)
    shift = np.sum((joints_frame - fk) * w[:, None], axis=0) / float(np.sum(w))
    fk += shift[None, :]
    return fk, bone_dirs


def _projection_jacobian(point_3d: np.ndarray, camera: CameraCalibration) -> np.ndarray:
    """Analytical 2x3 pinhole Jacobian ``d(u, v)/d(X, Y, Z)``."""
    cam_pt = camera.R @ point_3d + camera.t
    z = float(cam_pt[2])
    if abs(z) < 0.05:
        z = 0.05 if z >= 0.0 else -0.05
    fx = float(camera.K[0, 0])
    fy = float(camera.K[1, 1])
    inv_z = 1.0 / z
    inv_z2 = inv_z * inv_z
    j_cam = np.array(
        [
            [fx * inv_z, 0.0, -fx * float(cam_pt[0]) * inv_z2],
            [0.0, fy * inv_z, -fy * float(cam_pt[1]) * inv_z2],
        ],
        dtype=np.float64,
    )
    return j_cam @ camera.R


def _compute_silhouette_distance_maps(
    silhouettes_by_group: Sequence[dict[str, np.ndarray]] | None,
) -> list[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Precompute ``(dist_outside, grad_x, grad_y)`` per group & camera for silhouette terms."""
    if silhouettes_by_group is None:
        return []
    maps: list[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = []
    for sil_dict in silhouettes_by_group:
        cam_maps: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for cam_id, mask in sil_dict.items():
            binary = (np.asarray(mask) > 0).astype(np.uint8)
            inv_mask = (1 - binary).astype(np.uint8)
            dist = cv2.distanceTransform(inv_mask, cv2.DIST_L2, 3).astype(np.float64)
            grad_y, grad_x = np.gradient(dist)
            cam_maps[cam_id] = (dist, grad_x, grad_y)
        maps.append(cam_maps)
    return maps


class MultiViewMHRAdapter:
    """Calibrated multi-view 3D reconstruction fitting shared body shape + per-frame pose."""

    def __init__(
        self,
        checkpoint_path: str | Path = Path("model/model.ckpt"),
        *,
        device: str = "auto",
        frame_batch_size: int = 8,
        min_keypoint_confidence: float = 0.25,
        shooting_side: str = "right",
        use_parametric_fallback: bool = False,
        temporal_smooth_weight: float = 0.35,
        reproj_opt_iters: int = 16,
    ) -> None:
        if int(frame_batch_size) < 1:
            raise ValidationError("frame_batch_size must be at least 1.")
        if shooting_side not in {"left", "right"}:
            raise ValidationError("shooting_side must be 'left' or 'right'.")
        self.checkpoint_path = Path(checkpoint_path)
        self.device = str(device)
        self.frame_batch_size = int(frame_batch_size)
        self.min_keypoint_confidence = float(min_keypoint_confidence)
        self.shooting_side = shooting_side
        self.use_parametric_fallback = bool(use_parametric_fallback)
        self.temporal_smooth_weight = float(temporal_smooth_weight)
        self.reproj_opt_iters = int(reproj_opt_iters)
        self._torch: Any | None = None
        self._mhr_model: Any | None = None
        self._resolved_device: str = "cpu"
        self._runtime_checked = False

    def _ensure_runtime(self) -> None:
        if self._runtime_checked:
            return
        self._runtime_checked = True
        if self.use_parametric_fallback:
            return
        self._torch, self._mhr_model, self._resolved_device = _try_load_torchscript_mhr(
            self.checkpoint_path, self.device
        )

    def _collect_observations(
        self,
        groups: Sequence[MultiViewFrameGroup],
        calibration: MultiCameraCalibration,
        keypoints_2d_by_group: Sequence[dict[str, tuple[np.ndarray, np.ndarray]]] | None,
    ) -> tuple[list[list[dict[str, tuple[float, float, float]]]], np.ndarray, np.ndarray]:
        num_frames = len(groups)
        if keypoints_2d_by_group is None:
            raise ReconstructionError(
                "keypoints_2d_by_group is required for multi-view triangulation initialization."
            )
        if len(keypoints_2d_by_group) != num_frames:
            raise ValidationError(
                f"keypoints_2d_by_group length ({len(keypoints_2d_by_group)}) must match groups ({num_frames})."
            )

        obs_table: list[list[dict[str, tuple[float, float, float]]]] = [
            [{} for _ in range(_NUM_BASE_JOINTS)] for _ in range(num_frames)
        ]
        raw_joints = np.zeros((num_frames, _NUM_BASE_JOINTS, 3), dtype=np.float64)
        raw_valid = np.zeros((num_frames, _NUM_BASE_JOINTS), dtype=bool)

        for t, kp_by_cam in enumerate(keypoints_2d_by_group):
            for cam_id, entry in kp_by_cam.items():
                if cam_id not in calibration.cameras:
                    continue
                pts_2d_raw, conf_raw = entry
                pts_2d = np.asarray(pts_2d_raw, dtype=np.float64)
                conf = np.asarray(conf_raw, dtype=np.float64)
                if pts_2d.ndim != 2 or pts_2d.shape[1] != 2 or pts_2d.shape[0] < _NUM_BASE_JOINTS:
                    raise ValidationError(
                        f"Keypoints for camera '{cam_id}' at group {t} must have shape [>=15, 2], got {pts_2d.shape}"
                    )
                if conf.shape[0] != pts_2d.shape[0]:
                    raise ValidationError(
                        f"Confidence vector length ({conf.shape[0]}) must match keypoints ({pts_2d.shape[0]})."
                    )
                for j in range(_NUM_BASE_JOINTS):
                    c_val = float(conf[j])
                    u_val, v_val = float(pts_2d[j, 0]), float(pts_2d[j, 1])
                    if (
                        c_val >= self.min_keypoint_confidence
                        and np.isfinite(c_val)
                        and np.isfinite(u_val)
                        and np.isfinite(v_val)
                    ):
                        obs_table[t][j][cam_id] = (u_val, v_val, c_val)

            for j in range(_NUM_BASE_JOINTS):
                obs = obs_table[t][j]
                if len(obs) < 2:
                    continue
                pts_map = {cam_id: (uvc[0], uvc[1]) for cam_id, uvc in obs.items()}
                w_map = {cam_id: uvc[2] for cam_id, uvc in obs.items()}
                try:
                    pt_3d, _ = triangulate_point_multiview(
                        pts_map, calibration, weights=w_map, undistort=True
                    )
                except CalibrationError:
                    continue
                if np.all(np.isfinite(pt_3d)):
                    raw_joints[t, j] = pt_3d
                    raw_valid[t, j] = True

        return obs_table, raw_joints, raw_valid

    def _optimize_shared_mhr_joints(
        self,
        initial_joints: np.ndarray,
        raw_valid: np.ndarray,
        obs_table: list[list[dict[str, tuple[float, float, float]]]],
        calibration: MultiCameraCalibration,
        target_lengths: np.ndarray,
        silhouette_maps: list[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit constant-limb-length 3D poses minimizing 2D reprojection + temporal jitter."""
        num_frames = initial_joints.shape[0]
        joints = initial_joints.copy()
        bone_dirs_seq = np.zeros((num_frames, len(BASE_BONE_SPECS), 3), dtype=np.float64)

        joint_obs_weights = np.where(raw_valid, 1.0, 0.25)
        lam_temporal = max(0.0, self.temporal_smooth_weight) * 4.5
        damping = 250.0
        sil_weight = 0.08

        # Initial temporal smooth + FK projection so bone lengths start consistent.
        if num_frames >= 3 and lam_temporal > 0.0:
            for j in range(_NUM_BASE_JOINTS):
                joints[:, j, :] = _temporal_ridge_smooth(
                    joints[:, j, :], joint_obs_weights[:, j], lam_temporal
                )
        for t in range(num_frames):
            joints[t], bone_dirs_seq[t] = _project_fk_constant_lengths(
                joints[t], target_lengths, joint_obs_weights[t]
            )

        for _ in range(max(1, self.reproj_opt_iters)):
            # 1. Gauss-Newton step per frame & joint toward multi-view 2D keypoints (+ silhouettes).
            for t in range(num_frames):
                sil_frame = silhouette_maps[t] if t < len(silhouette_maps) else {}
                for j in range(_NUM_BASE_JOINTS):
                    obs = obs_table[t][j]
                    if not obs and not sil_frame:
                        continue
                    pt = joints[t, j]
                    h_mat = damping * np.eye(3, dtype=np.float64)
                    g_vec = np.zeros(3, dtype=np.float64)

                    for cam_id, (u_obs, v_obs, conf) in obs.items():
                        cam = calibration.cameras[cam_id]
                        try:
                            uv_pred = project_points(pt, cam, use_distortion=True)
                        except CalibrationError:
                            continue
                        res = np.array([u_obs - float(uv_pred[0]), v_obs - float(uv_pred[1])])
                        j_cam = _projection_jacobian(pt, cam)
                        h_mat += conf * (j_cam.T @ j_cam)
                        g_vec += conf * (j_cam.T @ res)

                    if sil_frame:
                        for cam_id, (dist_map, gx_map, gy_map) in sil_frame.items():
                            cam = calibration.cameras[cam_id]
                            try:
                                uv_pred = project_points(pt, cam, use_distortion=True)
                            except CalibrationError:
                                continue
                            u_i = int(round(float(uv_pred[0])))
                            v_i = int(round(float(uv_pred[1])))
                            h_img, w_img = dist_map.shape
                            if 0 <= u_i < w_img and 0 <= v_i < h_img:
                                d_val = float(dist_map[v_i, u_i])
                                if d_val > 0.0:
                                    grad_uv = np.array(
                                        [float(gx_map[v_i, u_i]), float(gy_map[v_i, u_i])],
                                        dtype=np.float64,
                                    )
                                    j_cam = _projection_jacobian(pt, cam)
                                    g_vec -= sil_weight * d_val * (j_cam.T @ grad_uv)

                    delta = np.linalg.solve(h_mat, g_vec)
                    step_norm = float(np.linalg.norm(delta))
                    if step_norm > 0.15:
                        delta = delta * (0.15 / step_norm)
                    joints[t, j] = pt + delta

            # 2. Temporal ridge smoothing across frames.
            if num_frames >= 3 and lam_temporal > 0.0:
                for j in range(_NUM_BASE_JOINTS):
                    joints[:, j, :] = _temporal_ridge_smooth(
                        joints[:, j, :], joint_obs_weights[:, j], lam_temporal
                    )

            # 3. Project onto exact constant-limb-length kinematic tree.
            for t in range(num_frames):
                joints[t], bone_dirs_seq[t] = _project_fk_constant_lengths(
                    joints[t], target_lengths, joint_obs_weights[t]
                )

        return joints, bone_dirs_seq

    def _compute_reprojection_errors(
        self,
        joints: np.ndarray,
        obs_table: list[list[dict[str, tuple[float, float, float]]]],
        calibration: MultiCameraCalibration,
    ) -> np.ndarray:
        num_frames = joints.shape[0]
        errors_px = np.zeros(num_frames, dtype=np.float64)
        for t in range(num_frames):
            cam_pts: dict[str, list[tuple[int, float, float]]] = {}
            for j in range(_NUM_BASE_JOINTS):
                for cam_id, (u_obs, v_obs, _) in obs_table[t][j].items():
                    cam_pts.setdefault(cam_id, []).append((j, u_obs, v_obs))

            frame_errs: list[float] = []
            for cam_id, items in cam_pts.items():
                cam = calibration.cameras[cam_id]
                j_indices = [it[0] for it in items]
                obs_uv = np.array([[it[1], it[2]] for it in items], dtype=np.float64)
                pred_uv = project_points(joints[t, j_indices], cam, use_distortion=True)
                dists = np.linalg.norm(pred_uv - obs_uv, axis=1)
                frame_errs.extend(dists.tolist())
            errors_px[t] = float(np.mean(frame_errs)) if frame_errs else 0.0
        return errors_px

    def _evaluate_mesh_sequence(
        self,
        joints: np.ndarray,
        beta: np.ndarray,
        model_params: np.ndarray,
        body_scale: float,
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        flags: list[str] = []
        self._ensure_runtime()
        if self._torch is not None and self._mhr_model is not None:
            torch_mod = self._torch
            num_frames = joints.shape[0]
            verts_chunks: list[np.ndarray] = []
            try:
                id_batch_full = np.repeat(beta[None, :], self.frame_batch_size, axis=0).astype(np.float32)
                for start in range(0, num_frames, self.frame_batch_size):
                    end = min(num_frames, start + self.frame_batch_size)
                    cur = end - start
                    pose_batch = model_params[start:end].astype(np.float32)
                    id_batch = id_batch_full[:cur]
                    expr_batch = np.zeros((cur, 72), dtype=np.float32)
                    with torch_mod.inference_mode():
                        id_t = torch_mod.from_numpy(id_batch).to(self._resolved_device)
                        pose_t = torch_mod.from_numpy(pose_batch).to(self._resolved_device)
                        expr_t = torch_mod.from_numpy(expr_batch).to(self._resolved_device)
                        if self._resolved_device.startswith("cuda"):
                            with torch_mod.amp.autocast("cuda", dtype=torch_mod.float16):
                                verts_t, _ = self._mhr_model(id_t, pose_t, expr_t)
                        else:
                            verts_t, _ = self._mhr_model(id_t, pose_t, expr_t)
                        verts_chunks.append(verts_t.detach().cpu().numpy().astype(np.float64))
                _, faces = skin_parametric_body_mesh(joints[:1], body_scale=body_scale)
                return np.concatenate(verts_chunks, axis=0), faces, flags
            except Exception:
                flags.append("mhr_torchscript_fallback_to_parametric")

        flags.append("parametric_mhr_mesh")
        verts_seq, faces = skin_parametric_body_mesh(joints, body_scale=body_scale)
        return verts_seq, faces, flags

    def reconstruct_multiview(
        self,
        groups: Sequence[MultiViewFrameGroup],
        calibration: MultiCameraCalibration,
        sequence_id: str,
        *,
        keypoints_2d_by_group: list[dict[str, tuple[np.ndarray, np.ndarray]]] | None = None,
        silhouettes_by_group: list[dict[str, np.ndarray]] | None = None,
    ) -> ReconstructionSequence:
        """Fit a shared-shape, temporally-smooth 3D body mesh sequence across calibrated views."""
        if not groups:
            raise ReconstructionError("Cannot reconstruct multi-view sequence from zero groups.")
        validated_cal = validate_calibration(calibration)
        for group in groups:
            ensure_anonymized(group.frames.values())

        if silhouettes_by_group is not None and len(silhouettes_by_group) != len(groups):
            raise ValidationError(
                f"silhouettes_by_group length ({len(silhouettes_by_group)}) must match groups ({len(groups)})."
            )

        obs_table, raw_joints, raw_valid = self._collect_observations(
            groups, validated_cal, keypoints_2d_by_group
        )
        filled_joints, filled_valid = _interpolate_missing_joints(raw_joints, raw_valid)
        target_lengths, beta_bones = _estimate_constant_bone_lengths(raw_joints, raw_valid)
        silhouette_maps = _compute_silhouette_distance_maps(silhouettes_by_group)

        base_joints, bone_dirs_seq = self._optimize_shared_mhr_joints(
            filled_joints,
            filled_valid,
            obs_table,
            validated_cal,
            target_lengths,
            silhouette_maps,
        )

        num_frames = len(groups)
        full_joints = np.zeros((num_frames, len(CANONICAL_JOINT_NAMES), 3), dtype=np.float64)
        full_joints[:, :_NUM_BASE_JOINTS, :] = base_joints

        full_valid = np.zeros((num_frames, len(CANONICAL_JOINT_NAMES)), dtype=bool)
        full_valid[:, :_NUM_BASE_JOINTS] = filled_valid

        alias_src = [10, 12, 14] if self.shooting_side == "right" else [9, 11, 13]
        full_joints[:, 15:18, :] = full_joints[:, alias_src, :]
        full_valid[:, 15:18] = full_valid[:, alias_src]

        beta = np.zeros(_IDENTITY_DIM, dtype=np.float64)
        beta[: beta_bones.shape[0]] = beta_bones

        model_params = np.zeros((num_frames, _MODEL_PARAMS_DIM), dtype=np.float64)
        model_params[:, :3] = base_joints[:, 0, :]
        model_params[:, 3 : 3 + bone_dirs_seq.shape[1] * 3] = bone_dirs_seq.reshape(num_frames, -1)

        body_scale = float(np.exp(np.mean(beta_bones)))
        vertices, faces, flags = self._evaluate_mesh_sequence(
            full_joints, beta, model_params, body_scale
        )
        reproj_errors = self._compute_reprojection_errors(base_joints, obs_table, validated_cal)
        if float(np.mean(reproj_errors)) > 15.0:
            flags.append("high_reprojection_error")

        timestamps_ns = np.array([g.timestamp_ns for g in groups], dtype=np.int64)
        return ReconstructionSequence(
            sequence_id=sequence_id,
            timestamps_ns=timestamps_ns,
            joints=full_joints,
            validity_mask=full_valid,
            joint_names=CANONICAL_JOINT_NAMES,
            coordinate_system="court_world_y_up",
            units="metres",
            reconstruction_version="mhr-multiview-v1",
            provenance=Provenance.MHR_MULTIVIEW,
            source_pair_count=num_frames,
            vertices=vertices,
            faces=faces,
            reprojection_errors_px=reproj_errors,
            quality_flags=tuple(flags),
            mhr_identity_coeffs=beta,
            mhr_model_params=model_params,
        )
