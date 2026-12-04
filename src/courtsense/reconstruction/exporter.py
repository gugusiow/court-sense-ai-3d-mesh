"""Mesh export, JSON viewer payload builder, and virtual camera software renderer."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from courtsense.domain.models import (
    BallTrajectory3D,
    ReconstructionSequence,
    ShotPhaseSegment,
)
from courtsense.errors import ReconstructionError, ValidationError
from courtsense.reconstruction.sam3d_body import BASE_BONE_SPECS

_VALID_ORBIT_MODES = frozenset({"fixed", "freeze_rotate", "orbit"})


def export_mesh_ply(
    vertices_frame: np.ndarray,
    faces: np.ndarray,
    path: str | Path,
) -> None:
    """Write a single-frame triangle mesh to an ASCII PLY file."""
    verts = np.asarray(vertices_frame, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] == 0:
        raise ValidationError(
            f"vertices_frame must have shape [V > 0, 3], got {verts.shape}"
        )
    if not np.all(np.isfinite(verts)):
        raise ValidationError("vertices_frame must contain only finite coordinates")
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise ValidationError(f"faces must have shape [F, 3], got {tris.shape}")
    if tris.shape[0] > 0:
        if int(tris.min()) < 0 or int(tris.max()) >= verts.shape[0]:
            raise ValidationError(
                f"faces indices must fall in [0, {verts.shape[0]}), "
                f"got [{int(tris.min())}, {int(tris.max())}]"
            )

    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {verts.shape[0]}",
        "property float x",
        "property float y",
        "property float z",
        f"element face {tris.shape[0]}",
        "property list uchar int vertex_indices",
        "end_header",
    ]
    for vx, vy, vz in verts:
        lines.append(f"{vx:.6f} {vy:.6f} {vz:.6f}")
    for i0, i1, i2 in tris:
        lines.append(f"3 {int(i0)} {int(i1)} {int(i2)}")

    out_path = Path(path)
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except OSError as exc:
        raise ReconstructionError(f"Failed to write PLY mesh '{out_path}': {exc}") from exc


def build_viewer_mesh_payload(
    sequence: ReconstructionSequence,
    ball: BallTrajectory3D | None = None,
    phases: Sequence[ShotPhaseSegment] | None = None,
    *,
    stride: int = 1,
) -> dict[str, Any]:
    """Build a JSON-serializable 3D viewer payload for a reconstructed shot."""
    if int(stride) < 1:
        raise ValidationError("stride must be at least 1.")
    step = int(stride)

    timestamps = np.asarray(sequence.timestamps_ns, dtype=np.int64)
    t0_ns = int(timestamps[0]) if timestamps.size > 0 else 0
    timestamps_s = [float((int(ts) - t0_ns) * 1e-9) for ts in timestamps[::step]]

    joints_list = np.asarray(sequence.joints[::step], dtype=np.float64).tolist()
    vertices_list = (
        np.asarray(sequence.vertices[::step], dtype=np.float64).tolist()
        if sequence.vertices is not None
        else []
    )
    faces_list = (
        np.asarray(sequence.faces, dtype=np.int32).tolist()
        if sequence.faces is not None
        else []
    )

    ball_positions: list[list[float] | None] = []
    ball_release_index: int | None = None
    if ball is not None and ball.positions_m.size > 0:
        pos_arr = np.asarray(ball.positions_m, dtype=np.float64)
        mask_arr = np.asarray(ball.validity_mask, dtype=bool)
        for idx in range(0, pos_arr.shape[0], step):
            if idx < mask_arr.shape[0] and bool(mask_arr[idx]) and np.all(np.isfinite(pos_arr[idx])):
                ball_positions.append([float(v) for v in pos_arr[idx]])
            else:
                ball_positions.append(None)
        if ball.release_frame_index is not None:
            ball_release_index = int(ball.release_frame_index // step)

    phase_entries: list[dict[str, Any]] = []
    if phases is not None:
        for seg in phases:
            phase_entries.append(
                {
                    "phase": seg.phase.value,
                    "start_s": float((int(seg.start_timestamp_ns) - t0_ns) * 1e-9),
                    "end_s": float((int(seg.end_timestamp_ns) - t0_ns) * 1e-9),
                }
            )

    reproj_list = (
        np.asarray(sequence.reprojection_errors_px[::step], dtype=np.float64).tolist()
        if sequence.reprojection_errors_px is not None
        else []
    )

    return {
        "timestamps_s": timestamps_s,
        "joint_names": list(sequence.joint_names),
        "joints": joints_list,
        "vertices": vertices_list,
        "faces": faces_list,
        "ball_positions": ball_positions,
        "ball_release_index": ball_release_index,
        "phases": phase_entries,
        "reprojection_errors_px": reproj_list,
        "quality_flags": list(sequence.quality_flags),
    }


def _look_at_extrinsics(cam_pos: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build OpenCV camera ``(R, t)`` looking from ``cam_pos`` toward ``target`` with Y-up world."""
    forward = target - cam_pos
    forward = forward / max(float(np.linalg.norm(forward)), 1e-9)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right_norm = float(np.linalg.norm(right))
    if right_norm < 1e-7:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right = right / right_norm
    cam_down = np.cross(forward, right)
    cam_down = cam_down / max(float(np.linalg.norm(cam_down)), 1e-9)
    rot = np.vstack([right, cam_down, forward])
    if np.linalg.det(rot) < 0.0:
        rot[0] *= -1.0
    trans = -rot @ cam_pos
    return rot, trans


def render_virtual_camera_orbit_frames(
    vertices_seq: np.ndarray,
    faces: np.ndarray,
    joints_seq: np.ndarray | None = None,
    *,
    mode: str = "orbit",
    num_frames: int | None = None,
    width: int = 640,
    height: int = 360,
) -> list[np.ndarray]:
    """Render 3D mesh frames from a virtual camera using NumPy + OpenCV software rasterization."""
    if mode not in _VALID_ORBIT_MODES:
        raise ValidationError(
            f"Unsupported mode '{mode}', expected one of {sorted(_VALID_ORBIT_MODES)}"
        )
    if width <= 0 or height <= 0:
        raise ValidationError("width and height must be positive integers.")

    verts_arr = np.asarray(vertices_seq, dtype=np.float64)
    faces_arr = np.asarray(faces, dtype=np.int32)
    if verts_arr.ndim != 3 or verts_arr.shape[0] == 0 or verts_arr.shape[2] != 3:
        raise ValidationError(
            f"vertices_seq must have shape [T > 0, V, 3], got {verts_arr.shape}"
        )
    if faces_arr.ndim != 2 or faces_arr.shape[1] != 3:
        raise ValidationError(f"faces must have shape [F, 3], got {faces_arr.shape}")

    num_in = verts_arr.shape[0]
    total_out = num_in if num_frames is None else int(num_frames)
    if total_out < 1:
        raise ValidationError("num_frames must be at least 1.")

    joints_arr: np.ndarray | None = None
    if joints_seq is not None:
        joints_arr = np.asarray(joints_seq, dtype=np.float64)
        if joints_arr.ndim != 3 or joints_arr.shape[0] != num_in or joints_arr.shape[2] != 3:
            raise ValidationError(
                f"joints_seq must have shape [{num_in}, J, 3], got {joints_arr.shape}"
            )

    bbox_min = np.min(verts_arr, axis=(0, 1))
    bbox_max = np.max(verts_arr, axis=(0, 1))
    center = 0.5 * (bbox_min + bbox_max)
    extent = max(1.0, float(np.linalg.norm(bbox_max - bbox_min)))
    radius = max(2.2, extent * 1.9)
    cam_y = float(center[1]) + 0.25 * extent

    focal = 1.15 * float(height)
    cx_px = float(width) * 0.5
    cy_px = float(height) * 0.5
    light_dir = np.array([0.35, 0.75, -0.55], dtype=np.float64)
    light_dir /= float(np.linalg.norm(light_dir))

    rendered: list[np.ndarray] = []
    for out_idx in range(total_out):
        if mode == "freeze_rotate":
            pose_idx = num_in // 2
        elif total_out == num_in:
            pose_idx = out_idx
        else:
            pose_idx = min(
                num_in - 1,
                int(round(out_idx * (num_in - 1) / max(1, total_out - 1))),
            )

        if mode == "fixed":
            azimuth = 0.35
        else:
            azimuth = 0.35 + (2.0 * np.pi * out_idx / float(max(1, total_out)))

        cam_pos = np.array(
            [
                float(center[0]) + radius * np.sin(azimuth),
                cam_y,
                float(center[2]) - radius * np.cos(azimuth),
            ],
            dtype=np.float64,
        )
        rot, trans = _look_at_extrinsics(cam_pos, center)

        canvas = np.full((height, width, 3), (24, 28, 36), dtype=np.uint8)
        verts_frame = verts_arr[pose_idx]
        verts_cam = verts_frame @ rot.T + trans[None, :]
        depths = verts_cam[:, 2]

        proj_x = focal * (verts_cam[:, 0] / np.maximum(depths, 1e-4)) + cx_px
        proj_y = focal * (verts_cam[:, 1] / np.maximum(depths, 1e-4)) + cy_px

        if faces_arr.shape[0] > 0:
            tri_depths = depths[faces_arr]
            valid_tris = np.all(tri_depths > 0.1, axis=1)
            if np.any(valid_tris):
                vis_faces = faces_arr[valid_tris]
                mean_z = np.mean(tri_depths[valid_tris], axis=1)
                order = np.argsort(-mean_z)  # Back-to-front painter's order.
                sorted_faces = vis_faces[order]

                v0 = verts_frame[sorted_faces[:, 0]]
                v1 = verts_frame[sorted_faces[:, 1]]
                v2 = verts_frame[sorted_faces[:, 2]]
                normals = np.cross(v1 - v0, v2 - v0)
                norms = np.linalg.norm(normals, axis=1, keepdims=True)
                normals = normals / np.maximum(norms, 1e-9)
                shade = np.clip(np.abs(normals @ light_dir) * 0.72 + 0.28, 0.2, 1.0)

                base_bgr = np.array([225.0, 165.0, 75.0], dtype=np.float64)
                for tri, s_val in zip(sorted_faces, shade, strict=True):
                    pts = np.stack(
                        [
                            np.round(proj_x[tri]).astype(np.int32),
                            np.round(proj_y[tri]).astype(np.int32),
                        ],
                        axis=1,
                    )
                    color = tuple(int(c) for c in np.clip(base_bgr * s_val, 0, 255))
                    cv2.fillConvexPoly(canvas, pts, color, lineType=cv2.LINE_AA)

        if joints_arr is not None:
            j_frame = joints_arr[pose_idx]
            j_cam = j_frame @ rot.T + trans[None, :]
            j_z = np.maximum(j_cam[:, 2], 1e-4)
            ju = focal * (j_cam[:, 0] / j_z) + cx_px
            jv = focal * (j_cam[:, 1] / j_z) + cy_px

            if j_frame.shape[0] >= 15:
                for p_idx, c_idx, _, _, _ in BASE_BONE_SPECS:
                    if j_cam[p_idx, 2] > 0.1 and j_cam[c_idx, 2] > 0.1:
                        pt0 = (int(round(float(ju[p_idx]))), int(round(float(jv[p_idx]))))
                        pt1 = (int(round(float(ju[c_idx]))), int(round(float(jv[c_idx]))))
                        cv2.line(canvas, pt0, pt1, (0, 230, 255), 2, lineType=cv2.LINE_AA)

            for idx_j in range(j_frame.shape[0]):
                if j_cam[idx_j, 2] > 0.1:
                    pt = (int(round(float(ju[idx_j]))), int(round(float(jv[idx_j]))))
                    if 0 <= pt[0] < width and 0 <= pt[1] < height:
                        cv2.circle(canvas, pt, 3, (60, 100, 255), -1, lineType=cv2.LINE_AA)

        rendered.append(canvas)

    return rendered
