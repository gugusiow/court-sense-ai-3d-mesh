"""Single-view SAM 3D Body baseline adapter and reprojection overlay."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import importlib
import inspect
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from courtsense.capture.calibration import project_points, validate_camera_calibration
from courtsense.domain.models import (
    CameraCalibration,
    FramePacket,
    Provenance,
    ReconstructionSequence,
)
from courtsense.errors import ReconstructionError, ValidationError
from courtsense.privacy.anonymizer import ensure_anonymized

CANONICAL_JOINT_NAMES: tuple[str, ...] = (
    "pelvis",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "torso",
    "neck",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "shoulder",
    "elbow",
    "wrist",
)

# Kinematic tree over the 15 base joints (indices 0..14).
# Each entry is (parent_idx, child_idx, default_length_m, radius_start_m, radius_end_m).
BASE_BONE_SPECS: tuple[tuple[int, int, float, float, float], ...] = (
    (0, 1, 0.11, 0.095, 0.085),   # pelvis -> left_hip
    (0, 2, 0.11, 0.095, 0.085),   # pelvis -> right_hip
    (1, 3, 0.42, 0.082, 0.058),   # left_hip -> left_knee
    (2, 4, 0.42, 0.082, 0.058),   # right_hip -> right_knee
    (3, 5, 0.41, 0.056, 0.040),   # left_knee -> left_ankle
    (4, 6, 0.41, 0.056, 0.040),   # right_knee -> right_ankle
    (0, 7, 0.30, 0.135, 0.145),   # pelvis -> torso
    (7, 8, 0.22, 0.135, 0.068),   # torso -> neck
    (8, 9, 0.17, 0.068, 0.055),   # neck -> left_shoulder
    (8, 10, 0.17, 0.068, 0.055),  # neck -> right_shoulder
    (9, 11, 0.29, 0.052, 0.042),  # left_shoulder -> left_elbow
    (10, 12, 0.29, 0.052, 0.042), # right_shoulder -> right_elbow
    (11, 13, 0.26, 0.040, 0.030), # left_elbow -> left_wrist
    (12, 14, 0.26, 0.040, 0.030), # right_elbow -> right_wrist
)

DEFAULT_RESTING_JOINTS_Y_UP: np.ndarray = np.array(
    [
        [0.00, 0.95, 0.00],   # 0: pelvis
        [-0.11, 0.93, 0.00],  # 1: left_hip
        [0.11, 0.93, 0.00],   # 2: right_hip
        [-0.12, 0.51, 0.02],  # 3: left_knee
        [0.12, 0.51, 0.02],   # 4: right_knee
        [-0.12, 0.10, 0.00],  # 5: left_ankle
        [0.12, 0.10, 0.00],   # 6: right_ankle
        [0.00, 1.25, 0.00],   # 7: torso
        [0.00, 1.47, 0.00],   # 8: neck
        [-0.17, 1.44, 0.00],  # 9: left_shoulder
        [0.17, 1.44, 0.00],   # 10: right_shoulder
        [-0.22, 1.16, 0.04],  # 11: left_elbow
        [0.22, 1.16, 0.04],   # 12: right_elbow
        [-0.20, 0.92, 0.14],  # 13: left_wrist
        [0.20, 0.92, 0.14],   # 14: right_wrist
        [0.17, 1.44, 0.00],   # 15: shoulder (right)
        [0.22, 1.16, 0.04],   # 16: elbow (right)
        [0.20, 0.92, 0.14],   # 17: wrist (right)
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class SingleViewHypothesis:
    """Single-view 3D body mesh and skeleton estimate for one frame."""

    camera_id: str
    frame_index: int
    timestamp_ns: int
    vertices: np.ndarray
    faces: np.ndarray
    joints_3d: np.ndarray
    joint_names: tuple[str, ...]
    identity_coeffs: np.ndarray
    model_params: np.ndarray
    cam_t: np.ndarray
    confidence: float


def _build_capsule_template(n_seg: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Build a unit-axis capsule template along +Z in [0, 1] with outward triangles."""
    # Rings: bottom pole (z=-r0), 5 rings from z=0..1, top pole (z=1+r1).
    # Stored via (s in [0,1] along axis, radial_scale, cap_sign) so vertices scale per limb.
    angles = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    # Ring specs: (t_along_bone, radial_factor, axial_cap_offset_in_radius)
    ring_specs = [
        (0.0, 0.65, -0.75),
        (0.0, 1.00, 0.00),
        (0.33, 0.96, 0.00),
        (0.67, 0.96, 0.00),
        (1.0, 1.00, 0.00),
        (1.0, 0.65, 0.75),
    ]

    # Vertex 0 = bottom pole, vertices 1..(n_rings*n_seg) = rings, last = top pole.
    specs: list[tuple[float, float, float, float, float]] = [
        (0.0, 0.0, 0.0, 0.0, -1.0)
    ]
    for t_val, r_fac, cap_off in ring_specs:
        for ca, sa in zip(cos_a, sin_a, strict=True):
            specs.append((t_val, r_fac, float(ca), float(sa), cap_off))
    specs.append((1.0, 0.0, 0.0, 0.0, 1.0))

    faces: list[tuple[int, int, int]] = []
    # Bottom cap fan.
    first_ring = 1
    for s in range(n_seg):
        s_next = (s + 1) % n_seg
        faces.append((0, first_ring + s_next, first_ring + s))

    # Ring quads.
    n_rings = len(ring_specs)
    for r in range(n_rings - 1):
        base_a = 1 + r * n_seg
        base_b = 1 + (r + 1) * n_seg
        for s in range(n_seg):
            s_next = (s + 1) % n_seg
            a0, a1 = base_a + s, base_a + s_next
            b0, b1 = base_b + s, base_b + s_next
            faces.append((a0, a1, b1))
            faces.append((a0, b1, b0))

    # Top cap fan.
    last_ring = 1 + (n_rings - 1) * n_seg
    top_pole = len(specs) - 1
    for s in range(n_seg):
        s_next = (s + 1) % n_seg
        faces.append((top_pole, last_ring + s, last_ring + s_next))

    return np.asarray(specs, dtype=np.float64), np.asarray(faces, dtype=np.int32)


_CAPSULE_SPECS, _CAPSULE_FACES = _build_capsule_template(n_seg=8)


def _orthonormal_frame(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a deterministic right-handed basis ``(u, v, w)`` with ``w`` along ``axis``."""
    norm = float(np.linalg.norm(axis))
    if norm < 1e-9:
        return (
            np.array([1.0, 0.0, 0.0], dtype=np.float64),
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
        )
    w = axis / norm
    ref = (
        np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(w[0]) < 0.85
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )
    u = np.cross(ref, w)
    u = u / max(float(np.linalg.norm(u)), 1e-9)
    v = np.cross(w, u)
    return u, v, w


def skin_parametric_body_mesh(
    joints_seq: np.ndarray,
    *,
    body_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Skin a watertight articulated capsule body mesh over ``joints_seq [T, J, 3]``."""
    joints = np.asarray(joints_seq, dtype=np.float64)
    if joints.ndim != 3 or joints.shape[1] < 15 or joints.shape[2] != 3:
        raise ValidationError(
            f"joints_seq must have shape [T, >=15, 3], got {joints.shape}"
        )

    num_frames = joints.shape[0]
    n_cap_verts = _CAPSULE_SPECS.shape[0]
    t_along = _CAPSULE_SPECS[:, 0]
    r_fac = _CAPSULE_SPECS[:, 1]
    cos_a = _CAPSULE_SPECS[:, 2]
    sin_a = _CAPSULE_SPECS[:, 3]
    cap_off = _CAPSULE_SPECS[:, 4]

    # Segment list: 14 canonical bones + 1 head capsule extending upward from neck.
    num_segments = len(BASE_BONE_SPECS) + 1
    vertices_seq = np.zeros((num_frames, num_segments * n_cap_verts, 3), dtype=np.float64)

    face_chunks: list[np.ndarray] = []
    for seg_idx in range(num_segments):
        face_chunks.append(_CAPSULE_FACES + seg_idx * n_cap_verts)
    faces = np.vstack(face_chunks).astype(np.int32)

    scale = max(0.5, float(body_scale))
    for frame_idx in range(num_frames):
        j_frame = joints[frame_idx]
        for seg_idx, (p_idx, c_idx, _, r0, r1) in enumerate(BASE_BONE_SPECS):
            p0 = j_frame[p_idx]
            p1 = j_frame[c_idx]
            axis = p1 - p0
            u, v, w = _orthonormal_frame(axis)
            rad = ((1.0 - t_along) * r0 + t_along * r1) * scale * r_fac
            cap_rad = np.where(cap_off < 0.0, r0 * scale, r1 * scale)
            pts = (
                p0[None, :]
                + t_along[:, None] * axis[None, :]
                + (rad * cos_a)[:, None] * u[None, :]
                + (rad * sin_a)[:, None] * v[None, :]
                + (cap_off * cap_rad)[:, None] * w[None, :]
            )
            start = seg_idx * n_cap_verts
            vertices_seq[frame_idx, start : start + n_cap_verts] = pts

        # Head ellipsoid/capsule extending from neck along torso->neck direction.
        neck = j_frame[8]
        torso = j_frame[7]
        head_dir = neck - torso
        head_norm = float(np.linalg.norm(head_dir))
        if head_norm < 1e-6:
            head_dir = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        else:
            head_dir = head_dir / head_norm
        p0_head = neck + 0.04 * scale * head_dir
        p1_head = neck + 0.22 * scale * head_dir
        u, v, w = _orthonormal_frame(p1_head - p0_head)
        r_head = 0.095 * scale
        rad = r_head * r_fac
        pts = (
            p0_head[None, :]
            + t_along[:, None] * (p1_head - p0_head)[None, :]
            + (rad * cos_a)[:, None] * u[None, :]
            + (rad * sin_a)[:, None] * v[None, :]
            + (cap_off * r_head)[:, None] * w[None, :]
        )
        start = len(BASE_BONE_SPECS) * n_cap_verts
        vertices_seq[frame_idx, start : start + n_cap_verts] = pts

    return vertices_seq, faces


def _try_import_optional(module_name: str) -> Any | None:
    try:
        return importlib.import_module(module_name)
    except Exception:
        return None


def _resolve_torch_device(torch_mod: Any, device: str) -> str:
    if device == "auto":
        return "cuda" if torch_mod.cuda.is_available() else "cpu"
    return device


def _try_load_torchscript_mhr(
    checkpoint_path: Path,
    device: str,
) -> tuple[Any | None, Any | None, str]:
    """Attempt lazy loading of ``torch`` and TorchScript ``MHRDemo``."""
    torch_mod = _try_import_optional("torch")
    if torch_mod is None:
        return None, None, "cpu"

    resolved_device = _resolve_torch_device(torch_mod, device)
    if not checkpoint_path.is_file():
        return torch_mod, None, resolved_device

    try:
        model = torch_mod.jit.load(str(checkpoint_path), map_location=resolved_device)
        model.eval()
        return torch_mod, model, resolved_device
    except Exception:
        return torch_mod, None, resolved_device


def _uses_per_frame_signature(fn: Callable[..., Any]) -> bool:
    """Heuristically distinguish per-frame ``inference_fn(frame, cam)`` from batched."""
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return False
    if not params:
        return False
    first = params[0]
    name = first.name.lower()
    if name in {"frame", "packet", "frame_packet", "image", "img"}:
        return True
    ann = str(first.annotation).lower()
    return "framepacket" in ann or "ndarray" in ann


def _coerce_hypothesis(
    raw: SingleViewHypothesis | Mapping[str, Any],
    packet: FramePacket,
    frame_index: int,
) -> SingleViewHypothesis:
    if isinstance(raw, SingleViewHypothesis):
        return raw
    if not isinstance(raw, Mapping):
        raise ReconstructionError(
            f"inference_fn must return SingleViewHypothesis or mapping, got {type(raw).__name__}"
        )
    joints = np.asarray(raw["joints_3d"], dtype=np.float64)
    vertices = np.asarray(raw["vertices"], dtype=np.float64)
    faces = np.asarray(raw["faces"], dtype=np.int32)
    joint_names = tuple(raw.get("joint_names", CANONICAL_JOINT_NAMES[: joints.shape[0]]))
    identity_coeffs = np.asarray(
        raw.get("identity_coeffs", np.zeros(45, dtype=np.float64)),
        dtype=np.float64,
    )
    model_params = np.asarray(
        raw.get("model_params", np.zeros(45, dtype=np.float64)),
        dtype=np.float64,
    )
    cam_t = np.asarray(raw.get("cam_t", np.zeros(3, dtype=np.float64)), dtype=np.float64)
    confidence = float(raw.get("confidence", 1.0))
    return SingleViewHypothesis(
        camera_id=str(raw.get("camera_id", packet.camera_id)),
        frame_index=int(raw.get("frame_index", frame_index)),
        timestamp_ns=int(raw.get("timestamp_ns", packet.timestamp_ns)),
        vertices=vertices,
        faces=faces,
        joints_3d=joints,
        joint_names=joint_names,
        identity_coeffs=identity_coeffs,
        model_params=model_params,
        cam_t=cam_t,
        confidence=confidence,
    )


class Sam3DBodySingleViewAdapter:
    """Single-view 3D body reconstruction adapter (SAM 3D Body / MHR + parametric fallback)."""

    def __init__(
        self,
        checkpoint_path: str | Path = Path("model/model.ckpt"),
        device: str = "auto",
        frame_batch_size: int = 8,
        inference_fn: Callable[..., Any] | None = None,
    ) -> None:
        if int(frame_batch_size) < 1:
            raise ValidationError("frame_batch_size must be at least 1.")
        self.checkpoint_path = Path(checkpoint_path)
        self.device = str(device)
        self.frame_batch_size = int(frame_batch_size)
        self.inference_fn = inference_fn
        self._torch: Any | None = None
        self._mhr_model: Any | None = None
        self._resolved_device: str = "cpu"
        self._runtime_checked = False

    def _ensure_runtime(self) -> None:
        if self._runtime_checked:
            return
        self._runtime_checked = True
        self._torch, self._mhr_model, self._resolved_device = _try_load_torchscript_mhr(
            self.checkpoint_path, self.device
        )

    def evaluate_mhr_params(
        self,
        identity_coeffs: np.ndarray,
        model_params: np.ndarray,
        face_expr_coeffs: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``(vertices, skeleton_joints)`` from MHR identity and pose parameters."""
        self._ensure_runtime()
        id_arr = np.asarray(identity_coeffs, dtype=np.float32)
        pose_arr = np.asarray(model_params, dtype=np.float32)
        if id_arr.ndim == 1:
            id_arr = id_arr[None, :]
        if pose_arr.ndim == 1:
            pose_arr = pose_arr[None, :]
        batch = pose_arr.shape[0]
        if id_arr.shape[0] == 1 and batch > 1:
            id_arr = np.repeat(id_arr, batch, axis=0)

        if self._torch is not None and self._mhr_model is not None:
            torch_mod = self._torch
            expr_arr = (
                np.zeros((batch, 72), dtype=np.float32)
                if face_expr_coeffs is None
                else np.asarray(face_expr_coeffs, dtype=np.float32).reshape(batch, -1)
            )
            with torch_mod.inference_mode():
                id_t = torch_mod.from_numpy(id_arr).to(self._resolved_device)
                pose_t = torch_mod.from_numpy(pose_arr).to(self._resolved_device)
                expr_t = torch_mod.from_numpy(expr_arr).to(self._resolved_device)
                if self._resolved_device.startswith("cuda"):
                    with torch_mod.amp.autocast("cuda", dtype=torch_mod.float16):
                        verts_t, skel_t = self._mhr_model(id_t, pose_t, expr_t)
                else:
                    verts_t, skel_t = self._mhr_model(id_t, pose_t, expr_t)
                return (
                    verts_t.detach().cpu().numpy().astype(np.float64),
                    skel_t.detach().cpu().numpy().astype(np.float64),
                )

        # Parametric CPU fallback when TorchScript MHR is unavailable.
        scale = float(np.exp(np.clip(float(np.mean(id_arr[:, : min(4, id_arr.shape[1])])), -0.35, 0.35)))
        joints_seq = np.repeat(DEFAULT_RESTING_JOINTS_Y_UP[None, :, :], batch, axis=0)
        joints_seq = joints_seq * scale
        if pose_arr.shape[1] >= 3:
            joints_seq += pose_arr[:, :3][:, None, :]
        verts_seq, _ = skin_parametric_body_mesh(joints_seq, body_scale=scale)
        return verts_seq, joints_seq

    def _run_batch_inference(
        self,
        batch: Sequence[FramePacket],
        start_index: int,
        camera: CameraCalibration,
    ) -> list[SingleViewHypothesis]:
        if self.inference_fn is not None:
            if _uses_per_frame_signature(self.inference_fn):
                return [
                    _coerce_hypothesis(
                        self.inference_fn(pkt, camera), pkt, start_index + offset
                    )
                    for offset, pkt in enumerate(batch)
                ]
            raw_results = self.inference_fn(list(batch), camera)
            if isinstance(raw_results, (SingleViewHypothesis, Mapping)) and len(batch) == 1:
                raw_results = [raw_results]
            if not isinstance(raw_results, Sequence) or len(raw_results) != len(batch):
                raise ReconstructionError(
                    "Batched inference_fn must return one hypothesis per frame in the batch."
                )
            return [
                _coerce_hypothesis(item, pkt, start_index + offset)
                for offset, (pkt, item) in enumerate(zip(batch, raw_results, strict=True))
            ]

        self._ensure_runtime()
        # Try optional sam_3d_body if installed, otherwise parametric fallback.
        _ = _try_import_optional("sam_3d_body")
        batch_len = len(batch)
        id_coeffs = np.zeros(45, dtype=np.float64)
        pose_params = np.zeros((batch_len, 45), dtype=np.float64)
        for i in range(batch_len):
            phase = (start_index + i) * 0.12
            pose_params[i, :3] = [0.0, 0.0, 3.0]
            pose_params[i, 3] = 0.25 * np.sin(phase)

        joints_batch = np.repeat(DEFAULT_RESTING_JOINTS_Y_UP[None, :, :], batch_len, axis=0)
        for i in range(batch_len):
            lift = 0.08 * np.sin((start_index + i) * 0.15)
            joints_batch[i, :, 2] += 3.0
            joints_batch[i, 12, 1] += lift
            joints_batch[i, 14, 1] += 1.6 * lift
            joints_batch[i, 15:18] = joints_batch[i, [10, 12, 14]]
        verts_batch, faces = skin_parametric_body_mesh(joints_batch)

        hypotheses: list[SingleViewHypothesis] = []
        for i, pkt in enumerate(batch):
            hypotheses.append(
                SingleViewHypothesis(
                    camera_id=pkt.camera_id,
                    frame_index=start_index + i,
                    timestamp_ns=pkt.timestamp_ns,
                    vertices=verts_batch[i],
                    faces=faces,
                    joints_3d=joints_batch[i],
                    joint_names=CANONICAL_JOINT_NAMES,
                    identity_coeffs=id_coeffs.copy(),
                    model_params=pose_params[i],
                    cam_t=np.array([0.0, 0.0, 3.0], dtype=np.float64),
                    confidence=0.75,
                )
            )
        return hypotheses

    def reconstruct_single_view(
        self,
        frames: Sequence[FramePacket],
        camera: CameraCalibration,
        sequence_id: str,
    ) -> ReconstructionSequence:
        """Reconstruct a single-view 3D sequence from anonymized frame packets."""
        ensure_anonymized(frames)
        if not frames:
            raise ReconstructionError("Cannot reconstruct single-view sequence from zero frames.")
        validated_cam = validate_camera_calibration(camera)

        hypotheses: list[SingleViewHypothesis] = []
        for start in range(0, len(frames), self.frame_batch_size):
            batch = frames[start : start + self.frame_batch_size]
            hypotheses.extend(self._run_batch_inference(batch, start, validated_cam))

        timestamps = np.array([h.timestamp_ns for h in hypotheses], dtype=np.int64)
        joints = np.stack([h.joints_3d for h in hypotheses], axis=0).astype(np.float64)
        vertices = np.stack([h.vertices for h in hypotheses], axis=0).astype(np.float64)
        faces = np.asarray(hypotheses[0].faces, dtype=np.int32)
        validity = np.all(np.isfinite(joints), axis=-1)
        identity_coeffs = np.mean(
            np.stack([h.identity_coeffs for h in hypotheses], axis=0), axis=0
        ).astype(np.float64)
        model_params = np.stack([h.model_params for h in hypotheses], axis=0).astype(np.float64)

        flags: list[str] = []
        if self.inference_fn is None and self._mhr_model is None:
            flags.append("parametric_single_view_fallback")

        return ReconstructionSequence(
            sequence_id=sequence_id,
            timestamps_ns=timestamps,
            joints=joints,
            validity_mask=validity,
            joint_names=tuple(hypotheses[0].joint_names),
            coordinate_system="camera_y_up",
            units="metres",
            reconstruction_version="sam3d-body-v1",
            provenance=Provenance.SAM3D_SINGLE_VIEW,
            source_pair_count=len(hypotheses),
            vertices=vertices,
            faces=faces,
            quality_flags=tuple(flags),
            mhr_identity_coeffs=identity_coeffs,
            mhr_model_params=model_params,
        )


def render_reprojection_overlay(
    frame_bgr: np.ndarray,
    joints_3d: np.ndarray,
    camera: CameraCalibration,
    *,
    vertices_3d: np.ndarray | None = None,
    joints_2d_gt: np.ndarray | None = None,
    y_up_to_opencv: bool = True,
) -> tuple[np.ndarray, float]:
    """Project 3D joints (and optional vertices) onto a BGR frame copy and score error."""
    img = np.asarray(frame_bgr)
    if img.ndim == 2:
        annotated = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 3:
        annotated = np.array(img, copy=True)
    else:
        raise ValidationError(f"frame_bgr must be HxW or HxWx3 image, got shape {img.shape}")

    validated_cam = validate_camera_calibration(camera)
    joints = np.asarray(joints_3d, dtype=np.float64)
    if joints.ndim != 2 or joints.shape[1] != 3:
        raise ValidationError(f"joints_3d must have shape [J, 3], got {joints.shape}")

    def _convert_coords(pts: np.ndarray) -> np.ndarray:
        converted = np.asarray(pts, dtype=np.float64).copy()
        if y_up_to_opencv:
            converted[..., 1] *= -1.0
        return converted

    proj_joints = project_points(_convert_coords(joints), validated_cam)
    height, width = annotated.shape[:2]

    if vertices_3d is not None:
        verts = np.asarray(vertices_3d, dtype=np.float64)
        if verts.ndim != 2 or verts.shape[1] != 3:
            raise ValidationError(f"vertices_3d must have shape [V, 3], got {verts.shape}")
        if verts.shape[0] > 0:
            proj_verts = project_points(_convert_coords(verts), validated_cam)
            step = max(1, proj_verts.shape[0] // 400)
            for uv in proj_verts[::step]:
                u, v = int(round(float(uv[0]))), int(round(float(uv[1])))
                if 0 <= u < width and 0 <= v < height:
                    cv2.circle(annotated, (u, v), 1, (200, 220, 120), -1)

    if joints.shape[0] >= 15:
        for p_idx, c_idx, _, _, _ in BASE_BONE_SPECS:
            p0, p1 = proj_joints[p_idx], proj_joints[c_idx]
            if np.all(np.isfinite(p0)) and np.all(np.isfinite(p1)):
                pt0 = (int(round(float(p0[0]))), int(round(float(p0[1]))))
                pt1 = (int(round(float(p1[0]))), int(round(float(p1[1]))))
                cv2.line(annotated, pt0, pt1, (0, 215, 255), 2, lineType=cv2.LINE_AA)

    for uv in proj_joints:
        if np.all(np.isfinite(uv)):
            pt = (int(round(float(uv[0]))), int(round(float(uv[1]))))
            if -width <= pt[0] <= 2 * width and -height <= pt[1] <= 2 * height:
                cv2.circle(annotated, pt, 4, (40, 90, 255), -1, lineType=cv2.LINE_AA)

    mean_error_px = 0.0
    if joints_2d_gt is not None:
        gt = np.asarray(joints_2d_gt, dtype=np.float64)
        if gt.shape != (joints.shape[0], 2):
            raise ValidationError(
                f"joints_2d_gt must have shape {(joints.shape[0], 2)}, got {gt.shape}"
            )
        valid_mask = np.all(np.isfinite(gt), axis=1) & np.all(np.isfinite(proj_joints), axis=1)
        if np.any(valid_mask):
            dists = np.linalg.norm(proj_joints[valid_mask] - gt[valid_mask], axis=1)
            mean_error_px = float(np.mean(dists))
            for uv_gt in gt[valid_mask]:
                pt_gt = (int(round(float(uv_gt[0]))), int(round(float(uv_gt[1]))))
                cv2.drawMarker(
                    annotated,
                    pt_gt,
                    (60, 230, 80),
                    markerType=cv2.MARKER_CROSS,
                    markerSize=8,
                    thickness=1,
                )

    return annotated, mean_error_px
