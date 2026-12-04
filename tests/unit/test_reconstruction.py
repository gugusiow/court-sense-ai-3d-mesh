from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from courtsense.capture.calibration import project_points
from courtsense.domain.models import (
    BallTrajectory3D,
    CameraCalibration,
    FramePacket,
    MultiCameraCalibration,
    MultiViewFrameGroup,
    Provenance,
    ShotPhase,
    ShotPhaseSegment,
)
from courtsense.errors import PrivacyViolationError
from courtsense.reconstruction import (
    CANONICAL_JOINT_NAMES,
    MultiViewMHRAdapter,
    Sam3DBodySingleViewAdapter,
    SingleViewHypothesis,
    build_viewer_mesh_payload,
    export_mesh_ply,
    render_reprojection_overlay,
    render_virtual_camera_orbit_frames,
)
from courtsense.reconstruction.sam3d_body import (
    BASE_BONE_SPECS,
    DEFAULT_RESTING_JOINTS_Y_UP,
    skin_parametric_body_mesh,
)


def _look_at_camera(
    camera_id: str,
    view_name: str,
    position_world: np.ndarray,
    target_world: np.ndarray,
    *,
    width: int = 1280,
    height: int = 720,
    focal_px: float = 950.0,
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
    target = np.array([0.0, 1.3, 0.0], dtype=np.float64)
    cams = {
        "cam_left": _look_at_camera(
            "cam_left", "left", np.array([-3.4, 1.7, -2.5]), target
        ),
        "cam_center": _look_at_camera(
            "cam_center", "center", np.array([0.1, 1.6, -4.0]), target
        ),
        "cam_right": _look_at_camera(
            "cam_right", "right", np.array([3.6, 1.8, -2.4]), target
        ),
    }
    return MultiCameraCalibration(cameras=cams, reference_camera_id="cam_center")


def _build_synthetic_shooting_joints(
    num_frames: int = 20,
    body_scale: float = 1.08,
) -> np.ndarray:
    """Generate a smooth 3D shooting motion with exact constant bone lengths."""
    base = DEFAULT_RESTING_JOINTS_Y_UP[:15] * body_scale
    bone_lengths = np.array(
        [np.linalg.norm(base[c] - base[p]) for p, c, _, _, _ in BASE_BONE_SPECS],
        dtype=np.float64,
    )
    joints = np.zeros((num_frames, 18, 3), dtype=np.float64)
    t_norm = np.linspace(0.0, 1.0, num_frames)

    for t_idx, u in enumerate(t_norm):
        pose = base.copy()
        # Slight crouch-to-lift root elevation.
        lift_y = -0.08 * np.sin(np.pi * min(1.0, u * 1.4)) + 0.14 * max(0.0, u - 0.35)
        pose[:, 1] += lift_y

        # Smooth right shooting arm elevation (shoulder -> elbow -> wrist).
        r_sh_dir = np.array([0.35, 0.12 + 0.35 * u, 0.25 + 0.35 * u], dtype=np.float64)
        r_sh_dir /= np.linalg.norm(r_sh_dir)
        pose[12] = pose[10] + bone_lengths[11] * r_sh_dir

        r_wr_dir = np.array([-0.08, 0.65 + 0.35 * u, 0.35 - 0.15 * u], dtype=np.float64)
        r_wr_dir /= np.linalg.norm(r_wr_dir)
        pose[14] = pose[12] + bone_lengths[13] * r_wr_dir

        joints[t_idx, :15] = pose
        joints[t_idx, 15:18] = pose[[10, 12, 14]]
    return joints


def test_sam3d_single_view_adapter_and_reprojection_overlay():
    cam = CameraCalibration(
        camera_id="cam_center",
        view_name="center",
        width=640,
        height=480,
        K=np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]]),
        D=np.zeros(5),
        R=np.eye(3),
        t=np.zeros(3),
    )

    img = np.zeros((480, 640, 3), dtype=np.uint8)
    unblurred = FramePacket("cam_center", 0, 0, synthetic=False, payload=img, anonymized=False)
    adapter = Sam3DBodySingleViewAdapter()
    with pytest.raises(PrivacyViolationError):
        adapter.reconstruct_single_view([unblurred], cam, "seq-unblurred")

    # Build a synthetic Y-up pose in front of the identity camera.
    joints_y_up = DEFAULT_RESTING_JOINTS_Y_UP.copy()
    joints_y_up[:, 1] -= 1.0
    joints_y_up[:, 2] += 3.5
    verts_seq, faces = skin_parametric_body_mesh(joints_y_up[None, :, :])

    def fake_infer(frames_batch, camera):
        return [
            SingleViewHypothesis(
                camera_id=pkt.camera_id,
                frame_index=pkt.sequence_number,
                timestamp_ns=pkt.timestamp_ns,
                vertices=verts_seq[0],
                faces=faces,
                joints_3d=joints_y_up,
                joint_names=CANONICAL_JOINT_NAMES,
                identity_coeffs=np.zeros(45),
                model_params=np.ones(45) * 0.1,
                cam_t=np.array([0.0, -1.0, 3.5]),
                confidence=0.95,
            )
            for pkt in frames_batch
        ]

    blurred_frames = [
        FramePacket("cam_center", i * 33_000_000, i, synthetic=False, payload=img, anonymized=True)
        for i in range(4)
    ]
    hooked_adapter = Sam3DBodySingleViewAdapter(frame_batch_size=2, inference_fn=fake_infer)
    seq = hooked_adapter.reconstruct_single_view(blurred_frames, cam, "seq-sam3d")

    assert seq.provenance is Provenance.SAM3D_SINGLE_VIEW
    assert seq.joints.shape == (4, 18, 3)
    assert seq.vertices is not None and seq.vertices.shape[0] == 4
    assert seq.faces is not None and seq.faces.shape == faces.shape

    # Verify render_reprojection_overlay applies y_up_to_opencv and measures exact pixel error.
    pts_cv = joints_y_up.copy()
    pts_cv[:, 1] *= -1.0
    gt_2d = project_points(pts_cv, cam)
    shifted_gt_2d = gt_2d + np.array([3.0, 0.0])

    img_snap = img.copy()
    annotated_exact, err_exact = render_reprojection_overlay(
        img,
        seq.joints[0],
        cam,
        vertices_3d=seq.vertices[0],
        joints_2d_gt=gt_2d,
        y_up_to_opencv=True,
    )
    annotated_shifted, err_shifted = render_reprojection_overlay(
        img,
        seq.joints[0],
        cam,
        joints_2d_gt=shifted_gt_2d,
        y_up_to_opencv=True,
    )

    assert np.array_equal(img, img_snap)
    assert not np.array_equal(annotated_exact, img_snap)
    assert err_exact == pytest.approx(0.0, abs=1e-6)
    assert err_shifted == pytest.approx(3.0, abs=1e-4)

    # Also confirm parametric fallback path runs cleanly with inference_fn=None.
    fallback_seq = adapter.reconstruct_single_view(blurred_frames[:2], cam, "seq-fallback")
    assert fallback_seq.provenance is Provenance.SAM3D_SINGLE_VIEW
    assert fallback_seq.vertices is not None and fallback_seq.vertices.shape[0] == 2


def test_multiview_mhr_adapter_recovers_constant_limbs_low_reproj_and_smooth_motion():
    rig = _make_three_camera_rig()
    num_frames = 20
    gt_joints = _build_synthetic_shooting_joints(num_frames=num_frames, body_scale=1.08)

    rng = np.random.default_rng(42)
    blank = np.zeros((32, 32, 3), dtype=np.uint8)

    # Enforce PrivacyViolationError on unblurred input.
    bad_group = MultiViewFrameGroup(
        group_index=0,
        timestamp_ns=0,
        frames={
            cam_id: FramePacket(cam_id, 0, 0, synthetic=False, payload=blank, anonymized=False)
            for cam_id in rig.cameras
        },
        max_timestamp_spread_ns=0,
    )
    adapter = MultiViewMHRAdapter(use_parametric_fallback=True, reproj_opt_iters=18)
    with pytest.raises(PrivacyViolationError):
        adapter.reconstruct_multiview([bad_group], rig, "bad-seq")

    groups: list[MultiViewFrameGroup] = []
    keypoints_2d_by_group: list[dict[str, tuple[np.ndarray, np.ndarray]]] = []
    raw_triangulated = np.zeros((num_frames, 15, 3), dtype=np.float64)

    for t in range(num_frames):
        ts_ns = t * 16_666_667
        groups.append(
            MultiViewFrameGroup(
                group_index=t,
                timestamp_ns=ts_ns,
                frames={
                    cam_id: FramePacket(
                        cam_id, ts_ns, t, synthetic=False, payload=blank, anonymized=True
                    )
                    for cam_id in rig.cameras
                },
                max_timestamp_spread_ns=0,
            )
        )
        kp_group: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for cam_id, cam in rig.cameras.items():
            clean_uv = project_points(gt_joints[t, :15], cam, use_distortion=True)
            noisy_uv = clean_uv + rng.normal(0.0, 1.4, size=clean_uv.shape)
            conf = np.full(15, 0.92, dtype=np.float64)
            # Simulate single-frame wrist occlusion in two views to test temporal interpolation.
            if t == 8 and cam_id in {"cam_left", "cam_right"}:
                conf[14] = 0.05
            kp_group[cam_id] = (noisy_uv, conf)
        keypoints_2d_by_group.append(kp_group)

        # Record raw noisy triangulation (without smoothing/shape constraint) for jitter baseline.
        from courtsense.capture.calibration import triangulate_point_multiview

        for j in range(15):
            obs = {
                cid: (float(kp_group[cid][0][j, 0]), float(kp_group[cid][0][j, 1]))
                for cid in rig.cameras
            }
            pt_raw, _ = triangulate_point_multiview(obs, rig)
            raw_triangulated[t, j] = pt_raw

    seq = adapter.reconstruct_multiview(
        groups,
        rig,
        "shot-mhr-001",
        keypoints_2d_by_group=keypoints_2d_by_group,
    )

    assert seq.provenance is Provenance.MHR_MULTIVIEW
    assert seq.joint_names == CANONICAL_JOINT_NAMES
    assert seq.coordinate_system == "court_world_y_up"
    assert seq.units == "metres"
    assert seq.joints.shape == (num_frames, 18, 3)
    assert seq.validity_mask.shape == (num_frames, 18)
    assert bool(np.all(seq.validity_mask))
    assert seq.mhr_identity_coeffs is not None
    assert seq.mhr_model_params is not None and seq.mhr_model_params.shape[0] == num_frames

    # Shooting arm aliases match right arm.
    assert np.allclose(seq.joints[:, 15:18, :], seq.joints[:, [10, 12, 14], :])

    # Valid watertight mesh shapes and triangle indices.
    assert seq.vertices is not None and seq.vertices.ndim == 3
    assert seq.vertices.shape[0] == num_frames and seq.vertices.shape[2] == 3
    assert np.all(np.isfinite(seq.vertices))
    assert seq.faces is not None and seq.faces.ndim == 2 and seq.faces.shape[1] == 3
    assert int(seq.faces.min()) >= 0
    assert int(seq.faces.max()) < seq.vertices.shape[1]

    # Mean reprojection error < 2.5 px.
    assert seq.reprojection_errors_px is not None
    assert float(np.mean(seq.reprojection_errors_px)) < 2.5

    # Constant limb lengths across all frames.
    for p_idx, c_idx, _, _, _ in BASE_BONE_SPECS:
        bone_lengths = np.linalg.norm(
            seq.joints[:, c_idx, :] - seq.joints[:, p_idx, :], axis=1
        )
        assert float(np.max(bone_lengths) - np.min(bone_lengths)) < 1e-6

    # Temporal jitter reduction vs raw noisy triangulation (second-difference energy).
    raw_d2 = np.diff(raw_triangulated, n=2, axis=0)
    fit_d2 = np.diff(seq.joints[:, :15, :], n=2, axis=0)
    assert float(np.mean(np.linalg.norm(fit_d2, axis=-1))) < float(
        np.mean(np.linalg.norm(raw_d2, axis=-1))
    ) * 0.7


def test_exporter_ply_viewer_payload_and_virtual_camera_orbit_modes(tmp_path: Path):
    joints = _build_synthetic_shooting_joints(num_frames=8)
    verts, faces = skin_parametric_body_mesh(joints)
    timestamps_ns = np.arange(8, dtype=np.int64) * 33_000_000

    # 1. ASCII PLY export.
    ply_path = tmp_path / "shot_frame_0.ply"
    export_mesh_ply(verts[0], faces, ply_path)
    ply_lines = ply_path.read_text(encoding="utf-8").splitlines()
    assert ply_lines[0] == "ply"
    assert ply_lines[1] == "format ascii 1.0"
    assert f"element vertex {verts.shape[1]}" in ply_lines
    assert f"element face {faces.shape[0]}" in ply_lines
    header_end = ply_lines.index("end_header")
    assert len(ply_lines) == header_end + 1 + verts.shape[1] + faces.shape[0]

    # 2. JSON viewer payload.
    from courtsense.domain.models import ReconstructionSequence

    seq = ReconstructionSequence(
        sequence_id="seq-export",
        timestamps_ns=timestamps_ns,
        joints=joints,
        validity_mask=np.ones((8, 18), dtype=bool),
        joint_names=CANONICAL_JOINT_NAMES,
        coordinate_system="court_world_y_up",
        units="metres",
        reconstruction_version="mhr-multiview-v1",
        provenance=Provenance.MHR_MULTIVIEW,
        source_pair_count=8,
        vertices=verts,
        faces=faces,
        reprojection_errors_px=np.full(8, 1.2, dtype=np.float64),
        quality_flags=("parametric_mhr_mesh",),
    )
    ball = BallTrajectory3D(
        timestamps_ns=timestamps_ns,
        positions_m=np.linspace([0.1, 1.8, 0.2], [0.2, 3.0, 2.5], 8),
        validity_mask=np.ones(8, dtype=bool),
        reprojection_errors_px=np.ones(8),
        release_frame_index=3,
    )
    phases = [
        ShotPhaseSegment(ShotPhase.LOAD, 0, 2, 0, int(timestamps_ns[2])),
        ShotPhaseSegment(ShotPhase.RELEASE, 3, 7, int(timestamps_ns[3]), int(timestamps_ns[7])),
    ]
    payload = build_viewer_mesh_payload(seq, ball=ball, phases=phases, stride=2)
    serialized = json.dumps(payload)
    assert serialized

    expected_keys = {
        "timestamps_s",
        "joint_names",
        "joints",
        "vertices",
        "faces",
        "ball_positions",
        "ball_release_index",
        "phases",
        "reprojection_errors_px",
        "quality_flags",
    }
    assert set(payload.keys()) == expected_keys
    assert len(payload["timestamps_s"]) == 4
    assert len(payload["joints"]) == 4
    assert len(payload["vertices"]) == 4
    assert len(payload["ball_positions"]) == 4
    assert payload["ball_release_index"] == 1
    assert payload["phases"][0]["phase"] == "load"
    assert payload["phases"][1]["phase"] == "release"

    # 3. Software renderer across all three virtual camera modes.
    for mode in ("fixed", "freeze_rotate", "orbit"):
        frames = render_virtual_camera_orbit_frames(
            verts,
            faces,
            joints_seq=joints,
            mode=mode,
            num_frames=6,
            width=320,
            height=180,
        )
        assert len(frames) == 6
        assert all(f.shape == (180, 320, 3) and f.dtype == np.uint8 for f in frames)
        # Rendered mesh must contain non-background foreground pixels.
        assert float(np.std(frames[0])) > 5.0
        if mode in {"orbit", "freeze_rotate"}:
            assert not np.array_equal(frames[0], frames[3])
