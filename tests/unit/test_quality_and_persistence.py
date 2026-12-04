import hashlib
import json

import numpy as np
import pytest

from courtsense.domain.models import (
    AnonymizationReport,
    BallTrajectory3D,
    CameraSyncMetrics,
    CoachingReport,
    CoachingTip,
    ComparisonReport,
    CriterionGrade,
    FeatureRecord,
    FramePacket,
    MultiViewFrameGroup,
    MultiViewSynchronizationResult,
    Provenance,
    QualityStatus,
    ReconstructionSequence,
)
from courtsense.persistence.artifacts import ArtifactStore
from courtsense.persistence.database import MetadataStore
from courtsense.quality.checks import validate_sequence


def _make_sequence(
    *,
    num_frames: int = 10,
    joint_names: tuple[str, ...] = (
        "nose",
        "left_eye",
        "right_eye",
        "left_ear",
        "right_ear",
        "right_shoulder",
        "right_elbow",
        "right_wrist",
        "left_hip",
        "right_hip",
    ),
    vertices: np.ndarray | None = None,
    faces: np.ndarray | None = None,
    reprojection_errors_px: np.ndarray | None = None,
    quality_flags: tuple[str, ...] = (),
) -> ReconstructionSequence:
    t = np.arange(num_frames, dtype=np.int64) * 33_333_333
    joints = np.ones((num_frames, len(joint_names), 3), dtype=np.float64)
    validity = np.ones((num_frames, len(joint_names)), dtype=bool)
    return ReconstructionSequence(
        sequence_id="seq-1",
        timestamps_ns=t,
        joints=joints,
        validity_mask=validity,
        joint_names=joint_names,
        coordinate_system="world",
        units="metres",
        reconstruction_version="recon-v1",
        provenance=Provenance.MHR_MULTIVIEW,
        source_pair_count=num_frames,
        vertices=vertices,
        faces=faces,
        reprojection_errors_px=reprojection_errors_px,
        quality_flags=quality_flags,
    )


def test_blurred_nan_false_facial_landmarks_do_not_downgrade_valid_body_sequence():
    seq = _make_sequence(
        joint_names=(
            "NOSE",
            "left_eye",
            "right_eye",
            "left_ear",
            "right_ear",
            "mouth_left",
            "mouth_right",
            "right_shoulder",
            "right_elbow",
            "right_wrist",
        )
    )
    # 7 out of 10 joints are facial and completely NaN + invalid (30% body only!).
    # Only facial-exclusion lets this pass the 80% non-facial validity threshold.
    seq.joints[:, :7, :] = np.nan
    seq.validity_mask[:, :7] = False

    report = validate_sequence(seq)
    assert report.status is QualityStatus.PASS
    assert report.eligible_for_training is True

    # Corrupting a non-facial body joint still triggers REJECT.
    seq.joints[0, 9, 0] = np.nan
    bad_report = validate_sequence(seq)
    assert bad_report.status is QualityStatus.REJECT
    assert bad_report.eligible_for_training is False


def test_unblurred_frames_in_anonymization_reports_causes_reject():
    seq = _make_sequence()
    clean_reports = {
        "cam_0": AnonymizationReport("cam_0", 30, 30, 0, 0, 0, "haar"),
        "cam_1": AnonymizationReport("cam_1", 30, 28, 2, 0, 0, "haar"),
    }
    assert validate_sequence(seq, anonymization_reports=clean_reports).status is QualityStatus.PASS

    leaky_reports = {
        **clean_reports,
        "cam_2": AnonymizationReport("cam_2", 30, 29, 0, 0, 1, "haar"),
    }
    report = validate_sequence(seq, anonymization_reports=leaky_reports)
    assert report.status is QualityStatus.REJECT
    anon_check = next(c for c in report.checks if c.name == "privacy_anonymization")
    assert anon_check.passed is False


def test_reprojection_error_and_multiview_sync_severity_levels():
    seq_ok = _make_sequence(reprojection_errors_px=np.array([4.0, 6.0, 5.0]))
    assert validate_sequence(seq_ok, max_reprojection_error_px=15.0).status is QualityStatus.PASS

    seq_warn = _make_sequence(reprojection_errors_px=np.array([20.0, 22.0, 18.0]))
    warn_report = validate_sequence(seq_warn, max_reprojection_error_px=15.0)
    assert warn_report.status is QualityStatus.WARNING
    assert warn_report.eligible_for_training is False

    seq_reject = _make_sequence(reprojection_errors_px=np.array([35.0, 40.0]))
    assert (
        validate_sequence(seq_reject, max_reprojection_error_px=15.0).status
        is QualityStatus.REJECT
    )

    seq_nan = _make_sequence(reprojection_errors_px=np.array([4.0, np.nan]))
    assert (
        validate_sequence(seq_nan, max_reprojection_error_px=15.0).status
        is QualityStatus.REJECT
    )

    # Multi-view sync: 0 groups -> REJECT; low confidence -> WARNING; healthy -> PASS
    dummy_pkt = FramePacket("cam_0", 0, 0, anonymized=True)
    group = MultiViewFrameGroup(0, 0, {"cam_0": dummy_pkt}, 0)
    metrics = {"cam_0": CameraSyncMetrics("cam_0", 0, 0.0, 1.0, 1, 0)}

    empty_sync = MultiViewSynchronizationResult("cam_0", (), metrics, 0.0, 40_000_000)
    assert validate_sequence(seq_ok, multiview_sync=empty_sync).status is QualityStatus.REJECT

    low_conf_sync = MultiViewSynchronizationResult("cam_0", (group,), metrics, 0.35, 40_000_000)
    assert validate_sequence(seq_ok, multiview_sync=low_conf_sync).status is QualityStatus.WARNING

    good_sync = MultiViewSynchronizationResult("cam_0", (group,), metrics, 0.9, 40_000_000)
    assert validate_sequence(seq_ok, multiview_sync=good_sync).status is QualityStatus.PASS


def test_mesh_integrity_rejects_invalid_faces_and_non_finite_vertices():
    verts = np.zeros((10, 4, 3), dtype=np.float32)
    valid_faces = np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int32)
    seq_ok = _make_sequence(vertices=verts, faces=valid_faces)
    assert validate_sequence(seq_ok).status is QualityStatus.PASS

    oob_faces = np.array([[0, 1, 4]], dtype=np.int32)
    assert validate_sequence(_make_sequence(vertices=verts, faces=oob_faces)).status is QualityStatus.REJECT

    neg_faces = np.array([[0, -1, 2]], dtype=np.int32)
    assert validate_sequence(_make_sequence(vertices=verts, faces=neg_faces)).status is QualityStatus.REJECT

    float_faces = np.array([[0.0, 1.0, 2.0]], dtype=np.float32)
    assert validate_sequence(_make_sequence(vertices=verts, faces=float_faces)).status is QualityStatus.REJECT

    bad_verts = verts.copy()
    bad_verts[3, 1, 2] = np.nan
    assert validate_sequence(_make_sequence(vertices=bad_verts, faces=valid_faces)).status is QualityStatus.REJECT


def test_artifact_store_m1_m2_persistence_checksums_and_deletion(tmp_path):
    metadata = MetadataStore(tmp_path / "meta.db")
    store = ArtifactStore(tmp_path / "artifacts", metadata)

    # Privacy invariant: ArtifactStore exposes no frame/packet persistence methods.
    forbidden = [name for name in dir(store) if "frame" in name.lower() or "packet" in name.lower()]
    assert not forbidden

    # M1 sequence without optional M2 fields
    m1_seq = _make_sequence()
    m1_id = store.write_sequence(m1_seq, "owner_1")
    assert m1_id == "owner_1:trajectory:recon-v1"
    with np.load(store.path_for(m1_id)) as npz:
        assert "joints" in npz
        assert "vertices" not in npz
        assert "faces" not in npz

    # M2 sequence with mesh vertices/faces, reprojection errors, and quality flags
    verts = np.arange(10 * 3 * 3, dtype=np.float32).reshape(10, 3, 3)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    reproj = np.full(10, 2.5, dtype=np.float64)
    m2_seq = _make_sequence(
        vertices=verts,
        faces=faces,
        reprojection_errors_px=reproj,
        quality_flags=("verified_m2",),
    )
    m2_seq.reconstruction_version = "mhr-v2"
    m2_id = store.write_sequence(m2_seq, "owner_1")
    with np.load(store.path_for(m2_id)) as npz:
        np.testing.assert_array_equal(npz["vertices"], verts)
        np.testing.assert_array_equal(npz["faces"], faces)
        np.testing.assert_array_equal(npz["reprojection_errors_px"], reproj)
        assert list(npz["quality_flags"]) == ["verified_m2"]

    quality_report = validate_sequence(m2_seq)
    q_id = store.write_quality(quality_report, "owner_1")
    feat_id = store.write_features(
        (
            FeatureRecord("shot-1", "release_height_m", 2.1, "m", True, 0.0, "seq-1"),
        ),
        "owner_1",
        "features-v1",
    )

    ball = BallTrajectory3D(
        timestamps_ns=np.array([0, 33_333_333], dtype=np.int64),
        positions_m=np.array([[0.0, 2.0, 5.0], [0.1, 2.3, 4.7]], dtype=np.float64),
        validity_mask=np.array([True, True]),
        reprojection_errors_px=np.array([1.2, 1.4], dtype=np.float64),
        release_frame_index=0,
        release_timestamp_ns=0,
        release_height_m=2.0,
        confidence=0.92,
    )
    ball_id = store.write_ball_trajectory(ball, "owner_1")
    assert ball_id == "owner_1:ball:ball-v1"
    ball_json = json.loads(store.path_for(ball_id).read_text())
    assert ball_json["release_height_m"] == 2.0
    assert len(ball_json["positions_m"]) == 2

    comparison = ComparisonReport(
        shot_id="shot-1",
        reference_profile_id="pro-1",
        reference_profile_name="Pro Shooter",
        overall_score=86.5,
        grades=(
            CriterionGrade(
                "release_height_m",
                "Release Height",
                2.1,
                2.15,
                2.0,
                2.3,
                "m",
                -0.05,
                92.0,
                "on_target",
                0.9,
                0.42,
            ),
        ),
        limitations=("Synthetic camera test",),
    )
    comp_id = store.write_comparison(comparison, "owner_1")
    assert comp_id == "owner_1:comparison:comparison-v1"
    comp_json = json.loads(store.path_for(comp_id).read_text())
    assert comp_json["overall_score"] == 86.5

    coaching = CoachingReport(
        shot_id="shot-1",
        summary="Consistent release height.",
        tips=(
            CoachingTip(
                "release_height_m",
                "Hold follow-through",
                "Extend wrist cleanly through release.",
                "One-hand form shooting",
                0.42,
                0.9,
            ),
        ),
        limitations=(),
        provider="rule_grounded",
        structured_input_hash="abc123",
    )
    coach_id = store.write_coaching(coaching, "owner_1")
    assert coach_id == "owner_1:coaching:coaching-v1"
    coach_json = json.loads(store.path_for(coach_id).read_text())
    assert coach_json["summary"] == "Consistent release height."

    # Also write an artifact for owner_10 to verify delete_owner doesn't prefix-collide.
    other_id = store.write_coaching(coaching, "owner_10")

    all_owner1_ids = [m1_id, m2_id, q_id, feat_id, ball_id, comp_id, coach_id]
    with metadata.connection() as db:
        rows = {
            row["artifact_id"]: row["checksum"]
            for row in db.execute("SELECT artifact_id, checksum FROM artifacts").fetchall()
        }
    for aid in all_owner1_ids:
        disk_path = store.path_for(aid)
        assert disk_path.exists()
        assert rows[aid] == hashlib.sha256(disk_path.read_bytes()).hexdigest()

    store.delete_owner("owner_1")
    for aid in all_owner1_ids:
        with pytest.raises(FileNotFoundError):
            store.path_for(aid)
    assert store.path_for(other_id).exists()
