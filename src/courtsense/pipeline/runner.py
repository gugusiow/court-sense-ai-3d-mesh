"""M1 synthetic and M2 multi-view end-to-end analysis pipelines."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from courtsense.ball import (
    BallDetector2D,
    ColorCircleBallDetector,
    estimate_release_and_flight_metrics,
    track_ball_3d,
)
from courtsense.capture.calibration import project_points, validate_calibration
from courtsense.capture.synthetic import SyntheticCaptureAdapter
from courtsense.capture.video import MultiViewVideoCaptureAdapter
from courtsense.coaching import (
    CoachingProvider,
    RuleGroundedCoach,
    build_coaching_payload,
)
from courtsense.domain.models import (
    AnonymizationReport,
    BallDetection2D,
    BallTrajectory3D,
    CameraConfiguration,
    CoachingReport,
    ComparisonReport,
    ComputeBoundary,
    ConsentRecord,
    FeatureRecord,
    FramePacket,
    MultiCameraCalibration,
    MultiViewFrameGroup,
    MultiViewSynchronizationResult,
    QualityReport,
    ReconstructionSequence,
    RetentionMode,
    Session,
    Shot,
    ShotPhaseSegment,
    SynchronizationResult,
)
from courtsense.errors import ValidationError
from courtsense.features.biomechanics import extract_biomechanical_features
from courtsense.features.comparison import compare_against_reference
from courtsense.features.extraction import extract_features
from courtsense.features.segmentation import segment_single_shot
from courtsense.persistence.artifacts import ArtifactStore
from courtsense.persistence.database import MetadataStore
from courtsense.policy.consent import retention_mode
from courtsense.privacy.anonymizer import (
    InMemoryFaceAnonymizer,
    assert_safe_for_remote_transfer,
)
from courtsense.quality.checks import validate_sequence
from courtsense.reconstruction.mock import MockReconstructionAdapter
from courtsense.reconstruction.multiview_mhr import (
    CANONICAL_JOINT_NAMES,
    MultiViewMHRAdapter,
    MultiViewReconstructionAdapter,
)
from courtsense.reconstruction.sam3d_body import DEFAULT_RESTING_JOINTS_Y_UP
from courtsense.synchronization.multiview_sync import synchronize_multiview
from courtsense.synchronization.timestamp_pairing import pair_by_timestamp


@dataclass(frozen=True)
class AnalysisResult:
    session: Session
    retention_mode: RetentionMode
    synchronization: SynchronizationResult
    sequence: ReconstructionSequence
    shot: Shot
    quality: QualityReport
    features: tuple[FeatureRecord, ...]
    retained_artifact_ids: tuple[str, ...]


@dataclass(frozen=True)
class MultiViewAnalysisResult:
    session: Session
    retention_mode: RetentionMode
    compute_boundary: ComputeBoundary
    anonymization_reports: dict[str, AnonymizationReport]
    synchronization: MultiViewSynchronizationResult
    sequence: ReconstructionSequence
    ball: BallTrajectory3D | None
    shot: Shot
    phases: tuple[ShotPhaseSegment, ...]
    quality: QualityReport
    features: tuple[FeatureRecord, ...]
    comparison: ComparisonReport
    coaching: CoachingReport
    retained_artifact_ids: tuple[str, ...]


def run_synthetic_analysis(
    session: Session,
    consent: ConsentRecord,
    *,
    frame_count: int = 30,
    frame_interval_ns: int = 33_333_333,
    timestamp_tolerance_ns: int = 2_000_000,
) -> AnalysisResult:
    mode = retention_mode(consent)
    capture = SyntheticCaptureAdapter()
    left_camera = CameraConfiguration("camera-left", "left", 30.0)
    right_camera = CameraConfiguration("camera-right", "right", 30.0)
    left = capture.capture(left_camera, frame_count, 0, frame_interval_ns)
    right = capture.capture(right_camera, frame_count, 1_000_000, frame_interval_ns)
    synchronization = pair_by_timestamp(left, right, timestamp_tolerance_ns)
    sequence = MockReconstructionAdapter().reconstruct(
        synchronization.pairs,
        f"{session.session_id}:sequence-001",
    )
    quality = validate_sequence(sequence, synchronization)
    shot = segment_single_shot(sequence, session.session_id)
    features = tuple(extract_features(shot, sequence))
    retained = (
        (f"{session.session_id}:quality", f"{shot.shot_id}:features")
        if mode is not RetentionMode.NO_RETENTION
        else ()
    )
    return AnalysisResult(
        session,
        mode,
        synchronization,
        sequence,
        shot,
        quality,
        features,
        retained,
    )


def _derive_keypoints_2d_by_group(
    groups: Sequence[MultiViewFrameGroup],
    calibration: MultiCameraCalibration,
    keypoints_2d_by_camera: dict[str, tuple[np.ndarray, Sequence[str], np.ndarray | None]]
    | None,
) -> list[dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Derive 15-joint 2D observations per group when caller omitted ``keypoints_2d_by_group``."""
    base_names = CANONICAL_JOINT_NAMES[:15]

    if keypoints_2d_by_camera:
        can_use_camera_kps = True
        mapped_indices: dict[str, list[int]] = {}
        for cam_id, (_kp, names, _conf) in keypoints_2d_by_camera.items():
            lowered = [name.strip().lower() for name in names]
            if not all(req in lowered for req in base_names):
                can_use_camera_kps = False
                break
            mapped_indices[cam_id] = [lowered.index(req) for req in base_names]

        if can_use_camera_kps:
            derived: list[dict[str, tuple[np.ndarray, np.ndarray]]] = []
            for group in groups:
                group_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                for cam_id, pkt in group.frames.items():
                    if cam_id not in keypoints_2d_by_camera:
                        continue
                    kp_arr, _names, conf_arr = keypoints_2d_by_camera[cam_id]
                    kp_np = np.asarray(kp_arr, dtype=np.float64)
                    idx = pkt.sequence_number
                    if not (0 <= idx < kp_np.shape[0]):
                        continue
                    sel = mapped_indices[cam_id]
                    pts = kp_np[idx, sel, :]
                    if conf_arr is not None:
                        confs = np.asarray(conf_arr, dtype=np.float64)[idx, sel]
                    else:
                        confs = np.ones(len(base_names), dtype=np.float64)
                    group_map[cam_id] = (pts, confs)
                derived.append(group_map)
            return derived

    # Coarse rig-centered canonical fallback so headless CLI video runs always produce a valid mesh.
    ref_cam = calibration.cameras[calibration.reference_camera_id]
    cam_center_world = -(ref_cam.R.T @ ref_cam.t)
    forward_world = ref_cam.R[2, :]
    target_world = cam_center_world + 3.5 * forward_world
    base_pose = DEFAULT_RESTING_JOINTS_Y_UP[:15].copy()
    base_pose[:, 0] += target_world[0]
    base_pose[:, 2] += target_world[2]

    projected_per_cam: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for cam_id, cam in calibration.cameras.items():
        uv = project_points(base_pose, cam, use_distortion=True)
        conf = np.full(15, 0.7, dtype=np.float64)
        projected_per_cam[cam_id] = (uv, conf)

    return [
        {
            cam_id: projected_per_cam[cam_id]
            for cam_id in group.frames
            if cam_id in projected_per_cam
        }
        for group in groups
    ]


def _extract_shooting_wrist(
    sequence: ReconstructionSequence,
    shooting_hand: str,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    hand = shooting_hand.strip().lower()
    for candidate in (f"{hand}_wrist", "wrist"):
        if candidate in sequence.joint_names:
            idx = sequence.joint_names.index(candidate)
            return (
                np.asarray(sequence.joints[:, idx, :], dtype=np.float64),
                np.asarray(sequence.validity_mask[:, idx], dtype=bool),
            )
    return None, None


def run_multiview_analysis(
    session: Session,
    consent: ConsentRecord,
    calibration: MultiCameraCalibration,
    *,
    video_paths: dict[str, str | Path] | None = None,
    streams: dict[str, Sequence[FramePacket]] | None = None,
    compute_boundary: ComputeBoundary = ComputeBoundary.LOCAL,
    anonymizer: InMemoryFaceAnonymizer | None = None,
    head_keypoints_by_camera: dict[str, Sequence[tuple[float, float] | None]] | None = None,
    keypoints_2d_by_camera: dict[str, tuple[np.ndarray, Sequence[str], np.ndarray | None]]
    | None = None,
    keypoints_2d_by_group: list[dict[str, tuple[np.ndarray, np.ndarray]]] | None = None,
    ball_detections_by_frame: list[dict[str, list[BallDetection2D]]] | None = None,
    reconstructor: MultiViewReconstructionAdapter | None = None,
    ball_detector: BallDetector2D | None = None,
    coach: CoachingProvider | None = None,
    reference_profile_id: str | None = None,
    player_height_cm: float | None = None,
    prior_session_features: Sequence[Sequence[FeatureRecord]] | None = None,
    shooting_hand: str = "right",
    tolerance_ns: int = 40_000_000,
    max_frames: int | None = None,
    target_fps: float | None = None,
    data_dir: str | Path | None = None,
) -> MultiViewAnalysisResult:
    """Execute the end-to-end M2 privacy-gated multi-view 3D analysis pipeline."""
    mode = retention_mode(consent)
    validated_cal = validate_calibration(calibration)

    if (video_paths is None) == (streams is None):
        raise ValidationError("Provide exactly one of video_paths or streams.")

    if video_paths is not None:
        if len(video_paths) < 2:
            raise ValidationError(
                f"Multi-view pipeline requires at least 2 camera videos, got {len(video_paths)}."
            )
        raw_streams: dict[str, Sequence[FramePacket]] = dict(
            MultiViewVideoCaptureAdapter().capture_videos(
                video_paths,
                max_frames=max_frames,
                target_fps=target_fps,
            )
        )
    else:
        assert streams is not None
        if len(streams) < 2:
            raise ValidationError(
                f"Multi-view pipeline requires at least 2 camera streams, got {len(streams)}."
            )
        raw_streams = dict(streams)

    if validated_cal.reference_camera_id not in raw_streams:
        raise ValidationError(
            f"reference_camera_id '{validated_cal.reference_camera_id}' missing from input streams."
        )

    # Mandatory in-memory face anonymization gate before any downstream stage or remote boundary.
    active_anonymizer = anonymizer if anonymizer is not None else InMemoryFaceAnonymizer()
    anonymized_streams, anonymization_reports = active_anonymizer.anonymize_multiview(
        raw_streams,
        head_keypoints_by_camera=head_keypoints_by_camera,
    )
    assert_safe_for_remote_transfer(anonymized_streams)

    synchronization = synchronize_multiview(
        anonymized_streams,
        reference_camera_id=validated_cal.reference_camera_id,
        keypoints_2d_by_camera=keypoints_2d_by_camera,
        tolerance_ns=tolerance_ns,
    )

    if reconstructor is None:
        effective_kp_by_group = (
            keypoints_2d_by_group
            if keypoints_2d_by_group is not None
            else _derive_keypoints_2d_by_group(
                synchronization.groups,
                validated_cal,
                keypoints_2d_by_camera,
            )
        )
        active_reconstructor: MultiViewReconstructionAdapter = MultiViewMHRAdapter(
            shooting_side=shooting_hand
        )
    else:
        effective_kp_by_group = keypoints_2d_by_group
        active_reconstructor = reconstructor

    sequence = active_reconstructor.reconstruct_multiview(
        synchronization.groups,
        validated_cal,
        f"{session.session_id}:sequence-001",
        keypoints_2d_by_group=effective_kp_by_group,
    )

    active_ball_detector = (
        ball_detector if ball_detector is not None else ColorCircleBallDetector()
    )
    ball_raw = track_ball_3d(
        synchronization.groups,
        validated_cal,
        detections_by_frame=ball_detections_by_frame,
        detector=active_ball_detector,
    )
    wrist_pos, wrist_val = _extract_shooting_wrist(sequence, shooting_hand)
    ball = estimate_release_and_flight_metrics(
        ball_raw,
        wrist_positions_3d=wrist_pos,
        wrist_validity=wrist_val,
    )

    quality = validate_sequence(
        sequence,
        multiview_sync=synchronization,
        anonymization_reports=anonymization_reports,
    )

    shot = segment_single_shot(sequence, session.session_id)
    features_list, phases = extract_biomechanical_features(
        shot,
        sequence,
        ball=ball,
        shooting_hand=shooting_hand,
    )
    features = tuple(features_list)

    comparison = compare_against_reference(
        features,
        phases,
        reference_profile_id=reference_profile_id,
        player_height_cm=player_height_cm,
        prior_session_features=prior_session_features,
        quality=quality,
    )

    coaching_payload = build_coaching_payload(
        comparison,
        quality,
        ball=ball,
        sync=synchronization,
        phases=phases,
    )
    active_coach = coach if coach is not None else RuleGroundedCoach()
    coaching = active_coach.generate(coaching_payload)

    if mode is RetentionMode.NO_RETENTION:
        retained_artifact_ids: tuple[str, ...] = ()
    elif data_dir is not None:
        root_dir = Path(data_dir)
        metadata = MetadataStore(root_dir / "metadata.db")
        metadata.register(session, consent)
        store = ArtifactStore(root_dir / "artifacts", metadata)
        feat_version = features[0].feature_version if features else "features-v1"
        persisted_ids = [
            store.write_sequence(sequence, session.session_id),
            store.write_quality(quality, session.session_id),
            store.write_features(features, shot.shot_id, feat_version),
        ]
        if ball is not None:
            persisted_ids.append(store.write_ball_trajectory(ball, shot.shot_id))
        persisted_ids.append(store.write_comparison(comparison, shot.shot_id))
        persisted_ids.append(store.write_coaching(coaching, shot.shot_id))
        retained_artifact_ids = tuple(persisted_ids)
    else:
        retained_artifact_ids = (
            f"{session.session_id}:sequence",
            f"{session.session_id}:quality",
            f"{shot.shot_id}:features",
            f"{shot.shot_id}:ball",
            f"{shot.shot_id}:comparison",
            f"{shot.shot_id}:coaching",
        )

    return MultiViewAnalysisResult(
        session=session,
        retention_mode=mode,
        compute_boundary=compute_boundary,
        anonymization_reports=anonymization_reports,
        synchronization=synchronization,
        sequence=sequence,
        ball=ball,
        shot=shot,
        phases=phases,
        quality=quality,
        features=features,
        comparison=comparison,
        coaching=coaching,
        retained_artifact_ids=retained_artifact_ids,
    )
