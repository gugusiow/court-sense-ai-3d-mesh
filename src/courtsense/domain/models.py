"""Explicit domain models for the CourtSense M1 and M2 pipelines."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class Provenance(str, Enum):
    MOCK_SYNTHETIC = "mock_synthetic"
    REAL_RECONSTRUCTION = "real_reconstruction"
    SAM3D_SINGLE_VIEW = "sam3d_single_view"
    MHR_MULTIVIEW = "mhr_multiview"


class ComputeBoundary(str, Enum):
    LOCAL = "local"
    REMOTE_GPU = "remote_gpu"


class RetentionMode(str, Enum):
    NO_RETENTION = "no_retention"
    HISTORY_ONLY = "history_only"
    TRAINING = "training"


class QualityStatus(str, Enum):
    PASS = "pass"
    WARNING = "warning"
    REJECT = "reject"


class ShotPhase(str, Enum):
    LOAD = "load"
    LIFT = "lift"
    RELEASE = "release"
    FOLLOW_THROUGH = "follow_through"


@dataclass(frozen=True)
class ConsentRecord:
    participant_id: str
    analysis_allowed: bool = True
    history_retention_allowed: bool = False
    training_retention_allowed: bool = False
    consent_version: str = "consent-v1"


@dataclass(frozen=True)
class Session:
    session_id: str
    participant_id: str | None
    pipeline_version: str = "pipeline-v1"


@dataclass(frozen=True)
class CameraConfiguration:
    camera_id: str
    view_name: str
    nominal_rate_hz: float
    configuration_version: str = "camera-v1"


@dataclass(frozen=True)
class FramePacket:
    camera_id: str
    timestamp_ns: int
    sequence_number: int
    synthetic: bool = True
    payload: Any = None
    anonymized: bool = False
    face_regions: tuple[tuple[int, int, int, int], ...] = ()


@dataclass(frozen=True)
class SynchronizedFramePair:
    left: FramePacket
    right: FramePacket
    timestamp_delta_ns: int


@dataclass(frozen=True)
class SynchronizationResult:
    pairs: tuple[SynchronizedFramePair, ...]
    unmatched_left: tuple[FramePacket, ...]
    unmatched_right: tuple[FramePacket, ...]
    tolerance_ns: int


@dataclass
class ReconstructionSequence:
    sequence_id: str
    timestamps_ns: np.ndarray
    joints: np.ndarray
    validity_mask: np.ndarray
    joint_names: tuple[str, ...]
    coordinate_system: str
    units: str
    reconstruction_version: str
    provenance: Provenance
    source_pair_count: int
    vertices: np.ndarray | None = None
    faces: np.ndarray | None = None
    reprojection_errors_px: np.ndarray | None = None
    quality_flags: tuple[str, ...] = ()
    mhr_identity_coeffs: np.ndarray | None = None
    mhr_model_params: np.ndarray | None = None


@dataclass(frozen=True)
class QualityCheck:
    name: str
    passed: bool
    reason_code: str
    message: str


@dataclass(frozen=True)
class QualityReport:
    sequence_id: str
    status: QualityStatus
    checks: tuple[QualityCheck, ...]
    quality_version: str = "quality-v1"

    @property
    def eligible_for_training(self) -> bool:
        return self.status is QualityStatus.PASS


@dataclass(frozen=True)
class Shot:
    shot_id: str
    session_id: str
    sequence_id: str
    start_timestamp_ns: int
    end_timestamp_ns: int
    segment_version: str = "segment-v1"


@dataclass(frozen=True)
class FeatureRecord:
    shot_id: str
    feature_name: str
    value: float | None
    units: str
    valid: bool
    missing_data_fraction: float
    source_sequence_id: str
    feature_version: str = "features-v1"


@dataclass(frozen=True)
class CameraCalibration:
    camera_id: str
    view_name: str
    width: int
    height: int
    K: np.ndarray
    D: np.ndarray
    R: np.ndarray
    t: np.ndarray


@dataclass(frozen=True)
class MultiCameraCalibration:
    cameras: dict[str, CameraCalibration]
    reference_camera_id: str
    world_frame: str = "reference_camera"
    units: str = "metres"
    calibration_version: str = "calibration-v1"


@dataclass(frozen=True)
class AnonymizationReport:
    camera_id: str
    total_frames: int
    direct_detections: int
    interpolated_frames: int
    keypoint_fallback_frames: int
    unblurred_frames: int
    detector_backend: str


@dataclass(frozen=True)
class MultiViewFrameGroup:
    group_index: int
    timestamp_ns: int
    frames: dict[str, FramePacket]
    max_timestamp_spread_ns: int


@dataclass(frozen=True)
class CameraSyncMetrics:
    camera_id: str
    offset_ns: int
    lag_frames: float
    confidence: float
    matched_groups: int
    dropped_frames: int


@dataclass(frozen=True)
class MultiViewSynchronizationResult:
    reference_camera_id: str
    groups: tuple[MultiViewFrameGroup, ...]
    per_camera: dict[str, CameraSyncMetrics]
    overall_confidence: float
    tolerance_ns: int
    sync_method: str = "motion_xcorr_v1"


@dataclass(frozen=True)
class BallDetection2D:
    camera_id: str
    frame_index: int
    timestamp_ns: int
    center_px: tuple[float, float]
    radius_px: float
    confidence: float
    source: str = "color_circle"


@dataclass(frozen=True)
class BallTrajectory3D:
    timestamps_ns: np.ndarray
    positions_m: np.ndarray
    validity_mask: np.ndarray
    reprojection_errors_px: np.ndarray
    release_frame_index: int | None = None
    release_timestamp_ns: int | None = None
    release_uncertainty_ns: int | None = None
    release_position_m: tuple[float, float, float] | None = None
    release_height_m: float | None = None
    release_speed_mps: float | None = None
    release_angle_deg: float | None = None
    apex_height_m: float | None = None
    arc_length_m: float | None = None
    fit_residual_m: float | None = None
    confidence: float = 0.0
    ball_version: str = "ball-v1"


@dataclass(frozen=True)
class ShotPhaseSegment:
    phase: ShotPhase
    start_frame: int
    end_frame: int
    start_timestamp_ns: int
    end_timestamp_ns: int
    confidence: float = 1.0


@dataclass(frozen=True)
class CriterionGrade:
    feature_name: str
    display_name: str
    player_value: float | None
    reference_target: float
    acceptable_min: float
    acceptable_max: float
    units: str
    delta: float | None
    score: float
    band: str
    confidence: float
    replay_timestamp_s: float
    prior_consistency_delta: float | None = None
    caveat: str | None = None


@dataclass(frozen=True)
class ComparisonReport:
    shot_id: str
    reference_profile_id: str
    reference_profile_name: str
    overall_score: float
    grades: tuple[CriterionGrade, ...]
    limitations: tuple[str, ...] = ()
    comparison_version: str = "comparison-v1"


@dataclass(frozen=True)
class CoachingTip:
    criterion: str
    title: str
    text: str
    drill: str
    replay_timestamp_s: float
    confidence: float
    source: str = "rule_grounded"


@dataclass(frozen=True)
class CoachingReport:
    shot_id: str
    summary: str
    tips: tuple[CoachingTip, ...]
    limitations: tuple[str, ...]
    provider: str
    structured_input_hash: str
    coaching_version: str = "coaching-v1"
