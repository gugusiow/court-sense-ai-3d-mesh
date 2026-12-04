"""Validation and quality reporting."""

from __future__ import annotations

import numpy as np

from courtsense.domain.models import (
    AnonymizationReport,
    MultiViewSynchronizationResult,
    QualityCheck,
    QualityReport,
    QualityStatus,
    ReconstructionSequence,
    SynchronizationResult,
)

FACIAL_LANDMARK_NAMES: frozenset[str] = frozenset(
    {
        "nose",
        "left_eye",
        "right_eye",
        "left_ear",
        "right_ear",
        "mouth_left",
        "mouth_right",
    }
)


def _non_facial_joint_indices(joint_names: tuple[str, ...]) -> list[int]:
    """Return indices of joints excluded from the facial-landmark policy."""
    return [
        idx
        for idx, name in enumerate(joint_names)
        if name.strip().lower() not in FACIAL_LANDMARK_NAMES
    ]


def validate_sequence(
    sequence: ReconstructionSequence,
    synchronization: SynchronizationResult | None = None,
    *,
    multiview_sync: MultiViewSynchronizationResult | None = None,
    anonymization_reports: dict[str, AnonymizationReport] | None = None,
    max_reprojection_error_px: float = 15.0,
) -> QualityReport:
    """Validate reconstructed sequence quality across M1 and M2 signals.

    Facial landmarks in ``FACIAL_LANDMARK_NAMES`` are excluded from numeric
    finiteness and validity-ratio checks so anonymized/blurred faces never
    downgrade or reject an otherwise valid body sequence.
    """
    checks: list[QualityCheck] = []
    hard_failed = False
    warned = False

    def record(check: QualityCheck, *, severity: str = "reject") -> None:
        nonlocal hard_failed, warned
        checks.append(check)
        if not check.passed:
            if severity == "warning":
                warned = True
            else:
                hard_failed = True

    expected_shape = (len(sequence.timestamps_ns), len(sequence.joint_names), 3)
    shape_ok = (
        sequence.joints.shape == expected_shape
        and sequence.validity_mask.shape == expected_shape[:2]
    )
    record(
        QualityCheck(
            "shape",
            shape_ok,
            "shape_invalid",
            "trajectory and validity-mask shapes are consistent",
        )
    )

    timestamps_valid = bool(
        sequence.timestamps_ns.ndim == 1
        and np.all(np.isfinite(sequence.timestamps_ns))
        and np.all(np.diff(sequence.timestamps_ns) > 0)
    )
    record(
        QualityCheck(
            "timestamps",
            timestamps_valid,
            "timestamps_invalid",
            "timestamps are strictly increasing",
        )
    )

    non_facial = _non_facial_joint_indices(sequence.joint_names)
    can_slice_joints = (
        sequence.joints.ndim == 3
        and sequence.validity_mask.ndim == 2
        and len(sequence.joint_names) == sequence.joints.shape[1]
        and sequence.validity_mask.shape[1] == sequence.joints.shape[1]
    )

    if can_slice_joints:
        if non_facial:
            nf_joints = sequence.joints[:, non_facial, :]
            nf_mask = sequence.validity_mask[:, non_facial]
            numeric_ok = bool(np.all(np.isfinite(nf_joints)))
            valid_ratio = float(nf_mask.mean()) if nf_mask.size else 0.0
        else:
            numeric_ok = False
            valid_ratio = 0.0
    else:
        numeric_ok = bool(np.all(np.isfinite(sequence.joints)))
        valid_ratio = (
            float(sequence.validity_mask.mean()) if sequence.validity_mask.size else 0.0
        )

    record(
        QualityCheck(
            "numeric_values",
            numeric_ok,
            "values_invalid",
            "non-facial joint coordinates are finite",
        )
    )
    record(
        QualityCheck(
            "metadata",
            bool(sequence.units and sequence.coordinate_system and sequence.joint_names),
            "metadata_missing",
            "units, coordinate system, and joint names are present",
        )
    )
    record(
        QualityCheck(
            "validity_ratio",
            valid_ratio >= 0.8,
            "too_many_invalid_joints",
            f"valid non-facial joint observation ratio is {valid_ratio:.3f}",
        )
    )

    if synchronization is not None:
        record(
            QualityCheck(
                "synchronization",
                bool(synchronization.pairs),
                "no_synchronized_pairs",
                f"{len(synchronization.pairs)} synchronized pairs available",
            )
        )

    if anonymization_reports is not None:
        anon_ok = all(
            report.unblurred_frames == 0 for report in anonymization_reports.values()
        )
        total_unblurred = sum(
            report.unblurred_frames for report in anonymization_reports.values()
        )
        record(
            QualityCheck(
                "privacy_anonymization",
                anon_ok,
                "unblurred_frames_detected",
                f"{total_unblurred} unblurred frames across {len(anonymization_reports)} cameras",
            )
        )

    if multiview_sync is not None:
        group_count = len(multiview_sync.groups)
        if group_count == 0:
            record(
                QualityCheck(
                    "multiview_synchronization",
                    False,
                    "no_multiview_groups",
                    "0 synchronized multi-view frame groups available",
                ),
                severity="reject",
            )
        elif multiview_sync.overall_confidence < 0.5:
            record(
                QualityCheck(
                    "multiview_synchronization",
                    False,
                    "low_multiview_sync_confidence",
                    f"multi-view sync confidence is {multiview_sync.overall_confidence:.3f}",
                ),
                severity="warning",
            )
        else:
            record(
                QualityCheck(
                    "multiview_synchronization",
                    True,
                    "multiview_sync_ok",
                    f"{group_count} groups synced at confidence {multiview_sync.overall_confidence:.3f}",
                )
            )

    if sequence.reprojection_errors_px is not None:
        errs = np.asarray(sequence.reprojection_errors_px, dtype=np.float64)
        if errs.size > 0:
            all_finite = bool(np.all(np.isfinite(errs)))
            if not all_finite:
                record(
                    QualityCheck(
                        "reprojection_error",
                        False,
                        "reprojection_error_non_finite",
                        "reprojection errors contain non-finite values",
                    ),
                    severity="reject",
                )
            else:
                mean_err = float(np.mean(errs))
                if mean_err > 2.0 * max_reprojection_error_px:
                    record(
                        QualityCheck(
                            "reprojection_error",
                            False,
                            "reprojection_error_excessive",
                            f"mean reprojection error {mean_err:.2f}px exceeds {2.0 * max_reprojection_error_px:.2f}px",
                        ),
                        severity="reject",
                    )
                elif mean_err > max_reprojection_error_px:
                    record(
                        QualityCheck(
                            "reprojection_error",
                            False,
                            "reprojection_error_elevated",
                            f"mean reprojection error {mean_err:.2f}px exceeds {max_reprojection_error_px:.2f}px",
                        ),
                        severity="warning",
                    )
                else:
                    record(
                        QualityCheck(
                            "reprojection_error",
                            True,
                            "reprojection_error_ok",
                            f"mean reprojection error is {mean_err:.2f}px",
                        )
                    )

    if sequence.vertices is not None and sequence.faces is not None:
        verts = np.asarray(sequence.vertices)
        faces = np.asarray(sequence.faces)
        verts_ok = (
            verts.ndim == 3
            and verts.shape[0] == len(sequence.timestamps_ns)
            and verts.shape[1] > 0
            and verts.shape[2] == 3
            and bool(np.all(np.isfinite(verts)))
        )
        faces_ok = (
            verts_ok
            and np.issubdtype(faces.dtype, np.integer)
            and faces.ndim in (2, 3)
            and faces.shape[-1] == 3
            and faces.size > 0
            and bool(np.all((faces >= 0) & (faces < verts.shape[1])))
        )
        record(
            QualityCheck(
                "mesh_integrity",
                verts_ok and faces_ok,
                "mesh_integrity_invalid",
                "mesh vertices are finite and face indices are in bounds",
            )
        )

    if hard_failed:
        status = QualityStatus.REJECT
    elif warned:
        status = QualityStatus.WARNING
    else:
        status = QualityStatus.PASS

    return QualityReport(sequence.sequence_id, status, tuple(checks))
