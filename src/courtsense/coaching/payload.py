"""Strictly structured, privacy-safe JSON payload builder and raw-mesh guard for AI coaching."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from courtsense.domain.models import (
    BallTrajectory3D,
    ComparisonReport,
    MultiViewSynchronizationResult,
    QualityReport,
    QualityStatus,
    ShotPhaseSegment,
)
from courtsense.errors import ValidationError

FORBIDDEN_RAW_MESH_KEYS = frozenset(
    {"vertices", "faces", "raw_frames", "frame_pixels", "joints_sequence", "mhr_model_params"}
)
_MAX_RAW_3D_POINTS_IN_LIST = 10
_MAX_FLAT_NUMERIC_BUFFER = 64


class RawMeshPayloadError(ValidationError, ValueError):
    """Raised when raw mesh, joint sequences, or image frames leak into a coaching payload."""


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.number)) and not isinstance(value, bool)


def _is_3d_numeric_point(value: Any) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) == 3
        and all(_is_number(elem) for elem in value)
    )


def _check_sequence_for_raw_arrays(seq: Sequence[Any], path: str) -> None:
    if len(seq) >= _MAX_RAW_3D_POINTS_IN_LIST and all(_is_3d_numeric_point(item) for item in seq):
        raise RawMeshPayloadError(
            f"Raw 3D coordinate array of length {len(seq)} is forbidden at '{path}'"
        )
    if len(seq) >= 2 and all(
        isinstance(item, (list, tuple))
        and len(item) >= 2
        and all(_is_3d_numeric_point(sub) for sub in item)
        for item in seq
    ):
        raise RawMeshPayloadError(f"Nested 3D coordinate tensor is forbidden at '{path}'")
    if len(seq) >= _MAX_FLAT_NUMERIC_BUFFER and all(_is_number(item) for item in seq):
        raise RawMeshPayloadError(
            f"Large raw numeric buffer of length {len(seq)} is forbidden at '{path}'"
        )


def assert_no_raw_mesh_in_payload(payload: Any, *, _path: str = "payload") -> None:
    """Recursively reject forbidden raw mesh/frame keys and large raw 3D coordinate arrays."""
    if isinstance(payload, np.ndarray):
        raise RawMeshPayloadError(f"Raw numpy ndarray is forbidden in coaching payload at '{_path}'")

    if isinstance(payload, Mapping):
        for key, value in payload.items():
            key_str = str(key)
            if key_str.lower() in FORBIDDEN_RAW_MESH_KEYS:
                raise RawMeshPayloadError(
                    f"Forbidden raw mesh/frame key '{key_str}' detected at '{_path}.{key_str}'"
                )
            assert_no_raw_mesh_in_payload(value, _path=f"{_path}.{key_str}")
        return

    if isinstance(payload, (list, tuple)):
        _check_sequence_for_raw_arrays(payload, _path)
        for idx, item in enumerate(payload):
            assert_no_raw_mesh_in_payload(item, _path=f"{_path}[{idx}]")


def _finite_float(value: float | None, decimals: int = 4) -> float | None:
    if value is None:
        return None
    val = float(value)
    if not np.isfinite(val):
        return None
    return round(val, decimals)


def build_coaching_payload(
    comparison: ComparisonReport,
    quality: QualityReport,
    ball: BallTrajectory3D | None = None,
    sync: MultiViewSynchronizationResult | None = None,
    phases: Sequence[ShotPhaseSegment] | None = None,
) -> dict[str, Any]:
    """Build a strictly structured JSON findings payload without raw mesh or pixel data."""
    limitations: list[str] = list(comparison.limitations)

    failed_checks = [
        {"name": check.name, "reason_code": check.reason_code, "message": check.message}
        for check in quality.checks
        if not check.passed
    ]
    if quality.status is not QualityStatus.PASS and not failed_checks:
        limitations.append(f"Sequence quality status is {quality.status.value}.")

    phases_summary: list[dict[str, Any]] = []
    if phases:
        t0_ns = min(seg.start_timestamp_ns for seg in phases)
        for seg in phases:
            start_s = round(max(0, seg.start_timestamp_ns - t0_ns) / 1e9, 4)
            end_s = round(max(0, seg.end_timestamp_ns - t0_ns) / 1e9, 4)
            phases_summary.append(
                {
                    "phase": seg.phase.value,
                    "start_timestamp_s": start_s,
                    "end_timestamp_s": end_s,
                    "duration_s": round(max(0.0, end_s - start_s), 4),
                    "confidence": round(float(seg.confidence), 3),
                }
            )

    ball_summary: dict[str, Any] | None = None
    if ball is not None:
        release_uncertainty_ms = (
            round(float(ball.release_uncertainty_ns) / 1e6, 2)
            if ball.release_uncertainty_ns is not None
            else None
        )
        ball_summary = {
            "release_height_m": _finite_float(ball.release_height_m, 3),
            "release_speed_mps": _finite_float(ball.release_speed_mps, 3),
            "release_angle_deg": _finite_float(ball.release_angle_deg, 2),
            "apex_height_m": _finite_float(ball.apex_height_m, 3),
            "arc_length_m": _finite_float(ball.arc_length_m, 3),
            "fit_residual_m": _finite_float(ball.fit_residual_m, 4),
            "release_uncertainty_ms": release_uncertainty_ms,
            "confidence": round(float(ball.confidence), 3),
        }
        if ball.confidence < 0.6:
            limitations.append(
                f"Ball trajectory confidence is low ({ball.confidence:.2f}); release metrics may be noisy."
            )

    sync_summary: dict[str, Any] | None = None
    if sync is not None:
        sync_summary = {
            "reference_camera_id": sync.reference_camera_id,
            "overall_confidence": round(float(sync.overall_confidence), 3),
            "tolerance_ms": round(float(sync.tolerance_ns) / 1e6, 2),
            "sync_method": sync.sync_method,
            "matched_groups_count": len(sync.groups),
            "per_camera": {
                cam_id: {
                    "confidence": round(float(metrics.confidence), 3),
                    "matched_groups": int(metrics.matched_groups),
                    "dropped_frames": int(metrics.dropped_frames),
                }
                for cam_id, metrics in sync.per_camera.items()
            },
        }
        if sync.overall_confidence < 0.65:
            limitations.append(
                f"Multi-view synchronization confidence is low ({sync.overall_confidence:.2f})."
            )
        dropped_total = sum(int(m.dropped_frames) for m in sync.per_camera.values())
        if dropped_total > 0:
            limitations.append(f"{dropped_total} frame(s) were dropped during multi-view synchronization.")

    criteria_list = [
        {
            "feature_name": g.feature_name,
            "display_name": g.display_name,
            "player_value": _finite_float(g.player_value, 4),
            "reference_target": round(float(g.reference_target), 4),
            "acceptable_min": round(float(g.acceptable_min), 4),
            "acceptable_max": round(float(g.acceptable_max), 4),
            "units": g.units,
            "delta": _finite_float(g.delta, 4),
            "score": round(float(g.score), 2),
            "band": g.band,
            "confidence": round(float(g.confidence), 3),
            "replay_timestamp_s": round(float(g.replay_timestamp_s), 4),
            "prior_consistency_delta": _finite_float(g.prior_consistency_delta, 4),
            "caveat": g.caveat,
        }
        for g in comparison.grades
    ]

    core_payload: dict[str, Any] = {
        "schema_version": "coaching-payload-v1",
        "shot_id": comparison.shot_id,
        "reference_profile_id": comparison.reference_profile_id,
        "reference_profile_name": comparison.reference_profile_name,
        "overall_score": round(float(comparison.overall_score), 2),
        "criteria": criteria_list,
        "phases": phases_summary,
        "ball_flight": ball_summary,
        "quality": {
            "status": quality.status.value,
            "eligible_for_training": bool(quality.eligible_for_training),
            "failed_checks": failed_checks,
        },
        "synchronization": sync_summary,
        "limitations": list(dict.fromkeys(limitations)),
    }

    assert_no_raw_mesh_in_payload(core_payload)
    canonical = json.dumps(core_payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    core_payload["structured_input_hash"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert_no_raw_mesh_in_payload(core_payload)
    return core_payload
