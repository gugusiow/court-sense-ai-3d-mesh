"""Reference profile loading, height-aware selection, and criterion-level grading."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from courtsense.domain.models import (
    ComparisonReport,
    CriterionGrade,
    FeatureRecord,
    QualityReport,
    QualityStatus,
    ShotPhaseSegment,
)

_DEFAULT_REFERENCE_PATH = Path(__file__).resolve().parents[3] / "config" / "references" / "default_references.json"


def load_reference_library(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate a reference biomechanical profile library JSON file."""
    target_path = Path(path) if path is not None else _DEFAULT_REFERENCE_PATH
    if not target_path.is_file():
        raise FileNotFoundError(f"Reference library file not found: {target_path}")
    data = json.loads(target_path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping) or "profiles" not in data or not isinstance(data["profiles"], Mapping):
        raise ValueError(f"Invalid reference library schema in {target_path}")
    return dict(data)


def select_reference_profile(
    library: Mapping[str, Any],
    *,
    reference_profile_id: str | None = None,
    player_height_cm: float | None = None,
) -> dict[str, Any]:
    """Select an explicit reference profile or match one by player height."""
    profiles: Mapping[str, Any] = library["profiles"]
    if not profiles:
        raise ValueError("Reference library contains no profiles")

    if reference_profile_id is not None:
        if reference_profile_id not in profiles:
            raise ValueError(f"Unknown reference_profile_id: {reference_profile_id!r}")
        return dict(profiles[reference_profile_id])

    default_id = library.get("default_profile_id")
    if player_height_cm is not None:
        if not np.isfinite(player_height_cm) or player_height_cm <= 0.0:
            raise ValueError(f"player_height_cm must be positive, got {player_height_cm!r}")
        height = float(player_height_cm)
        # Prefer specialized profiles (excluding the catch-all default) whose height range matches [min, max).
        candidates = [
            (pid, prof)
            for pid, prof in profiles.items()
            if pid != default_id and isinstance(prof.get("height_cm_range"), Sequence) and len(prof["height_cm_range"]) == 2
        ]
        for _, prof in candidates:
            lo, hi = float(prof["height_cm_range"][0]), float(prof["height_cm_range"][1])
            if lo <= height < hi:
                return dict(prof)
        # Clamp to nearest specialized profile if outside explicit bounds.
        if candidates:
            if height >= max(float(p["height_cm_range"][1]) for _, p in candidates):
                tallest = max(candidates, key=lambda item: float(item[1]["height_cm_range"][1]))
                return dict(tallest[1])
            shortest = min(candidates, key=lambda item: float(item[1]["height_cm_range"][0]))
            return dict(shortest[1])

    if default_id is not None and default_id in profiles:
        return dict(profiles[default_id])
    first_key = next(iter(profiles))
    return dict(profiles[first_key])


def _grade_value(
    value: float,
    target: float,
    acceptable_min: float,
    acceptable_max: float,
) -> tuple[float, str]:
    half_tol = max(0.5 * (acceptable_max - acceptable_min), 1e-6)
    dist = abs(value - target)

    if acceptable_min <= value <= acceptable_max:
        optimal_radius = 0.35 * half_tol
        if dist <= optimal_radius:
            score = 100.0 - 10.0 * (dist / max(optimal_radius, 1e-6))
            return float(np.clip(score, 90.0, 100.0)), "optimal"
        span = max(half_tol - optimal_radius, 1e-6)
        score = 90.0 - 20.0 * ((dist - optimal_radius) / span)
        return float(np.clip(score, 70.0, 90.0)), "acceptable"

    excess = (acceptable_min - value) if value < acceptable_min else (value - acceptable_max)
    score = 70.0 * (1.0 - excess / max(2.0 * half_tol, 1e-6))
    return float(np.clip(score, 0.0, 69.99)), "needs_work"


def _phase_replay_timestamp_s(
    phase_name: str | None,
    phases: Sequence[ShotPhaseSegment],
) -> tuple[float, float]:
    if not phases:
        return 0.0, 1.0
    t0_ns = min(seg.start_timestamp_ns for seg in phases)
    if phase_name is not None:
        for seg in phases:
            if seg.phase.value == phase_name:
                mid_ns = (seg.start_timestamp_ns + seg.end_timestamp_ns) // 2
                return round(max(0, mid_ns - t0_ns) / 1e9, 4), float(seg.confidence)
    # Fall back to release segment or first segment if phase was omitted in a partial sequence.
    for seg in phases:
        if seg.phase.value == "release":
            mid_ns = (seg.start_timestamp_ns + seg.end_timestamp_ns) // 2
            return round(max(0, mid_ns - t0_ns) / 1e9, 4), float(seg.confidence) * 0.8
    first = phases[0]
    mid_ns = (first.start_timestamp_ns + first.end_timestamp_ns) // 2
    return round(max(0, mid_ns - t0_ns) / 1e9, 4), float(first.confidence) * 0.7


def _quality_factor_and_limitations(quality: QualityReport | None) -> tuple[float, list[str]]:
    if quality is None:
        return 1.0, []
    limitations: list[str] = []
    if quality.status is QualityStatus.REJECT:
        factor = 0.4
        limitations.append("Sequence quality check status is REJECT; biomechanical grades have low confidence.")
    elif quality.status is QualityStatus.WARNING:
        factor = 0.75
        limitations.append("Sequence quality check reported WARNING; minor tracking gaps may affect accuracy.")
    else:
        factor = 1.0

    for check in quality.checks:
        if not check.passed:
            limitations.append(f"Quality check '{check.name}' failed ({check.reason_code}): {check.message}")
    return factor, limitations


def compare_against_reference(
    features: Sequence[FeatureRecord],
    phases: Sequence[ShotPhaseSegment],
    *,
    reference_profile_id: str | None = None,
    player_height_cm: float | None = None,
    prior_session_features: Sequence[Sequence[FeatureRecord]] | None = None,
    quality: QualityReport | None = None,
    reference_path: str | Path | None = None,
) -> ComparisonReport:
    """Grade biomechanical FeatureRecords against a selected reference shooting profile."""
    library = load_reference_library(reference_path)
    profile = select_reference_profile(
        library,
        reference_profile_id=reference_profile_id,
        player_height_cm=player_height_cm,
    )

    shot_id = features[0].shot_id if features else "unknown_shot"
    feature_map: dict[str, FeatureRecord] = {feat.feature_name: feat for feat in features}

    prior_by_feature: dict[str, list[float]] = {}
    if prior_session_features:
        for session_records in prior_session_features:
            for rec in session_records:
                if rec.valid and rec.value is not None and np.isfinite(rec.value):
                    prior_by_feature.setdefault(rec.feature_name, []).append(float(rec.value))

    quality_factor, limitations = _quality_factor_and_limitations(quality)

    criteria: Mapping[str, Mapping[str, Any]] = profile.get("criteria", {})
    grades: list[CriterionGrade] = []
    weighted_sum = 0.0
    total_weight = 0.0
    unavailable_names: list[str] = []

    for feat_name, spec in criteria.items():
        display_name = str(spec.get("display_name", feat_name))
        target = float(spec["target"])
        acceptable_min = float(spec["acceptable_min"])
        acceptable_max = float(spec["acceptable_max"])
        units = str(spec.get("units", ""))
        weight = float(spec.get("weight", 1.0))
        phase_name = spec.get("phase")

        replay_ts_s, phase_conf = _phase_replay_timestamp_s(phase_name, phases)
        rec = feature_map.get(feat_name)

        if rec is None or not rec.valid or rec.value is None or not np.isfinite(rec.value):
            unavailable_names.append(display_name)
            grades.append(
                CriterionGrade(
                    feature_name=feat_name,
                    display_name=display_name,
                    player_value=None,
                    reference_target=target,
                    acceptable_min=acceptable_min,
                    acceptable_max=acceptable_max,
                    units=units,
                    delta=None,
                    score=0.0,
                    band="unavailable",
                    confidence=0.0,
                    replay_timestamp_s=replay_ts_s,
                    prior_consistency_delta=None,
                    caveat="Measurement unavailable or occluded in sequence.",
                )
            )
            continue

        val = float(rec.value)
        delta = val - target
        score, band = _grade_value(val, target, acceptable_min, acceptable_max)

        obs_conf = max(0.0, min(1.0, 1.0 - float(rec.missing_data_fraction)))
        confidence = float(np.clip(obs_conf * quality_factor * max(phase_conf, 0.5), 0.0, 1.0))

        caveat: str | None = None
        if rec.missing_data_fraction > 0.25:
            caveat = f"{rec.missing_data_fraction * 100:.0f}% missing frames in segment."
        elif confidence < 0.6:
            caveat = "Reduced confidence due to tracking or quality warnings."

        prior_vals = prior_by_feature.get(feat_name)
        prior_delta = (val - float(np.mean(prior_vals))) if prior_vals else None

        grades.append(
            CriterionGrade(
                feature_name=feat_name,
                display_name=display_name,
                player_value=val,
                reference_target=target,
                acceptable_min=acceptable_min,
                acceptable_max=acceptable_max,
                units=units,
                delta=delta,
                score=round(score, 2),
                band=band,
                confidence=round(confidence, 3),
                replay_timestamp_s=replay_ts_s,
                prior_consistency_delta=round(prior_delta, 4) if prior_delta is not None else None,
                caveat=caveat,
            )
        )

        if weight > 0.0:
            weighted_sum += score * weight
            total_weight += weight

    if unavailable_names:
        limitations.append(
            f"Unavailable criteria due to missing inputs or occlusion: {', '.join(unavailable_names)}."
        )

    overall_score = round(weighted_sum / total_weight, 2) if total_weight > 0.0 else 0.0
    return ComparisonReport(
        shot_id=shot_id,
        reference_profile_id=str(profile["profile_id"]),
        reference_profile_name=str(profile["display_name"]),
        overall_score=overall_score,
        grades=tuple(grades),
        limitations=tuple(dict.fromkeys(limitations)),
    )
