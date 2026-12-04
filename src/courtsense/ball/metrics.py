"""Release detection and ballistic flight metrics for 3D basketball trajectories."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from courtsense.ball.tracker import _evaluate_ballistic_positions, _fit_ballistic_ols
from courtsense.domain.models import BallTrajectory3D
from courtsense.errors import ValidationError

_SEPARATION_ONSET_STEP_M = 0.025
_BALLISTIC_INLIER_THRESHOLD_M = 0.15


def _fit_ballistic_at_release(
    t_rel_s: np.ndarray,
    positions_m: np.ndarray,
    *,
    up_axis: int,
    gravity_mps2: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Least-squares ballistic fit anchored at t_rel_s == 0."""
    p0, v0 = _fit_ballistic_ols(
        t_rel_s,
        positions_m,
        up_axis=up_axis,
        gravity_mps2=gravity_mps2,
    )
    pred = _evaluate_ballistic_positions(
        t_rel_s, p0, v0, up_axis=up_axis, gravity_mps2=gravity_mps2
    )
    residual_m = float(np.sqrt(np.mean(np.sum((pred - positions_m) ** 2, axis=1))))
    return p0, v0, residual_m


def _estimate_release_with_wrist(
    ball: BallTrajectory3D,
    wrist_positions_3d: np.ndarray,
    wrist_validity: np.ndarray | None,
    *,
    separation_threshold_m: float,
    up_axis: int,
) -> tuple[int, int, float]:
    """Return (release_frame_index, release_uncertainty_ns, sharpness_score)."""
    n_frames = len(ball.timestamps_ns)
    usable = ball.validity_mask.copy()
    if wrist_validity is not None:
        usable &= wrist_validity
    usable &= np.all(np.isfinite(ball.positions_m), axis=1)
    usable &= np.all(np.isfinite(wrist_positions_3d), axis=1)

    usable_idx = np.flatnonzero(usable)
    if len(usable_idx) < 2:
        valid_idx = np.flatnonzero(ball.validity_mask)
        fallback_idx = int(valid_idx[0]) if len(valid_idx) else 0
        dt_ns = (
            int(np.median(np.diff(ball.timestamps_ns)))
            if n_frames >= 2
            else 0
        )
        return fallback_idx, max(0, dt_ns), 0.3

    seps = np.linalg.norm(ball.positions_m[usable_idx] - wrist_positions_3d[usable_idx], axis=1)
    heights = ball.positions_m[usable_idx, up_axis]

    cross_pos: int | None = None
    for k in range(1, len(usable_idx)):
        if seps[k] < separation_threshold_m:
            continue
        moving_up = heights[k] >= heights[k - 1]
        moving_away = seps[k] > seps[k - 1]
        if moving_up and moving_away:
            cross_pos = k
            break

    if cross_pos is None:
        for k in range(len(usable_idx)):
            if seps[k] >= separation_threshold_m:
                cross_pos = k
                break

    if cross_pos is None:
        fallback_idx = int(usable_idx[0])
        dt_ns = int(ball.timestamps_ns[usable_idx[1]] - ball.timestamps_ns[usable_idx[0]])
        return fallback_idx, max(0, dt_ns), 0.35

    onset_pos = cross_pos
    while onset_pos > 0 and (seps[onset_pos] - seps[onset_pos - 1]) > _SEPARATION_ONSET_STEP_M:
        onset_pos -= 1

    release_frame = int(usable_idx[onset_pos])
    cross_frame = int(usable_idx[cross_pos])
    dt_window_ns = int(ball.timestamps_ns[cross_frame] - ball.timestamps_ns[release_frame])
    if dt_window_ns <= 0 and onset_pos + 1 < len(usable_idx):
        dt_window_ns = int(
            ball.timestamps_ns[usable_idx[onset_pos + 1]] - ball.timestamps_ns[release_frame]
        )

    dt_s = max(dt_window_ns * 1e-9, 1e-3)
    sep_slope_mps = float((seps[cross_pos] - seps[onset_pos]) / dt_s)
    sharpness = float(np.clip(sep_slope_mps / 4.0, 0.2, 1.0))
    return release_frame, max(0, dt_window_ns), sharpness


def _estimate_release_fallback(
    ball: BallTrajectory3D,
    *,
    up_axis: int,
    gravity_mps2: float,
) -> tuple[int, int, float]:
    """Fallback to earliest valid post-crouch ballistic flight frame."""
    valid_idx = np.flatnonzero(ball.validity_mask & np.all(np.isfinite(ball.positions_m), axis=1))
    if len(valid_idx) == 0:
        return 0, 0, 0.0
    if len(valid_idx) == 1:
        return int(valid_idx[0]), 0, 0.3

    heights = ball.positions_m[valid_idx, up_axis]
    apex_pos = int(np.argmax(heights))
    start_pos = 0
    if apex_pos > 1:
        crouch_pos = int(np.argmin(heights[: apex_pos + 1]))
        if crouch_pos < apex_pos:
            start_pos = crouch_pos

    # Fit the ballistic arc over the upper post-crouch portion around the apex,
    # then locate the earliest post-crouch frame consistent with free flight.
    post_crouch_count = len(valid_idx) - start_pos
    if post_crouch_count >= 4:
        crouch_h = float(heights[start_pos])
        apex_h = float(heights[apex_pos])
        upper_mask = np.arange(len(valid_idx)) >= start_pos
        if apex_h > crouch_h:
            upper_mask &= heights >= (crouch_h + 0.5 * (apex_h - crouch_h))
        if int(np.sum(upper_mask)) < 3:
            upper_mask = np.arange(len(valid_idx)) >= max(start_pos, apex_pos - 2)

        t_all = (
            ball.timestamps_ns[valid_idx] - ball.timestamps_ns[valid_idx[start_pos]]
        ).astype(np.float64) * 1e-9
        pos_all = ball.positions_m[valid_idx]
        p0, v0 = _fit_ballistic_ols(
            t_all[upper_mask],
            pos_all[upper_mask],
            up_axis=up_axis,
            gravity_mps2=gravity_mps2,
        )
        pred_all = _evaluate_ballistic_positions(
            t_all, p0, v0, up_axis=up_axis, gravity_mps2=gravity_mps2
        )
        dists = np.linalg.norm(pred_all - pos_all, axis=1)
        for k in range(start_pos, len(valid_idx) - 1):
            if dists[k] <= _BALLISTIC_INLIER_THRESHOLD_M:
                dt_ns = int(ball.timestamps_ns[valid_idx[k + 1]] - ball.timestamps_ns[valid_idx[k]])
                return int(valid_idx[k]), max(0, dt_ns), 0.5

    for k in range(start_pos, len(valid_idx) - 1):
        if heights[k + 1] > heights[k]:
            dt_ns = int(ball.timestamps_ns[valid_idx[k + 1]] - ball.timestamps_ns[valid_idx[k]])
            return int(valid_idx[k]), max(0, dt_ns), 0.5

    dt_ns = int(ball.timestamps_ns[valid_idx[1]] - ball.timestamps_ns[valid_idx[0]])
    return int(valid_idx[start_pos]), max(0, dt_ns), 0.4


def _compute_arc_length(
    v0: np.ndarray,
    duration_s: float,
    *,
    up_axis: int,
    gravity_mps2: float,
    steps: int = 200,
) -> float:
    if duration_s <= 0.0:
        return 0.0
    t_grid = np.linspace(0.0, duration_s, steps, dtype=np.float64)
    vel = np.repeat(v0[None, :], steps, axis=0)
    vel[:, up_axis] -= gravity_mps2 * t_grid
    speeds = np.linalg.norm(vel, axis=1)
    return float(np.trapezoid(speeds, t_grid))


def estimate_release_and_flight_metrics(
    ball: BallTrajectory3D,
    wrist_positions_3d: np.ndarray | None = None,
    wrist_validity: np.ndarray | None = None,
    *,
    separation_threshold_m: float = 0.22,
    up_axis: int = 1,
    gravity_mps2: float = 9.80665,
) -> BallTrajectory3D:
    """Estimate shot release frame and compute ballistic flight metrics."""
    if up_axis not in (0, 1, 2):
        raise ValidationError("up_axis must be 0, 1, or 2")
    if separation_threshold_m <= 0.0:
        raise ValidationError("separation_threshold_m must be positive")
    if gravity_mps2 < 0.0:
        raise ValidationError("gravity_mps2 must be non-negative")

    n_frames = len(ball.timestamps_ns)
    if ball.positions_m.shape != (n_frames, 3) or ball.validity_mask.shape != (n_frames,):
        raise ValidationError("ball arrays have inconsistent shapes")

    if wrist_positions_3d is not None:
        wrist_positions_3d = np.asarray(wrist_positions_3d, dtype=np.float64)
        if wrist_positions_3d.shape != (n_frames, 3):
            raise ValidationError("wrist_positions_3d shape must match ball.positions_m")
    if wrist_validity is not None:
        wrist_validity = np.asarray(wrist_validity, dtype=bool)
        if wrist_validity.shape != (n_frames,):
            raise ValidationError("wrist_validity shape must match ball.timestamps_ns")

    if n_frames == 0 or not np.any(ball.validity_mask):
        return replace(ball, confidence=0.0)

    if wrist_positions_3d is not None:
        release_idx, release_uncertainty_ns, sharpness = _estimate_release_with_wrist(
            ball,
            wrist_positions_3d,
            wrist_validity,
            separation_threshold_m=separation_threshold_m,
            up_axis=up_axis,
        )
    else:
        release_idx, release_uncertainty_ns, sharpness = _estimate_release_fallback(
            ball, up_axis=up_axis, gravity_mps2=gravity_mps2
        )

    release_ts_ns = int(ball.timestamps_ns[release_idx])
    flight_mask = (
        ball.validity_mask
        & np.all(np.isfinite(ball.positions_m), axis=1)
        & (np.arange(n_frames) >= release_idx)
    )
    flight_idx = np.flatnonzero(flight_mask)

    if len(flight_idx) == 0:
        return replace(
            ball,
            release_frame_index=release_idx,
            release_timestamp_ns=release_ts_ns,
            release_uncertainty_ns=release_uncertainty_ns,
            confidence=0.0,
        )

    if len(flight_idx) == 1:
        pos = ball.positions_m[flight_idx[0]]
        rel_pos = (float(pos[0]), float(pos[1]), float(pos[2]))
        rel_h = float(pos[up_axis])
        return replace(
            ball,
            release_frame_index=release_idx,
            release_timestamp_ns=release_ts_ns,
            release_uncertainty_ns=release_uncertainty_ns,
            release_position_m=rel_pos,
            release_height_m=rel_h,
            apex_height_m=rel_h,
            arc_length_m=0.0,
            confidence=float(np.clip(0.25 * float(np.mean(ball.validity_mask)), 0.0, 1.0)),
        )

    t_rel_s = (ball.timestamps_ns[flight_idx] - release_ts_ns).astype(np.float64) * 1e-9
    pos_flight = ball.positions_m[flight_idx]
    p0, v0, fit_residual_m = _fit_ballistic_at_release(
        t_rel_s, pos_flight, up_axis=up_axis, gravity_mps2=gravity_mps2
    )

    horiz_axes = [ax for ax in range(3) if ax != up_axis]
    v_horiz = float(math.hypot(float(v0[horiz_axes[0]]), float(v0[horiz_axes[1]])))
    v_up = float(v0[up_axis])

    release_speed_mps = float(np.linalg.norm(v0))
    release_angle_deg = float(math.degrees(math.atan2(v_up, v_horiz)))
    release_height_m = float(p0[up_axis])
    release_position_m = (float(p0[0]), float(p0[1]), float(p0[2]))

    if v_up > 0.0 and gravity_mps2 > 0.0:
        apex_height_m = float(release_height_m + (v_up * v_up) / (2.0 * gravity_mps2))
    else:
        apex_height_m = release_height_m

    arc_length_m = _compute_arc_length(
        v0,
        float(t_rel_s[-1]),
        up_axis=up_axis,
        gravity_mps2=gravity_mps2,
    )

    valid_ratio = float(np.mean(ball.validity_mask))
    fit_score = float(math.exp(-fit_residual_m / 0.10))

    valid_reproj = ball.reprojection_errors_px[flight_idx]
    finite_reproj = valid_reproj[np.isfinite(valid_reproj)]
    if len(finite_reproj) > 0:
        reproj_score = float(math.exp(-float(np.mean(finite_reproj)) / 10.0))
    else:
        reproj_score = 0.5

    confidence = float(
        np.clip(
            0.30 * valid_ratio + 0.35 * fit_score + 0.20 * reproj_score + 0.15 * sharpness,
            0.0,
            1.0,
        )
    )

    return replace(
        ball,
        release_frame_index=release_idx,
        release_timestamp_ns=release_ts_ns,
        release_uncertainty_ns=release_uncertainty_ns,
        release_position_m=release_position_m,
        release_height_m=release_height_m,
        release_speed_mps=release_speed_mps,
        release_angle_deg=release_angle_deg,
        apex_height_m=apex_height_m,
        arc_length_m=arc_length_m,
        fit_residual_m=fit_residual_m,
        confidence=confidence,
    )
