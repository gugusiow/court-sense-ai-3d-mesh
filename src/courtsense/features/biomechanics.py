"""Shot phase segmentation and biomechanical feature extraction from 3D pose and ball flight."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from courtsense.domain.models import (
    BallTrajectory3D,
    FeatureRecord,
    ReconstructionSequence,
    Shot,
    ShotPhase,
    ShotPhaseSegment,
)

_UP_AXIS = 1
_UP_VECTOR = np.array([0.0, 1.0, 0.0], dtype=np.float64)


def _validate_shooting_hand(shooting_hand: str) -> str:
    hand = shooting_hand.strip().lower()
    if hand not in ("right", "left"):
        raise ValueError(f"shooting_hand must be 'right' or 'left', got {shooting_hand!r}")
    return hand


def _find_joint_index(sequence: ReconstructionSequence, candidates: Sequence[str]) -> int | None:
    for name in candidates:
        try:
            return sequence.joint_names.index(name)
        except ValueError:
            continue
    return None


def _joint_trajectory(
    sequence: ReconstructionSequence,
    candidates: Sequence[str],
) -> tuple[np.ndarray, np.ndarray] | None:
    idx = _find_joint_index(sequence, candidates)
    if idx is None:
        return None
    coords = np.asarray(sequence.joints[:, idx, :], dtype=np.float64)
    valid = np.asarray(sequence.validity_mask[:, idx], dtype=bool) & np.all(np.isfinite(coords), axis=1)
    return coords, valid


def _interior_angle_series(
    a: tuple[np.ndarray, np.ndarray] | None,
    vertex: tuple[np.ndarray, np.ndarray] | None,
    b: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    if a is None or vertex is None or b is None:
        return None
    a_pts, a_val = a
    v_pts, v_val = vertex
    b_pts, b_val = b
    n_frames = len(v_pts)
    angles = np.full(n_frames, np.nan, dtype=np.float64)
    valid = a_val & v_val & b_val

    for i in np.flatnonzero(valid):
        u = a_pts[i] - v_pts[i]
        v = b_pts[i] - v_pts[i]
        denom = float(np.linalg.norm(u) * np.linalg.norm(v))
        if denom <= 1e-9:
            valid[i] = False
            continue
        cosine = float(np.clip(np.dot(u, v) / denom, -1.0, 1.0))
        angles[i] = float(np.degrees(np.arccos(cosine)))
    return angles, valid


def _vector_vertical_angle_series(
    tail: tuple[np.ndarray, np.ndarray] | None,
    head: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    if tail is None or head is None:
        return None
    t_pts, t_val = tail
    h_pts, h_val = head
    n_frames = len(t_pts)
    angles = np.full(n_frames, np.nan, dtype=np.float64)
    valid = t_val & h_val

    for i in np.flatnonzero(valid):
        vec = h_pts[i] - t_pts[i]
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-9:
            valid[i] = False
            continue
        cosine = float(np.clip(np.dot(vec / norm, _UP_VECTOR), -1.0, 1.0))
        angles[i] = float(np.degrees(np.arccos(cosine)))
    return angles, valid


def _midpoint_trajectory(
    left: tuple[np.ndarray, np.ndarray] | None,
    right: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    if left is not None and right is not None:
        l_pts, l_val = left
        r_pts, r_val = right
        both = l_val & r_val
        pts = 0.5 * (l_pts + r_pts)
        # Fall back to single side if only one is valid on a given frame.
        only_l = l_val & ~r_val
        only_r = r_val & ~l_val
        pts[only_l] = l_pts[only_l]
        pts[only_r] = r_pts[only_r]
        return pts, (l_val | r_val)
    return left if left is not None else right


def _estimate_release_frame(
    sequence: ReconstructionSequence,
    ball: BallTrajectory3D | None,
    wrist: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[int, float]:
    n_frames = len(sequence.timestamps_ns)
    if ball is not None and ball.release_frame_index is not None:
        idx = int(ball.release_frame_index)
        if 0 <= idx < n_frames:
            return idx, max(0.5, float(ball.confidence) if ball.confidence > 0 else 0.95)
    if ball is not None and ball.release_timestamp_ns is not None and n_frames > 0:
        idx = int(np.argmin(np.abs(sequence.timestamps_ns - int(ball.release_timestamp_ns))))
        return idx, max(0.5, float(ball.confidence) if ball.confidence > 0 else 0.9)

    if wrist is not None:
        w_pts, w_val = wrist
        valid_idx = np.flatnonzero(w_val)
        if len(valid_idx) >= 2:
            heights = w_pts[valid_idx, _UP_AXIS]
            min_h = float(np.min(heights))
            max_h = float(np.max(heights))
            span = max_h - min_h
            if span > 1e-4:
                # Locate arrival near peak wrist extension rather than the end of follow-through hold.
                threshold = max_h - 0.03 * span
                for pos, frame_idx in enumerate(valid_idx):
                    if heights[pos] >= threshold and pos > 0:
                        return int(frame_idx), 0.85
            peak_pos = int(np.argmax(heights))
            return int(valid_idx[peak_pos]), 0.7

    return max(0, int(round(0.65 * (n_frames - 1)))), 0.4


def _estimate_load_frame(
    release_idx: int,
    pelvis_or_hip: tuple[np.ndarray, np.ndarray] | None,
    knee_angles: tuple[np.ndarray, np.ndarray] | None,
    wrist: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[int, float]:
    search_end = max(1, release_idx)

    if pelvis_or_hip is not None:
        pts, val = pelvis_or_hip
        pre_valid = np.flatnonzero(val[:search_end])
        if len(pre_valid) >= 1:
            heights = pts[pre_valid, _UP_AXIS]
            if float(np.ptp(heights)) > 1e-4:
                return int(pre_valid[int(np.argmin(heights))]), 0.9

    if knee_angles is not None:
        angles, val = knee_angles
        pre_valid = np.flatnonzero(val[:search_end])
        if len(pre_valid) >= 1:
            return int(pre_valid[int(np.argmin(angles[pre_valid]))]), 0.85

    if wrist is not None:
        pts, val = wrist
        pre_valid = np.flatnonzero(val[:search_end])
        if len(pre_valid) >= 1:
            return int(pre_valid[int(np.argmin(pts[pre_valid, _UP_AXIS]))]), 0.65

    return max(0, release_idx // 3), 0.4


def segment_shot_phases(
    sequence: ReconstructionSequence,
    ball: BallTrajectory3D | None = None,
    shooting_hand: str = "right",
) -> tuple[ShotPhaseSegment, ...]:
    """Segment a shot sequence into monotonically ordered non-overlapping ShotPhaseSegments."""
    hand = _validate_shooting_hand(shooting_hand)
    n_frames = len(sequence.timestamps_ns)
    if n_frames == 0:
        raise ValueError("cannot segment phases for an empty sequence")

    timestamps = np.asarray(sequence.timestamps_ns, dtype=np.int64)

    def make_segment(phase: ShotPhase, start: int, end: int, conf: float) -> ShotPhaseSegment:
        return ShotPhaseSegment(
            phase=phase,
            start_frame=start,
            end_frame=end,
            start_timestamp_ns=int(timestamps[start]),
            end_timestamp_ns=int(timestamps[end]),
            confidence=float(np.clip(conf, 0.0, 1.0)),
        )

    if n_frames == 1:
        return (make_segment(ShotPhase.RELEASE, 0, 0, 0.4),)
    if n_frames == 2:
        return (
            make_segment(ShotPhase.LIFT, 0, 0, 0.45),
            make_segment(ShotPhase.RELEASE, 1, 1, 0.45),
        )
    if n_frames == 3:
        return (
            make_segment(ShotPhase.LOAD, 0, 0, 0.5),
            make_segment(ShotPhase.LIFT, 1, 1, 0.5),
            make_segment(ShotPhase.RELEASE, 2, 2, 0.5),
        )

    wrist = _joint_trajectory(sequence, (f"{hand}_wrist", "wrist"))
    hip = _joint_trajectory(sequence, ("pelvis", f"{hand}_hip", "hip"))
    knee = _joint_trajectory(sequence, (f"{hand}_knee", "knee"))
    ankle = _joint_trajectory(sequence, (f"{hand}_ankle", "ankle"))
    knee_angles = _interior_angle_series(hip, knee, ankle)

    release_idx, rel_conf = _estimate_release_frame(sequence, ball, wrist)
    # Keep release in [2, n_frames - 1] so LOAD and LIFT each have >= 1 frame when possible.
    release_idx = max(2, min(release_idx, n_frames - 1))

    load_idx, load_conf = _estimate_load_frame(release_idx, hip, knee_angles, wrist)
    load_idx = max(0, min(load_idx, release_idx - 2))

    # Release window of +/- 1 frame when enough frames exist around release_idx.
    half_win = 1 if (release_idx - load_idx >= 3 and n_frames - 1 - release_idx >= 2) else 0
    release_start = max(load_idx + 2, release_idx - half_win)
    release_end = min(n_frames - 1, release_idx + half_win)

    load_end = max(0, min(load_idx, release_start - 2))
    lift_start = load_end + 1
    lift_end = release_start - 1

    segments: list[ShotPhaseSegment] = [
        make_segment(ShotPhase.LOAD, 0, load_end, load_conf),
        make_segment(ShotPhase.LIFT, lift_start, lift_end, 0.5 * (load_conf + rel_conf)),
        make_segment(ShotPhase.RELEASE, release_start, release_end, rel_conf),
    ]
    if release_end + 1 <= n_frames - 1:
        segments.append(
            make_segment(ShotPhase.FOLLOW_THROUGH, release_end + 1, n_frames - 1, rel_conf)
        )

    return tuple(segments)


def _phase_map(phases: Sequence[ShotPhaseSegment]) -> dict[ShotPhase, ShotPhaseSegment]:
    return {seg.phase: seg for seg in phases}


def _slice_stats(
    series: tuple[np.ndarray, np.ndarray] | None,
    start: int,
    end: int,
    total_frames: int,
    *,
    reducer: str = "mean",
) -> tuple[float | None, float]:
    if series is None or start > end or start < 0 or end >= total_frames:
        return None, 1.0
    values, valid = series
    seg_valid = valid[start : end + 1]
    seg_len = max(end - start + 1, 1)
    missing_frac = 1.0 - float(np.sum(seg_valid)) / float(seg_len)
    valid_vals = values[start : end + 1][seg_valid]
    if len(valid_vals) == 0:
        return None, 1.0
    if reducer == "min":
        return float(np.min(valid_vals)), missing_frac
    if reducer == "median":
        return float(np.median(valid_vals)), missing_frac
    return float(np.mean(valid_vals)), missing_frac


def extract_biomechanical_features(
    shot: Shot,
    sequence: ReconstructionSequence,
    *,
    ball: BallTrajectory3D | None = None,
    shooting_hand: str = "right",
) -> tuple[list[FeatureRecord], tuple[ShotPhaseSegment, ...]]:
    """Extract phase-aware biomechanical and ball-flight FeatureRecords for a shot."""
    hand = _validate_shooting_hand(shooting_hand)
    other_hand = "left" if hand == "right" else "right"
    n_frames = len(sequence.timestamps_ns)
    if n_frames == 0:
        raise ValueError("cannot extract features from an empty sequence")

    phases = segment_shot_phases(sequence, ball=ball, shooting_hand=hand)
    by_phase = _phase_map(phases)

    shoulder = _joint_trajectory(sequence, (f"{hand}_shoulder", "shoulder"))
    elbow = _joint_trajectory(sequence, (f"{hand}_elbow", "elbow"))
    wrist = _joint_trajectory(sequence, (f"{hand}_wrist", "wrist"))
    hip = _joint_trajectory(sequence, (f"{hand}_hip", "hip", "pelvis"))
    knee = _joint_trajectory(sequence, (f"{hand}_knee", "knee"))
    ankle = _joint_trajectory(sequence, (f"{hand}_ankle", "ankle"))

    pelvis = _joint_trajectory(sequence, ("pelvis",))
    if pelvis is None:
        pelvis = _midpoint_trajectory(
            _joint_trajectory(sequence, (f"{hand}_hip", "hip")),
            _joint_trajectory(sequence, (f"{other_hand}_hip",)),
        )
    torso = _joint_trajectory(sequence, ("torso", "neck"))
    if torso is None:
        torso = _midpoint_trajectory(
            shoulder,
            _joint_trajectory(sequence, (f"{other_hand}_shoulder",)),
        )

    elbow_angles = _interior_angle_series(shoulder, elbow, wrist)
    knee_angles = _interior_angle_series(hip, knee, ankle)
    forearm_vert_angles = _vector_vertical_angle_series(elbow, wrist)
    trunk_vert_angles = _vector_vertical_angle_series(pelvis, torso)

    wrist_heights: tuple[np.ndarray, np.ndarray] | None = None
    if wrist is not None:
        wrist_heights = (wrist[0][:, _UP_AXIS], wrist[1])

    def make_record(name: str, value: float | None, units: str, missing_fraction: float) -> FeatureRecord:
        is_valid = value is not None and bool(np.isfinite(value))
        return FeatureRecord(
            shot_id=shot.shot_id,
            feature_name=name,
            value=float(value) if is_valid else None,
            units=units,
            valid=is_valid,
            missing_data_fraction=float(np.clip(missing_fraction, 0.0, 1.0)) if is_valid else 1.0,
            source_sequence_id=sequence.sequence_id,
        )

    records: list[FeatureRecord] = []

    # 1. set_point_elbow_angle: early-to-mid LIFT shooting pocket elbow angle
    lift_seg = by_phase.get(ShotPhase.LIFT)
    if lift_seg is not None:
        set_end = lift_seg.start_frame + max(0, (lift_seg.end_frame - lift_seg.start_frame) // 2)
        val, miss = _slice_stats(elbow_angles, lift_seg.start_frame, set_end, n_frames, reducer="median")
    else:
        val, miss = None, 1.0
    records.append(make_record("set_point_elbow_angle", val, "degrees", miss))

    # 2. release_elbow_angle
    rel_seg = by_phase.get(ShotPhase.RELEASE)
    if rel_seg is not None:
        val, miss = _slice_stats(elbow_angles, rel_seg.start_frame, rel_seg.end_frame, n_frames, reducer="mean")
    else:
        val, miss = None, 1.0
    records.append(make_record("release_elbow_angle", val, "degrees", miss))

    # 3. mean_elbow_angle
    val, miss = _slice_stats(elbow_angles, 0, n_frames - 1, n_frames, reducer="mean")
    records.append(make_record("mean_elbow_angle", val, "degrees", miss))

    # 4. wrist_height_range
    if wrist_heights is not None and np.any(wrist_heights[1]):
        valid_h = wrist_heights[0][wrist_heights[1]]
        h_range = float(np.ptp(valid_h))
        miss = 1.0 - float(np.sum(wrist_heights[1])) / float(n_frames)
        records.append(make_record("wrist_height_range", h_range, "metres", miss))
    else:
        records.append(make_record("wrist_height_range", None, "metres", 1.0))

    # 5. release_wrist_height
    if rel_seg is not None:
        val, miss = _slice_stats(wrist_heights, rel_seg.start_frame, rel_seg.end_frame, n_frames, reducer="mean")
    else:
        val, miss = None, 1.0
    records.append(make_record("release_wrist_height", val, "metres", miss))

    # 6. knee_flexion_load_angle (interior hip-knee-ankle angle at deepest crouch in LOAD)
    load_seg = by_phase.get(ShotPhase.LOAD)
    if load_seg is not None:
        val, miss = _slice_stats(knee_angles, load_seg.start_frame, load_seg.end_frame, n_frames, reducer="min")
    else:
        val, miss = None, 1.0
    records.append(make_record("knee_flexion_load_angle", val, "degrees", miss))

    # 7. forearm_vertical_alignment_deg (during LIFT)
    if lift_seg is not None:
        val, miss = _slice_stats(
            forearm_vert_angles, lift_seg.start_frame, lift_seg.end_frame, n_frames, reducer="median"
        )
    else:
        val, miss = None, 1.0
    records.append(make_record("forearm_vertical_alignment_deg", val, "degrees", miss))

    # 8. trunk_lean_release_deg (during RELEASE)
    if rel_seg is not None:
        val, miss = _slice_stats(
            trunk_vert_angles, rel_seg.start_frame, rel_seg.end_frame, n_frames, reducer="mean"
        )
    else:
        val, miss = None, 1.0
    records.append(make_record("trunk_lean_release_deg", val, "degrees", miss))

    # 9. follow_through_hold_s
    ft_seg = by_phase.get(ShotPhase.FOLLOW_THROUGH)
    if ft_seg is not None:
        hold_s = max(0.0, float(ft_seg.end_timestamp_ns - ft_seg.start_timestamp_ns) / 1e9)
        records.append(make_record("follow_through_hold_s", hold_s, "seconds", 1.0 - ft_seg.confidence))
    else:
        records.append(make_record("follow_through_hold_s", None, "seconds", 1.0))

    # 10. lift_to_release_duration_s
    if lift_seg is not None and rel_seg is not None:
        rel_mid_ns = (rel_seg.start_timestamp_ns + rel_seg.end_timestamp_ns) // 2
        dur_s = max(0.0, float(rel_mid_ns - lift_seg.start_timestamp_ns) / 1e9)
        miss = 1.0 - min(lift_seg.confidence, rel_seg.confidence)
        records.append(make_record("lift_to_release_duration_s", dur_s, "seconds", miss))
    else:
        records.append(make_record("lift_to_release_duration_s", None, "seconds", 1.0))

    # Optional ball-flight mirrors when BallTrajectory3D is provided
    if ball is not None:
        ball_miss = 0.0 if ball.confidence >= 0.5 else float(np.clip(1.0 - ball.confidence, 0.0, 1.0))
        records.extend(
            [
                make_record("ball_release_height", ball.release_height_m, "metres", ball_miss),
                make_record("ball_release_speed", ball.release_speed_mps, "m/s", ball_miss),
                make_record("ball_release_angle", ball.release_angle_deg, "degrees", ball_miss),
                make_record("ball_apex_height", ball.apex_height_m, "metres", ball_miss),
            ]
        )

    return records, phases
