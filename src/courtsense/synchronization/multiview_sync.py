"""Multi-view visual and keypoint motion temporal synchronization."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from courtsense.domain.models import (
    CameraSyncMetrics,
    FramePacket,
    MultiViewFrameGroup,
    MultiViewSynchronizationResult,
)
from courtsense.errors import PrivacyViolationError, SynchronizationError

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

_SMOOTH_KERNEL = np.array([0.25, 0.5, 0.25], dtype=np.float64)


def _enforce_anonymized(frames: Sequence[FramePacket]) -> None:
    """Reject any frame packet carrying an unblurred image payload."""
    for frame in frames:
        if frame.payload is not None and not frame.anonymized:
            raise PrivacyViolationError(
                f"Unblurred frame payload rejected at synchronization boundary "
                f"(camera={frame.camera_id}, seq={frame.sequence_number})."
            )


def _landmark_weight(name: str) -> float:
    """Assign higher weight to upper-body/arm cues (wrists/hands > elbows > shoulders)."""
    lowered = name.strip().lower()
    if any(tok in lowered for tok in ("wrist", "hand", "finger", "thumb", "index", "pinky")):
        return 3.0
    if any(tok in lowered for tok in ("elbow", "forearm")):
        return 2.0
    if "shoulder" in lowered:
        return 1.5
    return 1.0


def _smooth_signal(signal: np.ndarray) -> np.ndarray:
    """Apply zero-phase 3-tap smoothing without shifting peak indices."""
    if signal.size < 3:
        return signal.copy()
    padded = np.pad(signal, pad_width=1, mode="edge")
    return np.convolve(padded, _SMOOTH_KERNEL, mode="valid")


def extract_motion_signal_from_keypoints(
    keypoints_2d: np.ndarray,
    keypoint_names: Sequence[str],
    confidences: np.ndarray | None = None,
    *,
    min_confidence: float = 0.2,
) -> np.ndarray:
    """Extract a weighted 1D motion-energy signal from non-facial 2D keypoints.

    Facial landmarks in ``FACIAL_LANDMARK_NAMES`` are excluded before any
    numerical checks, so NaNs, zeros, or zero confidences on facial joints never
    affect or degrade the output.
    """
    kp_arr = np.asarray(keypoints_2d, dtype=np.float64)
    if kp_arr.ndim != 3 or kp_arr.shape[2] != 2:
        raise SynchronizationError(
            f"keypoints_2d must have shape [T, K, 2], got {kp_arr.shape}."
        )
    num_frames, num_kps, _ = kp_arr.shape
    if len(keypoint_names) != num_kps:
        raise SynchronizationError(
            f"keypoint_names length ({len(keypoint_names)}) must match K ({num_kps})."
        )

    conf_arr: np.ndarray | None = None
    if confidences is not None:
        conf_arr = np.asarray(confidences, dtype=np.float64)
        if conf_arr.shape != (num_frames, num_kps):
            raise SynchronizationError(
                f"confidences must have shape {(num_frames, num_kps)}, got {conf_arr.shape}."
            )

    non_facial_indices = [
        idx
        for idx, name in enumerate(keypoint_names)
        if name.strip().lower() not in FACIAL_LANDMARK_NAMES
    ]
    if not non_facial_indices:
        raise SynchronizationError(
            "No non-facial landmarks available for motion signal extraction."
        )

    if num_frames == 0:
        return np.zeros(0, dtype=np.float64)
    if num_frames == 1:
        return np.zeros(1, dtype=np.float64)

    # Slice out non-facial landmarks up front so facial values are never touched.
    nf_kp = kp_arr[:, non_facial_indices, :]
    weights = np.array(
        [_landmark_weight(keypoint_names[idx]) for idx in non_facial_indices],
        dtype=np.float64,
    )

    disp = nf_kp[1:] - nf_kp[:-1]
    speed = np.hypot(disp[..., 0], disp[..., 1])

    valid = (
        np.isfinite(nf_kp[1:]).all(axis=-1)
        & np.isfinite(nf_kp[:-1]).all(axis=-1)
    )
    if conf_arr is not None:
        nf_conf = conf_arr[:, non_facial_indices]
        valid &= (
            np.isfinite(nf_conf[1:])
            & np.isfinite(nf_conf[:-1])
            & (nf_conf[1:] >= min_confidence)
            & (nf_conf[:-1] >= min_confidence)
        )

    masked_weights = np.where(valid, weights[None, :], 0.0)
    safe_speed = np.where(valid, speed, 0.0)
    weight_sums = masked_weights.sum(axis=1)
    step_motion = np.divide(
        (safe_speed * masked_weights).sum(axis=1),
        weight_sums,
        out=np.zeros(num_frames - 1, dtype=np.float64),
        where=weight_sums > 0.0,
    )

    signal = np.zeros(num_frames, dtype=np.float64)
    signal[1:] = step_motion
    return _smooth_signal(signal)


def _to_blurred_gray(payload: object) -> np.ndarray:
    """Convert an anonymized frame payload to smoothed grayscale."""
    if not isinstance(payload, np.ndarray):
        raise SynchronizationError(
            f"Frame payload must be a numpy ndarray, got {type(payload).__name__}."
        )
    if payload.ndim == 3 and payload.shape[2] >= 3:
        gray = cv2.cvtColor(payload[:, :, :3], cv2.COLOR_BGR2GRAY)
    elif payload.ndim == 2:
        gray = payload
    else:
        raise SynchronizationError(
            f"Frame payload must be 2D grayscale or 3D BGR image, got shape {payload.shape}."
        )
    return cv2.GaussianBlur(gray, (5, 5), 0)


def extract_motion_signal_from_frames(frames: Sequence[FramePacket]) -> np.ndarray:
    """Extract an upper-region-weighted frame-difference motion-energy signal."""
    _enforce_anonymized(frames)
    num_frames = len(frames)
    if num_frames == 0:
        return np.zeros(0, dtype=np.float64)
    for frame in frames:
        if frame.payload is None:
            raise SynchronizationError(
                f"Cannot extract visual motion signal when frame payload is None "
                f"(camera={frame.camera_id}, seq={frame.sequence_number})."
            )
    if num_frames == 1:
        _to_blurred_gray(frames[0].payload)
        return np.zeros(1, dtype=np.float64)

    prev_gray = _to_blurred_gray(frames[0].payload)
    height = prev_gray.shape[0]
    row_weights = np.ones((height, 1), dtype=np.float64)
    upper_end = max(1, int(round(0.7 * height)))
    row_weights[:upper_end, :] = 1.5
    weight_norm = float(row_weights.sum() * prev_gray.shape[1])

    signal = np.zeros(num_frames, dtype=np.float64)
    for idx in range(1, num_frames):
        curr_gray = _to_blurred_gray(frames[idx].payload)
        if curr_gray.shape != prev_gray.shape:
            raise SynchronizationError(
                f"Inconsistent frame shapes in camera '{frames[idx].camera_id}': "
                f"{prev_gray.shape} vs {curr_gray.shape}."
            )
        diff = cv2.absdiff(prev_gray, curr_gray).astype(np.float64)
        signal[idx] = float((diff * row_weights).sum() / weight_norm)
        prev_gray = curr_gray

    return _smooth_signal(signal)


def _compute_peak_confidence(corrs: np.ndarray, peak_idx: int, peak_val: float) -> float:
    """Combine peak correlation magnitude with mainlobe-to-sidelobe sharpness."""
    peak = max(0.0, float(peak_val))
    if peak <= 0.0 or corrs.size < 3:
        return 0.0

    half_thresh = 0.5 * peak
    left = peak_idx
    while left > 0 and corrs[left - 1] >= half_thresh and corrs[left - 1] <= corrs[left] + 1e-9:
        left -= 1
    right = peak_idx
    while (
        right + 1 < corrs.size
        and corrs[right + 1] >= half_thresh
        and corrs[right + 1] <= corrs[right] + 1e-9
    ):
        right += 1

    # Always exclude at least +/-2 lags around the main peak so smooth cues are not
    # penalized by their own immediate shoulders.
    left = min(left, max(0, peak_idx - 2))
    right = max(right, min(corrs.size - 1, peak_idx + 2))

    mask = np.ones(corrs.size, dtype=bool)
    mask[left : right + 1] = False
    off_peak = corrs[mask]
    if off_peak.size == 0:
        return 0.0

    max_sidelobe = float(np.max(off_peak))
    bg_med = float(np.median(off_peak))
    mad_sigma = 1.4826 * float(np.median(np.abs(off_peak - bg_med)))
    bg_scale = max(mad_sigma, 0.5 * float(np.std(off_peak)), 1e-6)

    # A clear peak exceeds the highest sidelobe by at least ~35% of its height.
    margin_norm = float(np.clip((peak - max(0.0, max_sidelobe)) / (0.35 * peak), 0.0, 1.0))
    z_score = (peak - bg_med) / bg_scale
    snr_score = float(np.clip((z_score - 1.5) / 5.0, 0.0, 1.0))

    sharpness = 0.6 * margin_norm + 0.4 * snr_score
    return float(np.clip(peak * (0.3 + 0.7 * sharpness), 0.0, 1.0))


def estimate_lag_cross_correlation(
    ref_signal: np.ndarray,
    target_signal: np.ndarray,
    max_lag_frames: int = 60,
) -> tuple[float, float]:
    """Estimate sub-frame lag and [0, 1] confidence via zero-mean normalized cross-correlation.

    Sign convention:
        Positive ``lag_frames`` means ``target_signal`` occurs LATER than
        ``ref_signal`` (``target_signal[t + lag_frames]`` aligns with ``ref_signal[t]``).
    """
    if max_lag_frames < 0:
        raise SynchronizationError("max_lag_frames must be non-negative.")

    ref = np.asarray(ref_signal, dtype=np.float64).ravel()
    tgt = np.asarray(target_signal, dtype=np.float64).ravel()

    min_len = min(ref.size, tgt.size)
    if min_len < 3:
        return (0.0, 0.0)

    ref_centered_global = ref - np.mean(ref)
    tgt_centered_global = tgt - np.mean(tgt)
    global_norm_r = float(np.linalg.norm(ref_centered_global))
    global_norm_t = float(np.linalg.norm(tgt_centered_global))
    if global_norm_r <= 1e-12 or global_norm_t <= 1e-12:
        return (0.0, 0.0)

    min_overlap = max(4, min_len // 4)
    effective_max_lag = min(max_lag_frames, max(0, min_len - min_overlap))

    lags = np.arange(-effective_max_lag, effective_max_lag + 1, dtype=np.int64)
    corrs = np.zeros(lags.size, dtype=np.float64)

    r_energy_floor = 1e-6 * global_norm_r
    t_energy_floor = 1e-6 * global_norm_t

    for i, lag in enumerate(lags):
        t0 = int(max(0, -lag))
        t1 = int(min(ref.size, tgt.size - lag))
        if t1 - t0 < min_overlap:
            continue
        r_ov = ref[t0:t1]
        s_ov = tgt[t0 + int(lag) : t1 + int(lag)]
        r_zero = r_ov - np.mean(r_ov)
        s_zero = s_ov - np.mean(s_ov)
        norm_r = float(np.linalg.norm(r_zero))
        norm_s = float(np.linalg.norm(s_zero))
        if norm_r <= r_energy_floor or norm_s <= t_energy_floor:
            continue
        corrs[i] = float(np.dot(r_zero, s_zero) / (norm_r * norm_s))

    peak_idx = int(np.argmax(corrs))
    peak_lag = float(lags[peak_idx])
    peak_corr = float(corrs[peak_idx])

    if 0 < peak_idx < corrs.size - 1:
        y_m1 = float(corrs[peak_idx - 1])
        y_0 = float(corrs[peak_idx])
        y_p1 = float(corrs[peak_idx + 1])
        denom = y_m1 - 2.0 * y_0 + y_p1
        if denom < -1e-12:
            delta = float(np.clip(0.5 * (y_m1 - y_p1) / denom, -0.5, 0.5))
            peak_lag += delta
            peak_corr = float(np.clip(y_0 - 0.25 * (y_m1 - y_p1) * delta, -1.0, 1.0))

    confidence = _compute_peak_confidence(corrs, peak_idx, peak_corr)
    if confidence <= 0.0:
        return (0.0, 0.0)
    return (peak_lag, confidence)


def _nominal_interval_ns(frames: Sequence[FramePacket]) -> float:
    """Estimate nominal inter-frame interval in nanoseconds."""
    if len(frames) < 2:
        return 33_333_333.0
    diffs = np.diff([f.timestamp_ns for f in frames])
    positive = diffs[diffs > 0]
    if positive.size == 0:
        raise SynchronizationError(
            f"Camera '{frames[0].camera_id}' timestamps must increase monotonically."
        )
    return float(np.median(positive))


def _group_aligned_streams(
    streams: dict[str, Sequence[FramePacket]],
    ref_id: str,
    offsets_ns: dict[str, int],
    tolerance_ns: int,
) -> tuple[MultiViewFrameGroup, ...]:
    """Group aligned N-camera streams 1-to-1 within ``tolerance_ns``."""
    non_ref_ids = [cam_id for cam_id in streams if cam_id != ref_id]
    sorted_streams: dict[str, list[tuple[int, FramePacket]]] = {
        cam_id: sorted(
            ((pkt.timestamp_ns + offsets_ns[cam_id], pkt) for pkt in frames),
            key=lambda item: item[0],
        )
        for cam_id, frames in streams.items()
    }

    next_unused = {cam_id: 0 for cam_id in non_ref_ids}
    groups: list[MultiViewFrameGroup] = []

    for ref_ts, ref_pkt in sorted_streams[ref_id]:
        chosen: dict[str, tuple[int, int, FramePacket]] = {}
        missing = False
        for cam_id in non_ref_ids:
            cam_list = sorted_streams[cam_id]
            ptr = next_unused[cam_id]
            if ptr >= len(cam_list):
                missing = True
                break
            while ptr + 1 < len(cam_list) and abs(cam_list[ptr + 1][0] - ref_ts) <= abs(
                cam_list[ptr][0] - ref_ts
            ):
                ptr += 1
            chosen[cam_id] = (ptr, cam_list[ptr][0], cam_list[ptr][1])

        if missing:
            break

        all_ts = [ref_ts] + [entry[1] for entry in chosen.values()]
        spread = int(max(all_ts) - min(all_ts))
        if spread <= tolerance_ns:
            group_frames = {ref_id: ref_pkt}
            for cam_id, (ptr, _adj_ts, pkt) in chosen.items():
                group_frames[cam_id] = pkt
                next_unused[cam_id] = ptr + 1
            groups.append(
                MultiViewFrameGroup(
                    group_index=len(groups),
                    timestamp_ns=ref_ts,
                    frames=group_frames,
                    max_timestamp_spread_ns=spread,
                )
            )

    return tuple(groups)


def synchronize_multiview(
    streams: dict[str, Sequence[FramePacket]],
    *,
    reference_camera_id: str | None = None,
    keypoints_2d_by_camera: dict[str, tuple[np.ndarray, Sequence[str], np.ndarray | None]]
    | None = None,
    tolerance_ns: int = 40_000_000,
    max_lag_frames: int = 60,
    min_sync_confidence: float = 0.0,
) -> MultiViewSynchronizationResult:
    """Synchronize N >= 2 camera streams using keypoint or visual motion cross-correlation.

    ``CameraSyncMetrics.offset_ns`` is the additive nanosecond shift applied to
    each camera's packet timestamps (``aligned_ts = packet.timestamp_ns + offset_ns``)
    so that positive ``lag_frames`` (target occurs later than reference) yields a
    negative ``offset_ns`` bringing target timestamps into the reference clock.
    """
    if len(streams) < 2:
        raise SynchronizationError(
            f"Multi-view synchronization requires at least 2 cameras, got {len(streams)}."
        )
    if tolerance_ns < 0:
        raise SynchronizationError("tolerance_ns must be non-negative.")
    if max_lag_frames < 0:
        raise SynchronizationError("max_lag_frames must be non-negative.")

    for cam_id, frames in streams.items():
        if not frames:
            raise SynchronizationError(f"Camera stream '{cam_id}' is empty.")
        _enforce_anonymized(frames)

    if reference_camera_id is None:
        ref_id = sorted(streams.keys())[0]
    else:
        if reference_camera_id not in streams:
            raise SynchronizationError(
                f"reference_camera_id '{reference_camera_id}' not found in streams."
            )
        ref_id = reference_camera_id

    signals: dict[str, np.ndarray | None] = {}
    for cam_id, frames in streams.items():
        if keypoints_2d_by_camera is not None and cam_id in keypoints_2d_by_camera:
            kp, kp_names, kp_conf = keypoints_2d_by_camera[cam_id]
            if np.asarray(kp).shape[0] != len(frames):
                raise SynchronizationError(
                    f"Keypoints length ({np.asarray(kp).shape[0]}) does not match "
                    f"frame count ({len(frames)}) for camera '{cam_id}'."
                )
            signals[cam_id] = extract_motion_signal_from_keypoints(kp, kp_names, kp_conf)
        elif all(frame.payload is not None for frame in frames):
            signals[cam_id] = extract_motion_signal_from_frames(frames)
        elif all(frame.payload is None for frame in frames):
            signals[cam_id] = None
        else:
            raise SynchronizationError(
                f"Camera stream '{cam_id}' mixes None and image payloads without keypoints."
            )

    nominal_dt_ns = _nominal_interval_ns(streams[ref_id])
    lags_frames: dict[str, float] = {ref_id: 0.0}
    offsets_ns: dict[str, int] = {ref_id: 0}
    confidences: dict[str, float] = {ref_id: 1.0}

    ref_sig = signals[ref_id]
    non_ref_confidences: list[float] = []

    for cam_id in streams:
        if cam_id == ref_id:
            continue
        tgt_sig = signals[cam_id]
        if ref_sig is None or tgt_sig is None:
            lag = 0.0
            conf = 1.0
        else:
            lag, conf = estimate_lag_cross_correlation(
                ref_sig, tgt_sig, max_lag_frames=max_lag_frames
            )
        if conf < min_sync_confidence:
            raise SynchronizationError(
                f"Synchronization confidence {conf:.3f} for camera '{cam_id}' "
                f"is below min_sync_confidence {min_sync_confidence:.3f}."
            )
        lags_frames[cam_id] = lag
        offsets_ns[cam_id] = -int(round(lag * nominal_dt_ns))
        confidences[cam_id] = conf
        non_ref_confidences.append(conf)

    groups = _group_aligned_streams(streams, ref_id, offsets_ns, tolerance_ns)
    matched_count = len(groups)

    per_camera = {
        cam_id: CameraSyncMetrics(
            camera_id=cam_id,
            offset_ns=offsets_ns[cam_id],
            lag_frames=lags_frames[cam_id],
            confidence=confidences[cam_id],
            matched_groups=matched_count,
            dropped_frames=len(streams[cam_id]) - matched_count,
        )
        for cam_id in streams
    }

    overall_confidence = min(non_ref_confidences) if non_ref_confidences else 1.0

    return MultiViewSynchronizationResult(
        reference_camera_id=ref_id,
        groups=groups,
        per_camera=per_camera,
        overall_confidence=overall_confidence,
        tolerance_ns=tolerance_ns,
    )
