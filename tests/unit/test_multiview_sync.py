import numpy as np
import pytest

from courtsense.domain.models import FramePacket
from courtsense.errors import PrivacyViolationError, SynchronizationError
from courtsense.synchronization.multiview_sync import (
    FACIAL_LANDMARK_NAMES,
    estimate_lag_cross_correlation,
    extract_motion_signal_from_frames,
    extract_motion_signal_from_keypoints,
    synchronize_multiview,
)

STEP_NS = 33_333_333  # ~30 Hz


def _make_packets(
    camera_id: str,
    count: int,
    *,
    payloads: list[np.ndarray] | None = None,
    anonymized: bool = True,
    step_ns: int = STEP_NS,
    start_ns: int = 0,
) -> list[FramePacket]:
    packets: list[FramePacket] = []
    for idx in range(count):
        payload = payloads[idx] if payloads is not None else None
        packets.append(
            FramePacket(
                camera_id=camera_id,
                timestamp_ns=start_ns + idx * step_ns,
                sequence_number=idx,
                synthetic=True,
                payload=payload,
                anonymized=anonymized,
            )
        )
    return packets


def _hand_raise_keypoints(
    num_frames: int,
    cue_center: float,
    *,
    width_frames: float = 4.0,
    amplitude_px: float = 90.0,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Generate [T, K, 2] keypoints with a clear upper-limb hand-raise cue."""
    names = [
        "nose",
        "left_eye",
        "right_eye",
        "left_ear",
        "right_ear",
        "left_shoulder",
        "right_shoulder",
        "right_elbow",
        "right_wrist",
        "left_hip",
        "right_hip",
    ]
    t = np.arange(num_frames, dtype=np.float64)
    # Asymmetric raise-and-hold-drop velocity profile peaking around cue_center.
    lift = np.exp(-0.5 * ((t - cue_center) / width_frames) ** 2)

    kp = np.zeros((num_frames, len(names), 2), dtype=np.float64)
    # Static body baseline positions
    kp[:, :, 0] = 320.0
    kp[:, :, 1] = 240.0
    kp[:, names.index("right_shoulder"), 0] = 350.0
    kp[:, names.index("right_shoulder"), 1] = 200.0
    kp[:, names.index("right_elbow"), 0] = 370.0
    kp[:, names.index("right_elbow"), 1] = 250.0 - 0.55 * amplitude_px * lift
    kp[:, names.index("right_wrist"), 0] = 385.0
    kp[:, names.index("right_wrist"), 1] = 290.0 - amplitude_px * lift

    conf = np.full((num_frames, len(names)), 0.95, dtype=np.float64)
    return kp, names, conf


def _moving_blob_frames(
    num_frames: int,
    cue_center: float,
    *,
    width_frames: float = 4.0,
    height: int = 96,
    width: int = 128,
) -> list[np.ndarray]:
    """Render synthetic anonymized BGR frames with a moving bright upper-region blob."""
    frames: list[np.ndarray] = []
    for idx in range(num_frames):
        img = np.full((height, width, 3), 20, dtype=np.uint8)
        # Simulated already-blurred static face patch in center-top
        img[12:28, 56:72] = 75
        # Moving blob (hand raise cue) in upper region
        phase = float(np.exp(-0.5 * ((idx - cue_center) / width_frames) ** 2))
        cy = int(round(58 - 42 * phase))
        cx = 92
        y0, y1 = max(0, cy - 6), min(height, cy + 7)
        x0, x1 = max(0, cx - 6), min(width, cx + 7)
        img[y0:y1, x0:x1] = (230, 230, 230)
        frames.append(img)
    return frames


def test_rejects_unblurred_payloads_with_privacy_violation():
    raw_frames = _moving_blob_frames(10, cue_center=5.0)
    cam_a = _make_packets("cam_a", 10, payloads=raw_frames, anonymized=True)
    cam_b = _make_packets("cam_b", 10, payloads=raw_frames, anonymized=False)

    with pytest.raises(PrivacyViolationError):
        extract_motion_signal_from_frames(cam_b)

    with pytest.raises(PrivacyViolationError):
        synchronize_multiview({"cam_a": cam_a, "cam_b": cam_b})


def test_recovers_exact_injected_offsets_for_3_camera_keypoint_hand_raise():
    num_frames = 90
    base_center = 40.0
    # cam_1 occurs +5 frames later than cam_0; cam_2 occurs -8 frames earlier than cam_0.
    kp_0, names, conf_0 = _hand_raise_keypoints(num_frames, cue_center=base_center)
    kp_1, _, conf_1 = _hand_raise_keypoints(num_frames, cue_center=base_center + 5.0)
    kp_2, _, conf_2 = _hand_raise_keypoints(num_frames, cue_center=base_center - 8.0)

    streams = {
        "cam_0": _make_packets("cam_0", num_frames),
        "cam_1": _make_packets("cam_1", num_frames),
        "cam_2": _make_packets("cam_2", num_frames),
    }

    result = synchronize_multiview(
        streams,
        reference_camera_id="cam_0",
        keypoints_2d_by_camera={
            "cam_0": (kp_0, names, conf_0),
            "cam_1": (kp_1, names, conf_1),
            "cam_2": (kp_2, names, conf_2),
        },
        tolerance_ns=STEP_NS // 2,
        max_lag_frames=30,
    )

    assert result.reference_camera_id == "cam_0"
    assert result.overall_confidence > 0.7
    assert result.per_camera["cam_0"].lag_frames == pytest.approx(0.0, abs=1e-6)
    assert result.per_camera["cam_0"].offset_ns == 0
    assert result.per_camera["cam_1"].lag_frames == pytest.approx(5.0, abs=0.25)
    assert result.per_camera["cam_2"].lag_frames == pytest.approx(-8.0, abs=0.25)
    assert abs(result.per_camera["cam_1"].offset_ns - (-5 * STEP_NS)) <= STEP_NS // 20
    assert abs(result.per_camera["cam_2"].offset_ns - (8 * STEP_NS)) <= STEP_NS // 20

    # Overlap across [0..89], [-5..84], [+8..97] is ref indices 8..84 -> 77 groups.
    assert len(result.groups) == num_frames - 13
    for group in result.groups:
        assert set(group.frames.keys()) == {"cam_0", "cam_1", "cam_2"}
        assert group.max_timestamp_spread_ns <= STEP_NS // 2
        seq_0 = group.frames["cam_0"].sequence_number
        assert group.frames["cam_1"].sequence_number == seq_0 + 5
        assert group.frames["cam_2"].sequence_number == seq_0 - 8


def test_recovers_exact_injected_offsets_for_3_camera_bgr_moving_blob_frames():
    num_frames = 85
    base_center = 38.0
    frames_0 = _moving_blob_frames(num_frames, cue_center=base_center)
    frames_1 = _moving_blob_frames(num_frames, cue_center=base_center + 5.0)
    frames_2 = _moving_blob_frames(num_frames, cue_center=base_center - 8.0)

    streams = {
        "cam_0": _make_packets("cam_0", num_frames, payloads=frames_0, anonymized=True),
        "cam_1": _make_packets("cam_1", num_frames, payloads=frames_1, anonymized=True),
        "cam_2": _make_packets("cam_2", num_frames, payloads=frames_2, anonymized=True),
    }

    result = synchronize_multiview(
        streams,
        reference_camera_id="cam_0",
        tolerance_ns=STEP_NS // 2,
        max_lag_frames=30,
    )

    assert result.overall_confidence > 0.7
    assert result.per_camera["cam_1"].lag_frames == pytest.approx(5.0, abs=0.35)
    assert result.per_camera["cam_2"].lag_frames == pytest.approx(-8.0, abs=0.35)
    assert len(result.groups) == num_frames - 13
    for group in result.groups:
        seq_0 = group.frames["cam_0"].sequence_number
        assert group.frames["cam_1"].sequence_number == seq_0 + 5
        assert group.frames["cam_2"].sequence_number == seq_0 - 8


def test_facial_landmarks_are_completely_excluded_even_when_nan_or_zero_conf():
    num_frames = 80
    kp_ref, names, conf_ref = _hand_raise_keypoints(num_frames, cue_center=35.0)
    kp_clean, _, conf_clean = _hand_raise_keypoints(num_frames, cue_center=41.0)

    kp_masked = kp_clean.copy()
    conf_masked = conf_clean.copy()
    facial_indices = [
        idx for idx, name in enumerate(names) if name.lower() in FACIAL_LANDMARK_NAMES
    ]
    assert len(facial_indices) == 5
    kp_masked[:, facial_indices, :] = np.nan
    conf_masked[:, facial_indices] = 0.0

    sig_ref = extract_motion_signal_from_keypoints(kp_ref, names, conf_ref)
    sig_clean = extract_motion_signal_from_keypoints(kp_clean, names, conf_clean)
    sig_masked = extract_motion_signal_from_keypoints(kp_masked, names, conf_masked)

    np.testing.assert_array_equal(sig_clean, sig_masked)

    lag_clean, score_clean = estimate_lag_cross_correlation(sig_ref, sig_clean)
    lag_masked, score_masked = estimate_lag_cross_correlation(sig_ref, sig_masked)
    assert lag_clean == pytest.approx(6.0, abs=0.25)
    assert lag_masked == lag_clean
    assert score_masked == score_clean


def test_uncorrelated_noise_and_constant_signals_have_low_confidence():
    rng = np.random.default_rng(42)
    noise_a = rng.normal(0.0, 1.0, size=120)
    noise_b = rng.normal(0.0, 1.0, size=120)

    _, noise_conf = estimate_lag_cross_correlation(noise_a, noise_b, max_lag_frames=40)
    assert noise_conf < 0.4

    const_a = np.full(80, 5.0)
    const_b = np.full(80, 5.0)
    const_lag, const_conf = estimate_lag_cross_correlation(const_a, const_b)
    assert const_lag == 0.0
    assert const_conf == 0.0

    kp_a, names, conf_a = _hand_raise_keypoints(90, cue_center=40.0)
    kp_b, _, conf_b = _hand_raise_keypoints(90, cue_center=43.0)
    sig_a = extract_motion_signal_from_keypoints(kp_a, names, conf_a)
    sig_b = extract_motion_signal_from_keypoints(kp_b, names, conf_b)
    cue_lag, cue_conf = estimate_lag_cross_correlation(sig_a, sig_b)
    assert cue_lag == pytest.approx(3.0, abs=0.25)
    assert cue_conf > 0.7


def test_timestamp_only_synthetic_streams_and_validation_errors():
    streams = {
        "cam_b": _make_packets("cam_b", 5, start_ns=1_000_000),
        "cam_a": _make_packets("cam_a", 5, start_ns=0),
    }
    res = synchronize_multiview(streams, tolerance_ns=2_000_000)
    assert res.reference_camera_id == "cam_a"
    assert res.overall_confidence == 1.0
    assert res.per_camera["cam_b"].offset_ns == 0
    assert len(res.groups) == 5

    with pytest.raises(SynchronizationError):
        synchronize_multiview({"only_one": _make_packets("only_one", 5)})

    with pytest.raises(SynchronizationError):
        synchronize_multiview({"cam_a": _make_packets("cam_a", 5), "cam_b": []})

    with pytest.raises(SynchronizationError):
        synchronize_multiview(streams, reference_camera_id="missing")


def test_min_sync_confidence_gate_and_subframe_lag_interpolation():
    rng = np.random.default_rng(7)
    names = ["NOSE", "mouth_left", "mouth_right", "right_wrist", "left_wrist"]
    kp_a = rng.normal(0.0, 20.0, size=(80, len(names), 2))
    kp_b = rng.normal(0.0, 20.0, size=(80, len(names), 2))
    # Corrupt all facial landmarks (including mixed-case NOSE and mouth_*)
    kp_a[:, :3, :] = np.nan
    kp_b[:, :3, :] = np.inf

    streams = {
        "cam_a": _make_packets("cam_a", 80),
        "cam_b": _make_packets("cam_b", 80),
    }
    with pytest.raises(SynchronizationError):
        synchronize_multiview(
            streams,
            keypoints_2d_by_camera={
                "cam_a": (kp_a, names, None),
                "cam_b": (kp_b, names, None),
            },
            min_sync_confidence=0.6,
        )

    # Sub-frame lag recovery (e.g. +2.4 frames shift)
    t = np.arange(100, dtype=np.float64)
    sig_ref = np.exp(-0.5 * ((t - 40.0) / 3.0) ** 2)
    sig_sub = np.exp(-0.5 * ((t - 42.4) / 3.0) ** 2)
    lag, conf = estimate_lag_cross_correlation(sig_ref, sig_sub, max_lag_frames=20)
    assert lag == pytest.approx(2.4, abs=0.15)
    assert conf > 0.8

