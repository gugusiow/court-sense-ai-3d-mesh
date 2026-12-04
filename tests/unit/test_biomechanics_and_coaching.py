from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from courtsense.coaching import (
    FORBIDDEN_RAW_MESH_KEYS,
    CoachingProvider,
    HttpLLMCoach,
    RuleGroundedCoach,
    assert_no_raw_mesh_in_payload,
    build_coaching_payload,
)
from courtsense.domain.models import (
    BallTrajectory3D,
    CameraSyncMetrics,
    MultiViewSynchronizationResult,
    Provenance,
    QualityCheck,
    QualityReport,
    QualityStatus,
    ReconstructionSequence,
    Shot,
    ShotPhase,
)
from courtsense.features.biomechanics import (
    extract_biomechanical_features,
    segment_shot_phases,
)
from courtsense.features.comparison import (
    compare_against_reference,
    load_reference_library,
    select_reference_profile,
)

JOINT_NAMES = (
    "pelvis",
    "torso",
    "right_hip",
    "right_knee",
    "right_ankle",
    "right_shoulder",
    "right_elbow",
    "right_wrist",
)


def _make_synthetic_jumpshot_sequence(
    *,
    n_frames: int = 36,
    fps: float = 30.0,
    set_elbow_deg: float = 92.0,
    release_elbow_deg: float = 168.0,
    load_knee_deg: float = 122.0,
    trunk_lean_deg: float = 8.0,
    forearm_tilt_deg: float = 6.0,
) -> tuple[ReconstructionSequence, BallTrajectory3D, Shot]:
    """Construct a realistic 36-frame 3D jump shot with exact analytical joint angles."""
    dt_ns = round(1_000_000_000 / fps)
    timestamps_ns = np.arange(n_frames, dtype=np.int64) * dt_ns
    joints = np.zeros((n_frames, len(JOINT_NAMES), 3), dtype=np.float64)
    validity = np.ones((n_frames, len(JOINT_NAMES)), dtype=bool)

    idx = {name: i for i, name in enumerate(JOINT_NAMES)}

    # Frame layout:
    # 0..8   LOAD (deepest crouch around frame 6-7)
    # 9..17  LIFT (set-point pocket early/mid, upward extension to release)
    # 18..20 RELEASE (release at frame 19)
    # 21..35 FOLLOW_THROUGH (0.50 s hold at peak wrist height)
    release_frame = 19

    upper_arm_len = 0.30
    forearm_len = 0.28
    thigh_len = 0.42
    shin_len = 0.42
    trunk_len = 0.55

    for f in range(n_frames):
        # Hip vertical trajectory: dip during LOAD, rise through LIFT/RELEASE, settle in FT
        if f <= 7:
            crouch = 0.20 * np.sin((np.pi / 2.0) * (f / 7.0))
        elif f <= release_frame:
            t = (f - 7) / (release_frame - 7)
            crouch = 0.20 * (1.0 - t) - 0.25 * t
        else:
            crouch = -0.25

        hip_y = 0.92 - crouch
        pelvis = np.array([0.0, hip_y, 0.0])
        joints[f, idx["pelvis"]] = pelvis
        joints[f, idx["right_hip"]] = np.array([0.12, hip_y, 0.0])

        # Knee flexion angle: deepest (load_knee_deg) during frames 5..8, 172 deg at/after release
        if f <= 4:
            knee_deg = 155.0 - (155.0 - load_knee_deg) * (f / 4.0)
        elif f <= 8:
            knee_deg = load_knee_deg
        elif f <= release_frame:
            t = (f - 8) / (release_frame - 8)
            knee_deg = load_knee_deg + (172.0 - load_knee_deg) * t
        else:
            knee_deg = 172.0

        # Place knee & ankle with exact interior angle knee_deg at knee
        half_bend_rad = np.radians((180.0 - knee_deg) / 2.0)
        hip_pt = joints[f, idx["right_hip"]]
        knee_pt = hip_pt + np.array([0.0, -thigh_len * np.cos(half_bend_rad), thigh_len * np.sin(half_bend_rad)])
        ankle_pt = knee_pt + np.array([0.0, -shin_len * np.cos(half_bend_rad), -shin_len * np.sin(half_bend_rad)])
        joints[f, idx["right_knee"]] = knee_pt
        joints[f, idx["right_ankle"]] = ankle_pt

        # Trunk with exact lean angle from vertical (+Y tilted toward +Z)
        lean_rad = np.radians(trunk_lean_deg)
        torso_pt = pelvis + trunk_len * np.array([0.0, np.cos(lean_rad), np.sin(lean_rad)])
        joints[f, idx["torso"]] = torso_pt
        shoulder_pt = torso_pt + np.array([0.16, 0.05, 0.0])
        joints[f, idx["right_shoulder"]] = shoulder_pt

        # Forearm direction during LIFT/RELEASE: tilted forearm_tilt_deg from vertical (+Y)
        tilt_rad = np.radians(forearm_tilt_deg)
        forearm_dir = np.array([0.0, np.cos(tilt_rad), np.sin(tilt_rad)])

        # Elbow interior angle: set_elbow_deg during early LIFT (9..13), extending to release_elbow_deg at 18..20
        if f <= 8:
            elbow_deg = 78.0
        elif f <= 13:
            elbow_deg = set_elbow_deg
        elif f < 18:
            t = (f - 13) / (18 - 13)
            elbow_deg = set_elbow_deg + (release_elbow_deg - set_elbow_deg) * t
        else:
            elbow_deg = release_elbow_deg

        # Upper arm direction relative to forearm_dir so interior angle(shoulder-elbow-wrist) == elbow_deg
        # cos(elbow_deg) = dot(upper, lower) where upper = shoulder - elbow, lower = wrist - elbow = forearm_dir
        # So upper_unit = cos(elbow_deg) * forearm_dir + sin(elbow_deg) * perp
        # And shoulder - elbow = upper_arm_len * upper_unit => elbow = shoulder - upper_arm_len * upper_unit
        ang_rad = np.radians(elbow_deg)
        perp_dir = np.array([0.0, np.sin(tilt_rad), -np.cos(tilt_rad)])  # orthogonal to forearm_dir
        upper_unit = np.cos(ang_rad) * forearm_dir + np.sin(ang_rad) * perp_dir
        elbow_pt = shoulder_pt - upper_arm_len * upper_unit
        wrist_pt = elbow_pt + forearm_len * forearm_dir
        joints[f, idx["right_elbow"]] = elbow_pt
        joints[f, idx["right_wrist"]] = wrist_pt

    seq = ReconstructionSequence(
        sequence_id="seq-synth-01",
        timestamps_ns=timestamps_ns,
        joints=joints,
        validity_mask=validity,
        joint_names=JOINT_NAMES,
        coordinate_system="world",
        units="metres",
        reconstruction_version="mhr-v1",
        provenance=Provenance.MHR_MULTIVIEW,
        source_pair_count=n_frames,
    )

    ball_positions = np.zeros((n_frames, 3), dtype=np.float64)
    ball_positions[: release_frame + 1] = joints[: release_frame + 1, idx["right_wrist"]] + np.array([0.0, 0.12, 0.0])
    for f in range(release_frame + 1, n_frames):
        dt = (f - release_frame) / fps
        ball_positions[f] = ball_positions[release_frame] + np.array([0.0, 5.4 * dt - 0.5 * 9.81 * dt * dt, 4.7 * dt])

    ball = BallTrajectory3D(
        timestamps_ns=timestamps_ns,
        positions_m=ball_positions,
        validity_mask=np.ones(n_frames, dtype=bool),
        reprojection_errors_px=np.full(n_frames, 0.4),
        release_frame_index=release_frame,
        release_timestamp_ns=int(timestamps_ns[release_frame]),
        release_uncertainty_ns=dt_ns,
        release_position_m=tuple(float(v) for v in ball_positions[release_frame]),
        release_height_m=float(ball_positions[release_frame, 1]),
        release_speed_mps=7.16,
        release_angle_deg=48.9,
        apex_height_m=3.75,
        arc_length_m=4.6,
        fit_residual_m=0.012,
        confidence=0.94,
    )
    shot = Shot(
        shot_id="sess-1:shot-001",
        session_id="sess-1",
        sequence_id=seq.sequence_id,
        start_timestamp_ns=int(timestamps_ns[0]),
        end_timestamp_ns=int(timestamps_ns[-1]),
    )
    return seq, ball, shot


def test_shot_phase_segmentation_and_biomechanical_features() -> None:
    seq, ball, shot = _make_synthetic_jumpshot_sequence(
        set_elbow_deg=92.0,
        release_elbow_deg=168.0,
        load_knee_deg=122.0,
        trunk_lean_deg=8.0,
        forearm_tilt_deg=6.0,
    )

    # Test phase segmentation both with ball and kinematic-only fallback
    phases_with_ball = segment_shot_phases(seq, ball=ball, shooting_hand="right")
    assert [p.phase for p in phases_with_ball] == [
        ShotPhase.LOAD,
        ShotPhase.LIFT,
        ShotPhase.RELEASE,
        ShotPhase.FOLLOW_THROUGH,
    ]
    for a, b in zip(phases_with_ball, phases_with_ball[1:]):
        assert a.start_frame <= a.end_frame < b.start_frame <= b.end_frame
        assert a.end_timestamp_ns < b.start_timestamp_ns

    phases_kinematic = segment_shot_phases(seq, ball=None, shooting_hand="right")
    assert [p.phase for p in phases_kinematic] == [
        ShotPhase.LOAD,
        ShotPhase.LIFT,
        ShotPhase.RELEASE,
        ShotPhase.FOLLOW_THROUGH,
    ]

    features, phases = extract_biomechanical_features(shot, seq, ball=ball, shooting_hand="right")
    by_name = {rec.feature_name: rec for rec in features}

    assert len(phases) == 4
    assert by_name["set_point_elbow_angle"].value == pytest.approx(92.0, abs=1.0)
    assert by_name["release_elbow_angle"].value == pytest.approx(168.0, abs=1.0)
    assert by_name["knee_flexion_load_angle"].value == pytest.approx(122.0, abs=1.0)
    assert by_name["forearm_vertical_alignment_deg"].value == pytest.approx(6.0, abs=1.0)
    assert by_name["trunk_lean_release_deg"].value == pytest.approx(8.0, abs=1.0)
    assert by_name["wrist_height_range"].value > 0.5
    assert by_name["release_wrist_height"].value > 1.8
    assert by_name["follow_through_hold_s"].value > 0.3
    assert by_name["lift_to_release_duration_s"].value > 0.2
    assert by_name["ball_release_height"].value == pytest.approx(ball.release_height_m, abs=1e-6)
    assert by_name["ball_release_speed"].value == pytest.approx(7.16, abs=1e-6)
    assert by_name["ball_release_angle"].value == pytest.approx(48.9, abs=1e-6)
    assert by_name["ball_apex_height"].value == pytest.approx(3.75, abs=1e-6)

    # Short/partial sequence handling (1, 2, 3 frames)
    for k in (1, 2, 3):
        short_seq = ReconstructionSequence(
            sequence_id=f"short-{k}",
            timestamps_ns=seq.timestamps_ns[:k],
            joints=seq.joints[:k],
            validity_mask=seq.validity_mask[:k],
            joint_names=seq.joint_names,
            coordinate_system="world",
            units="metres",
            reconstruction_version="mhr-v1",
            provenance=Provenance.MHR_MULTIVIEW,
            source_pair_count=k,
        )
        short_phases = segment_shot_phases(short_seq)
        assert len(short_phases) == k
        for a, b in zip(short_phases, short_phases[1:]):
            assert a.end_frame < b.start_frame


def test_reference_profile_selection_grading_and_prior_consistency() -> None:
    library = load_reference_library()
    guard = select_reference_profile(library, player_height_cm=183.0)
    wing = select_reference_profile(library, player_height_cm=198.0)
    boundary_wing = select_reference_profile(library, player_height_cm=190.0)
    default_prof = select_reference_profile(library)

    assert guard["profile_id"] == "pro_jumpshot_guard"
    assert wing["profile_id"] == "pro_jumpshot_wing"
    assert boundary_wing["profile_id"] == "pro_jumpshot_wing"
    assert default_prof["profile_id"] == "coach_validated_standard"

    # Build a shot with intentional deviations: low set-point elbow (68 deg) and short release angle
    seq, ball, shot = _make_synthetic_jumpshot_sequence(
        set_elbow_deg=68.0,
        release_elbow_deg=168.0,
        load_knee_deg=122.0,
    )
    features, phases = extract_biomechanical_features(shot, seq, ball=ball)

    # Prior session had set_point_elbow_angle = 88.0 deg
    prior_seq, prior_ball, prior_shot = _make_synthetic_jumpshot_sequence(
        set_elbow_deg=88.0,
        release_elbow_deg=168.0,
        load_knee_deg=122.0,
    )
    prior_features, _ = extract_biomechanical_features(prior_shot, prior_seq, ball=prior_ball)

    quality = QualityReport(
        sequence_id=seq.sequence_id,
        status=QualityStatus.PASS,
        checks=(QualityCheck("shape", True, "ok", "valid"),),
    )

    report = compare_against_reference(
        features,
        phases,
        player_height_cm=183.0,
        prior_session_features=[prior_features],
        quality=quality,
    )
    assert report.reference_profile_id == "pro_jumpshot_guard"
    by_feat = {g.feature_name: g for g in report.grades}

    set_grade = by_feat["set_point_elbow_angle"]
    assert set_grade.band == "needs_work"
    assert set_grade.delta == pytest.approx(68.0 - 92.0, abs=1.0)
    assert set_grade.prior_consistency_delta == pytest.approx(68.0 - 88.0, abs=1.0)
    assert set_grade.replay_timestamp_s > 0.0

    rel_grade = by_feat["release_elbow_angle"]
    assert rel_grade.band == "optimal"
    assert rel_grade.score >= 90.0

    # Missing/unavailable feature handling
    partial_features = [f for f in features if f.feature_name != "trunk_lean_release_deg"]
    partial_report = compare_against_reference(partial_features, phases, player_height_cm=183.0)
    partial_by_feat = {g.feature_name: g for g in partial_report.grades}
    assert partial_by_feat["trunk_lean_release_deg"].band == "unavailable"
    assert partial_by_feat["trunk_lean_release_deg"].player_value is None


def test_coaching_payload_guard_and_grounded_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    seq, ball, shot = _make_synthetic_jumpshot_sequence(
        set_elbow_deg=68.0,
        release_elbow_deg=142.0,
        load_knee_deg=122.0,
    )
    features, phases = extract_biomechanical_features(shot, seq, ball=ball)
    quality = QualityReport(
        sequence_id=seq.sequence_id,
        status=QualityStatus.WARNING,
        checks=(QualityCheck("occlusion", False, "partial_occlusion", "minor wrist occlusion in frame 2"),),
    )
    sync = MultiViewSynchronizationResult(
        reference_camera_id="cam_center",
        groups=(),
        per_camera={
            "cam_center": CameraSyncMetrics("cam_center", 0, 0.0, 0.96, 36, 0),
            "cam_left": CameraSyncMetrics("cam_left", 1_000_000, 0.03, 0.92, 35, 1),
        },
        overall_confidence=0.94,
        tolerance_ns=8_000_000,
    )
    comparison = compare_against_reference(features, phases, player_height_cm=185.0, quality=quality)

    payload = build_coaching_payload(comparison, quality, ball=ball, sync=sync, phases=phases)
    assert_no_raw_mesh_in_payload(payload)
    assert len(payload["structured_input_hash"]) == 64

    # Deterministic hash check
    payload2 = build_coaching_payload(comparison, quality, ball=ball, sync=sync, phases=phases)
    assert payload["structured_input_hash"] == payload2["structured_input_hash"]

    # Reject every forbidden raw mesh/frame key and raw coordinate arrays
    for forbidden_key in FORBIDDEN_RAW_MESH_KEYS:
        bad = copy.deepcopy(payload)
        bad["nested"] = {forbidden_key: [1.0, 2.0, 3.0]}
        with pytest.raises(ValueError):
            assert_no_raw_mesh_in_payload(bad)

    bad_coords = copy.deepcopy(payload)
    bad_coords["leaked_points"] = [[0.1, 0.2, 0.3] for _ in range(12)]
    with pytest.raises(ValueError):
        assert_no_raw_mesh_in_payload(bad_coords)

    # RuleGroundedCoach produces grounded tips citing exact measured values & replay timestamps
    coach: CoachingProvider = RuleGroundedCoach(max_tips=3)
    report = coach.generate(payload)
    assert report.provider == "rule_grounded"
    assert report.structured_input_hash == payload["structured_input_hash"]
    assert len(report.tips) == 3
    assert len(report.limitations) >= 1

    # Lowest-scoring needs_work criteria are prioritized first
    top_criteria = [tip.criterion for tip in report.tips]
    assert "release_elbow_angle" in top_criteria
    assert "set_point_elbow_angle" in top_criteria

    grade_map = {g.feature_name: g for g in comparison.grades}
    for tip in report.tips:
        g = grade_map[tip.criterion]
        assert tip.replay_timestamp_s == pytest.approx(g.replay_timestamp_s, abs=1e-4)
        assert f"{g.player_value:.2f}" in tip.text
        assert f"{g.replay_timestamp_s:.2f}s" in tip.text
        assert tip.drill

    # HttpLLMCoach falls back gracefully when unconfigured
    monkeypatch.delenv("COURTSENSE_LLM_API_URL", raising=False)
    monkeypatch.delenv("COURTSENSE_LLM_API_KEY", raising=False)
    monkeypatch.delenv("COURTSENSE_LLM_MODEL", raising=False)
    unconfigured_llm = HttpLLMCoach()
    fallback_report = unconfigured_llm.generate(payload)
    assert fallback_report.provider == "rule_grounded"

    # HttpLLMCoach rejects raw mesh even before checking transport
    bad_payload = copy.deepcopy(payload)
    bad_payload["vertices"] = [[0.0, 0.0, 0.0]]
    with pytest.raises(ValueError):
        unconfigured_llm.generate(bad_payload)

    # HttpLLMCoach sends only structured JSON and parses structured LLM output
    captured_requests: list[dict] = []

    def fake_transport(url: str, headers: dict[str, str], body: bytes, timeout_s: float) -> dict:
        parsed_body = json.loads(body.decode("utf-8"))
        assert_no_raw_mesh_in_payload(parsed_body)
        captured_requests.append({"url": url, "headers": headers, "body": parsed_body})
        return {
            "summary": "Raise elbow extension at release.",
            "tips": [
                {
                    "criterion": "release_elbow_angle",
                    "title": "Finish high on release",
                    "text": "Measured 142.00 deg vs 156-178 deg target.",
                    "drill": "Wall-extension reps",
                    "replay_timestamp_s": grade_map["release_elbow_angle"].replay_timestamp_s,
                    "confidence": 0.9,
                }
            ],
        }

    llm = HttpLLMCoach(
        api_url="https://example.invalid/v1/chat",
        api_key="test-key",
        model="test-model",
        transport=fake_transport,
    )
    llm_report = llm.generate(payload)
    assert llm_report.provider == "http_llm:test-model"
    assert len(captured_requests) == 1
    assert llm_report.tips[0].criterion == "release_elbow_angle"

    # HttpLLMCoach gracefully falls back on transport/parse failure
    def failing_transport(url: str, headers: dict[str, str], body: bytes, timeout_s: float) -> dict:
        raise TimeoutError("simulated timeout")

    failing_llm = HttpLLMCoach(
        api_url="https://example.invalid/v1/chat",
        api_key="test-key",
        model="test-model",
        transport=failing_transport,
    )
    recovered = failing_llm.generate(payload)
    assert recovered.provider == "rule_grounded"
    assert recovered.structured_input_hash == payload["structured_input_hash"]
