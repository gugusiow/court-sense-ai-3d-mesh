from __future__ import annotations

import builtins
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from courtsense.domain.models import FramePacket
from courtsense.errors import PrivacyViolationError
from courtsense.privacy import (
    CompositeFaceDetector,
    FaceDetection,
    HaarCascadeFaceDetector,
    InMemoryFaceAnonymizer,
    YuNetFaceDetector,
    assert_safe_for_remote_transfer,
    ensure_anonymized,
)


def _make_textured_face_frame(
    height: int,
    width: int,
    face_bbox: tuple[int, int, int, int],
    *,
    bg_bgr: tuple[int, int, int] = (110, 130, 150),
) -> np.ndarray:
    """Create a synthetic BGR frame with uniform background and high-contrast face ROI."""
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[:, :] = bg_bgr

    x, y, w, h = face_bbox
    yy, xx = np.mgrid[0:h, 0:w]
    checker = ((xx // 4 + yy // 4) % 2) * 140 + 70
    roi = np.stack([checker, 255 - checker // 2, checker], axis=-1).astype(np.uint8)
    frame[y : y + h, x : x + w] = roi
    return frame


class _ScriptedDetector:
    backend_name = "scripted"

    def __init__(self, detections_by_call: list[list[FaceDetection]]) -> None:
        self._detections = detections_by_call
        self._call = 0

    def detect(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        if self._call >= len(self._detections):
            return []
        result = self._detections[self._call]
        self._call += 1
        return list(result)


def test_gaussian_blur_modifies_face_roi_preserves_surroundings_and_brightness():
    face_bbox = (100, 60, 80, 80)
    original = _make_textured_face_frame(220, 280, face_bbox)
    original_snapshot = original.copy()

    packet = FramePacket(
        camera_id="cam_a",
        timestamp_ns=1_000_000,
        sequence_number=0,
        synthetic=False,
        payload=original,
        anonymized=False,
    )
    detector = _ScriptedDetector(
        [[FaceDetection(bbox=face_bbox, confidence=0.95, source="scripted")]]
    )
    anonymizer = InMemoryFaceAnonymizer(detector=detector)

    out_frames, report = anonymizer.anonymize_stream([packet])

    assert len(out_frames) == 1
    out_pkt = out_frames[0]
    assert out_pkt.anonymized is True
    assert out_pkt.face_regions == (face_bbox,)
    assert np.array_equal(original, original_snapshot)

    blurred_img = out_pkt.payload
    assert isinstance(blurred_img, np.ndarray)

    x, y, w, h = face_bbox
    inner_orig = original_snapshot[y + 15 : y + h - 15, x + 15 : x + w - 15]
    inner_blur = blurred_img[y + 15 : y + h - 15, x + 15 : x + w - 15]

    assert not np.array_equal(inner_orig, inner_blur)
    assert float(inner_blur.var()) < float(inner_orig.var()) * 0.25
    assert abs(float(inner_blur.mean()) - float(inner_orig.mean())) < 15.0
    assert float(inner_blur.mean()) > 60.0

    # Surrounding background outside the face ROI stays untouched.
    assert np.array_equal(blurred_img[: y - 2, :], original_snapshot[: y - 2, :])
    assert np.array_equal(blurred_img[y + h + 2 :, :], original_snapshot[y + h + 2 :, :])
    assert np.array_equal(blurred_img[:, : x - 2], original_snapshot[:, : x - 2])
    assert np.array_equal(blurred_img[:, x + w + 2 :], original_snapshot[:, x + w + 2 :])

    assert report.camera_id == "cam_a"
    assert report.total_frames == 1
    assert report.direct_detections == 1
    assert report.interpolated_frames == 0
    assert report.keypoint_fallback_frames == 0
    assert report.unblurred_frames == 0


def test_tracking_interpolation_blurs_missed_intermediate_frames():
    boxes = [(40 + 20 * t, 60, 60, 60) for t in range(5)]
    packets = [
        FramePacket(
            camera_id="cam_a",
            timestamp_ns=t * 33_000_000,
            sequence_number=t,
            synthetic=False,
            payload=_make_textured_face_frame(200, 260, boxes[t]),
            anonymized=False,
        )
        for t in range(5)
    ]

    detector = _ScriptedDetector(
        [
            [FaceDetection(bbox=boxes[0], confidence=0.9, source="scripted")],
            [],
            [],
            [],
            [FaceDetection(bbox=boxes[4], confidence=0.9, source="scripted")],
        ]
    )
    anonymizer = InMemoryFaceAnonymizer(detector=detector, max_gap_frames=6)

    out_frames, report = anonymizer.anonymize_stream(packets)

    assert report.direct_detections == 2
    assert report.interpolated_frames == 3
    assert report.unblurred_frames == 0

    for t in (1, 2, 3):
        bx, by, bw, bh = boxes[t]
        assert out_frames[t].anonymized is True
        assert out_frames[t].face_regions == (boxes[t],)
        orig_inner = packets[t].payload[by + 12 : by + bh - 12, bx + 12 : bx + bw - 12]
        blur_inner = out_frames[t].payload[by + 12 : by + bh - 12, bx + 12 : bx + bw - 12]
        assert float(blur_inner.var()) < float(orig_inner.var()) * 0.25


def test_nearest_bbox_propagation_respects_max_gap_frames():
    face_bbox = (80, 60, 50, 50)
    packets = [
        FramePacket(
            camera_id="cam_a",
            timestamp_ns=t * 33_000_000,
            sequence_number=t,
            synthetic=False,
            payload=_make_textured_face_frame(200, 220, face_bbox),
            anonymized=False,
        )
        for t in range(4)
    ]
    detector = _ScriptedDetector(
        [
            [FaceDetection(bbox=face_bbox, confidence=0.9, source="scripted")],
            [],
            [],
            [],
        ]
    )
    anonymizer = InMemoryFaceAnonymizer(
        detector=detector,
        max_gap_frames=2,
        fallback_padding=0.2,
    )

    out_frames, report = anonymizer.anonymize_stream(packets)

    assert report.direct_detections == 1
    assert report.interpolated_frames == 2
    assert report.unblurred_frames == 1
    assert out_frames[1].face_regions == ((70, 50, 70, 70),)
    assert out_frames[2].face_regions == ((70, 50, 70, 70),)
    assert out_frames[3].face_regions == ()
    assert np.array_equal(out_frames[3].payload, packets[3].payload)


def test_head_keypoint_fallback_blurs_when_detector_returns_nothing():
    face_bbox = (85, 75, 50, 50)
    packets = [
        FramePacket(
            camera_id="cam_b",
            timestamp_ns=0,
            sequence_number=0,
            synthetic=False,
            payload=_make_textured_face_frame(220, 220, face_bbox),
            anonymized=False,
        ),
        FramePacket(
            camera_id="cam_b",
            timestamp_ns=33_000_000,
            sequence_number=1,
            synthetic=False,
            payload=_make_textured_face_frame(220, 220, face_bbox),
            anonymized=False,
        ),
    ]
    anonymizer = InMemoryFaceAnonymizer(detector=_ScriptedDetector([[], []]))

    out_frames, report = anonymizer.anonymize_stream(
        packets,
        head_keypoints=[(110.0, 100.0), None],
    )

    assert report.direct_detections == 0
    assert report.interpolated_frames == 0
    assert report.keypoint_fallback_frames == 1
    assert report.unblurred_frames == 1

    assert out_frames[0].anonymized is True
    assert len(out_frames[0].face_regions) == 1
    rx, ry, rw, rh = out_frames[0].face_regions[0]
    assert rx < 110 < rx + rw
    assert ry < 100 < ry + rh
    orig_inner = packets[0].payload[90:110, 95:125]
    blur_inner = out_frames[0].payload[90:110, 95:125]
    assert float(blur_inner.var()) < float(orig_inner.var()) * 0.25

    assert out_frames[1].anonymized is True
    assert out_frames[1].face_regions == ()


def test_boundary_guards_and_metadata_only_packets():
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    unblurred = FramePacket("cam_a", 100, 0, synthetic=False, payload=img, anonymized=False)
    blurred = FramePacket("cam_a", 100, 0, synthetic=False, payload=img, anonymized=True)
    metadata_only = FramePacket("cam_a", 200, 1, synthetic=True, payload=None, anonymized=False)

    with pytest.raises(PrivacyViolationError):
        ensure_anonymized([blurred, unblurred])

    with pytest.raises(PrivacyViolationError):
        assert_safe_for_remote_transfer({"cam_a": [blurred], "cam_b": [unblurred]})

    ensure_anonymized([blurred, metadata_only])
    assert_safe_for_remote_transfer({"cam_a": [blurred], "cam_b": [metadata_only]})

    anonymizer = InMemoryFaceAnonymizer(detector=_ScriptedDetector([]))
    out_frames, report = anonymizer.anonymize_stream([metadata_only])
    assert out_frames[0].payload is None
    assert out_frames[0].anonymized is True
    assert out_frames[0].face_regions == ()
    assert report.total_frames == 1
    assert report.unblurred_frames == 0


def test_multiview_anonymization_and_remote_transfer_guard():
    face_bbox = (60, 50, 50, 50)
    streams = {
        "cam_left": [
            FramePacket(
                camera_id="cam_left",
                timestamp_ns=0,
                sequence_number=0,
                synthetic=False,
                payload=_make_textured_face_frame(180, 200, face_bbox),
                anonymized=False,
            )
        ],
        "cam_right": [
            FramePacket(
                camera_id="cam_right",
                timestamp_ns=0,
                sequence_number=0,
                synthetic=False,
                payload=_make_textured_face_frame(180, 200, face_bbox),
                anonymized=False,
            )
        ],
    }
    detector = _ScriptedDetector(
        [[FaceDetection(bbox=face_bbox, confidence=0.9, source="scripted")], []]
    )
    anonymizer = InMemoryFaceAnonymizer(detector=detector)

    anon_streams, reports = anonymizer.anonymize_multiview(
        streams,
        head_keypoints_by_camera={"cam_right": [(85.0, 75.0)]},
    )

    assert_safe_for_remote_transfer(anon_streams)
    assert reports["cam_left"].direct_detections == 1
    assert reports["cam_right"].keypoint_fallback_frames == 1


def test_composite_yunet_and_haar_detectors(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    # Unavailable defaults degrade gracefully.
    assert YuNetFaceDetector(model_path=None).detect(np.zeros((64, 64, 3), dtype=np.uint8)) == []
    assert YuNetFaceDetector(model_path=tmp_path / "missing.onnx").detect(
        np.zeros((64, 64, 3), dtype=np.uint8)
    ) == []

    # Composite deduplicates overlapping detections and retains distinct ones.
    d1 = _ScriptedDetector(
        [
            [
                FaceDetection((10, 10, 40, 40), 0.95, "yunet"),
                FaceDetection((120, 20, 30, 30), 0.85, "yunet"),
            ]
        ]
    )
    d2 = _ScriptedDetector([[FaceDetection((12, 11, 38, 39), 0.70, "haar_frontal")]])
    composite = CompositeFaceDetector(detectors=[d1, d2])
    merged = composite.detect(np.zeros((100, 200, 3), dtype=np.uint8))
    assert [d.bbox for d in merged] == [(10, 10, 40, 40), (120, 20, 30, 30)]

    # Mocked YuNet clamps out-of-bounds detections and filters by score.
    fake_model = tmp_path / "yunet.onnx"
    fake_model.write_bytes(b"stub")

    class _FakeYN:
        def setInputSize(self, size):
            self.size = size

        def detect(self, image):
            rows = np.array(
                [
                    [-5.0, 10.0, 30.0, 40.0] + [0.0] * 10 + [0.91],
                    [10.0, 10.0, 20.0, 20.0] + [0.0] * 10 + [0.30],
                ],
                dtype=np.float32,
            )
            return 1, rows

    monkeypatch.setattr(
        cv2,
        "FaceDetectorYN",
        SimpleNamespace(create=lambda *args, **kwargs: _FakeYN()),
        raising=False,
    )
    yn = YuNetFaceDetector(model_path=fake_model, score_threshold=0.6)
    yn_hits = yn.detect(np.zeros((80, 100, 3), dtype=np.uint8))
    assert len(yn_hits) == 1
    assert yn_hits[0].bbox == (0, 10, 25, 40)
    assert yn_hits[0].source == "yunet"

    # Mocked Haar verifies frontal + original profile + horizontally flipped profile un-mirroring.
    class _FakeCascade:
        def __init__(self, path: str) -> None:
            self.is_profile = "profile" in path

        def empty(self) -> bool:
            return False

        def detectMultiScale(self, gray, **kwargs):
            if not self.is_profile:
                return np.array([[10, 10, 20, 20]], dtype=np.int32)
            # Distinguish flipped image by checking marker pixel at col 0 vs col 99.
            if gray[0, 0] == 255:
                # On flipped 100px-wide image, box at fx=15, fw=20 -> unflipped x = 100 - 35 = 65.
                return np.array([[15, 20, 20, 20]], dtype=np.int32)
            return np.empty((0, 4), dtype=np.int32)

    monkeypatch.setattr(cv2, "CascadeClassifier", _FakeCascade, raising=False)
    monkeypatch.setattr(cv2, "data", SimpleNamespace(haarcascades="mock/"), raising=False)
    haar = HaarCascadeFaceDetector()
    img = np.zeros((80, 100, 3), dtype=np.uint8)
    img[0, 99] = 255  # Flips to [0, 0] in horizontally flipped grayscale image.
    haar_hits = haar.detect(img)
    assert {(d.bbox, d.source) for d in haar_hits} == {
        ((10, 10, 20, 20), "haar_frontal"),
        ((65, 20, 20, 20), "haar_profile_flipped"),
    }


def test_zero_files_written_to_disk_during_anonymization(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.chdir(tmp_path)
    real_open = builtins.open

    def guarded_open(file, mode="r", *args, **kwargs):
        if any(flag in mode for flag in ("w", "a", "x", "+")):
            raise AssertionError(f"Unexpected file write attempt: {file!r} ({mode})")
        return real_open(file, mode, *args, **kwargs)

    def forbidden_write(*args, **kwargs):
        raise AssertionError("Disk write is forbidden during in-memory anonymization")

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(cv2, "imwrite", forbidden_write)
    monkeypatch.setattr(Path, "write_bytes", forbidden_write)
    monkeypatch.setattr(Path, "write_text", forbidden_write)

    face_bbox = (50, 50, 40, 40)
    pkt = FramePacket(
        camera_id="cam_a",
        timestamp_ns=0,
        sequence_number=0,
        synthetic=False,
        payload=_make_textured_face_frame(160, 160, face_bbox),
        anonymized=False,
    )
    anonymizer = InMemoryFaceAnonymizer(
        detector=_ScriptedDetector([[FaceDetection(face_bbox, 0.9, "scripted")]])
    )
    anonymizer.anonymize_multiview({"cam_a": [pkt]})

    assert list(tmp_path.rglob("*")) == []
