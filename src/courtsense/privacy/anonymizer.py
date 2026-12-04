"""Privacy-first in-memory face detection and Gaussian-feather anonymization gate."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
import math
import os
from pathlib import Path
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from courtsense.domain.models import AnonymizationReport, FramePacket
from courtsense.errors import PrivacyViolationError, ValidationError

BBox = tuple[int, int, int, int]


@dataclass(frozen=True)
class FaceDetection:
    """Detected face bounding box ``(x, y, w, h)`` clamped to frame bounds."""

    bbox: BBox
    confidence: float
    source: str


@runtime_checkable
class FaceDetector(Protocol):
    """Protocol for in-memory BGR face detectors."""

    def detect(self, frame_bgr: np.ndarray) -> list[FaceDetection]: ...


def _clamp_bbox(
    x: float,
    y: float,
    w: float,
    h: float,
    frame_width: int,
    frame_height: int,
) -> BBox | None:
    """Clamp a ``(x, y, w, h)`` box to ``[0, frame_width) x [0, frame_height)``."""
    if frame_width <= 0 or frame_height <= 0 or w <= 0 or h <= 0:
        return None
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(w) and math.isfinite(h)):
        return None

    x1 = max(0, int(math.floor(x)))
    y1 = max(0, int(math.floor(y)))
    x2 = min(frame_width, int(math.ceil(x + w)))
    y2 = min(frame_height, int(math.ceil(y + h)))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2 - x1, y2 - y1)


def _pad_bbox(
    bbox: BBox,
    padding: float,
    frame_width: int,
    frame_height: int,
) -> BBox | None:
    """Expand a bbox by ``padding`` fraction on each side and clamp to frame bounds."""
    x, y, w, h = bbox
    pad_w = w * padding
    pad_h = h * padding
    return _clamp_bbox(
        x - pad_w,
        y - pad_h,
        w + 2.0 * pad_w,
        h + 2.0 * pad_h,
        frame_width,
        frame_height,
    )


def _bbox_iou_and_containment(a: BBox, b: BBox) -> tuple[float, float]:
    """Compute IoU and intersection-over-smaller-area containment ratio."""
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0, 0.0

    inter = float((ix2 - ix1) * (iy2 - iy1))
    area_a = float(aw * ah)
    area_b = float(bw * bh)
    union = area_a + area_b - inter
    iou = inter / union if union > 0.0 else 0.0
    containment = inter / min(area_a, area_b) if min(area_a, area_b) > 0.0 else 0.0
    return iou, containment


def _deduplicate_detections(
    detections: Sequence[FaceDetection],
    *,
    iou_threshold: float = 0.4,
    containment_threshold: float = 0.75,
) -> list[FaceDetection]:
    """Suppress duplicate/overlapping face detections, keeping higher-confidence hits."""
    if not detections:
        return []

    ordered = sorted(
        detections,
        key=lambda d: (d.confidence, d.bbox[2] * d.bbox[3]),
        reverse=True,
    )
    kept: list[FaceDetection] = []
    for candidate in ordered:
        if candidate.bbox[2] <= 0 or candidate.bbox[3] <= 0:
            continue
        overlaps = False
        for existing in kept:
            iou, containment = _bbox_iou_and_containment(candidate.bbox, existing.bbox)
            if iou >= iou_threshold or containment >= containment_threshold:
                overlaps = True
                break
        if not overlaps:
            kept.append(candidate)
    return kept


def _as_bgr_uint8(frame_bgr: np.ndarray) -> np.ndarray | None:
    """Normalize an image array into contiguous 3-channel uint8 BGR, or None if invalid."""
    if not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0 or frame_bgr.ndim < 2:
        return None
    if frame_bgr.ndim == 2:
        converted = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
    elif frame_bgr.ndim == 3 and frame_bgr.shape[2] == 3:
        converted = frame_bgr
    elif frame_bgr.ndim == 3 and frame_bgr.shape[2] == 4:
        converted = cv2.cvtColor(frame_bgr, cv2.COLOR_BGRA2BGR)
    else:
        return None
    if converted.dtype != np.uint8:
        converted = np.clip(converted, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(converted)


class YuNetFaceDetector:
    """Face detector backed by OpenCV's YuNet ONNX model (``cv2.FaceDetectorYN``)."""

    backend_name = "yunet"

    def __init__(
        self,
        model_path: str | Path | None = None,
        score_threshold: float = 0.6,
    ) -> None:
        self.model_path: Path | None = Path(model_path) if model_path is not None else None
        self.score_threshold = float(score_threshold)
        self._detector: object | None = None
        self._input_size: tuple[int, int] | None = None

    @property
    def available(self) -> bool:
        return (
            self.model_path is not None
            and self.model_path.is_file()
            and hasattr(cv2, "FaceDetectorYN")
        )

    def _ensure_detector(self, width: int, height: int) -> object | None:
        if not self.available or self.model_path is None:
            return None
        size = (width, height)
        if self._detector is None:
            self._detector = cv2.FaceDetectorYN.create(
                str(self.model_path),
                "",
                size,
                self.score_threshold,
            )
            self._input_size = size
        elif self._input_size != size:
            self._detector.setInputSize(size)  # type: ignore[attr-defined]
            self._input_size = size
        return self._detector

    def detect(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        img = _as_bgr_uint8(frame_bgr)
        if img is None:
            return []
        height, width = img.shape[:2]
        detector = self._ensure_detector(width, height)
        if detector is None:
            return []

        _, raw_faces = detector.detect(img)  # type: ignore[attr-defined]
        if raw_faces is None or len(raw_faces) == 0:
            return []

        detections: list[FaceDetection] = []
        for row in np.asarray(raw_faces):
            if row.shape[0] < 15:
                continue
            conf = float(row[14])
            if conf < self.score_threshold:
                continue
            clamped = _clamp_bbox(
                float(row[0]),
                float(row[1]),
                float(row[2]),
                float(row[3]),
                width,
                height,
            )
            if clamped is not None:
                detections.append(
                    FaceDetection(bbox=clamped, confidence=conf, source="yunet")
                )
        return _deduplicate_detections(detections)


class HaarCascadeFaceDetector:
    """Frontal + left/right profile Haar cascade face detector using OpenCV cascades."""

    backend_name = "haar"

    def __init__(
        self,
        scale_factor: float = 1.1,
        min_neighbors: int = 4,
        min_size: tuple[int, int] = (24, 24),
    ) -> None:
        self.scale_factor = float(scale_factor)
        self.min_neighbors = int(min_neighbors)
        self.min_size = (int(min_size[0]), int(min_size[1]))
        self._frontal = self._load_cascade("haarcascade_frontalface_default.xml")
        self._profile = self._load_cascade("haarcascade_profileface.xml")

    @staticmethod
    def _load_cascade(filename: str) -> object | None:
        cascade_cls = getattr(cv2, "CascadeClassifier", None)
        data_mod = getattr(cv2, "data", None)
        haar_dir = getattr(data_mod, "haarcascades", None) if data_mod is not None else None
        if cascade_cls is None or not haar_dir:
            return None
        path = os.path.join(haar_dir, filename)
        try:
            classifier = cascade_cls(path)
        except Exception:
            return None
        if classifier is None or classifier.empty():
            return None
        return classifier

    @property
    def available(self) -> bool:
        return self._frontal is not None or self._profile is not None

    def _detect_rects(self, classifier: object, gray: np.ndarray) -> np.ndarray:
        rects = classifier.detectMultiScale(  # type: ignore[attr-defined]
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
        )
        if rects is None or len(rects) == 0:
            return np.empty((0, 4), dtype=np.int32)
        return np.asarray(rects, dtype=np.int32).reshape(-1, 4)

    def detect(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        if not self.available:
            return []
        img = _as_bgr_uint8(frame_bgr)
        if img is None:
            return []

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape[:2]
        detections: list[FaceDetection] = []

        if self._frontal is not None:
            for x, y, w, h in self._detect_rects(self._frontal, gray):
                clamped = _clamp_bbox(float(x), float(y), float(w), float(h), width, height)
                if clamped is not None:
                    detections.append(
                        FaceDetection(bbox=clamped, confidence=0.8, source="haar_frontal")
                    )

        if self._profile is not None:
            for x, y, w, h in self._detect_rects(self._profile, gray):
                clamped = _clamp_bbox(float(x), float(y), float(w), float(h), width, height)
                if clamped is not None:
                    detections.append(
                        FaceDetection(bbox=clamped, confidence=0.7, source="haar_profile")
                    )

            flipped_gray = cv2.flip(gray, 1)
            for fx, fy, fw, fh in self._detect_rects(self._profile, flipped_gray):
                unflipped_x = width - (int(fx) + int(fw))
                clamped = _clamp_bbox(
                    float(unflipped_x), float(fy), float(fw), float(fh), width, height
                )
                if clamped is not None:
                    detections.append(
                        FaceDetection(
                            bbox=clamped,
                            confidence=0.7,
                            source="haar_profile_flipped",
                        )
                    )

        return _deduplicate_detections(detections)


class CompositeFaceDetector:
    """Runs multiple face detectors and merges/deduplicates detections."""

    def __init__(
        self,
        detectors: Sequence[FaceDetector] | None = None,
        yunet_model_path: str | Path | None = None,
        *,
        iou_threshold: float = 0.4,
    ) -> None:
        self.iou_threshold = float(iou_threshold)
        if detectors is not None:
            self.detectors: tuple[FaceDetector, ...] = tuple(detectors)
        else:
            configured: list[FaceDetector] = []
            yunet = YuNetFaceDetector(model_path=yunet_model_path)
            if yunet.available:
                configured.append(yunet)
            configured.append(HaarCascadeFaceDetector())
            self.detectors = tuple(configured)

    @property
    def backend_name(self) -> str:
        if not self.detectors:
            return "composite(none)"
        names = [
            getattr(det, "backend_name", type(det).__name__)
            for det in self.detectors
        ]
        return f"composite({','.join(names)})"

    def detect(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        merged: list[FaceDetection] = []
        for detector in self.detectors:
            merged.extend(detector.detect(frame_bgr))
        return _deduplicate_detections(merged, iou_threshold=self.iou_threshold)


def _match_and_interpolate_boxes(
    prev_boxes: Sequence[BBox],
    next_boxes: Sequence[BBox],
    alpha: float,
    frame_width: int,
    frame_height: int,
) -> list[BBox]:
    """Linearly interpolate matched boxes between ``prev_boxes`` and ``next_boxes``."""
    if not prev_boxes or not next_boxes:
        return []

    def center(b: BBox) -> tuple[float, float]:
        return (b[0] + b[2] * 0.5, b[1] + b[3] * 0.5)

    remaining_next = list(range(len(next_boxes)))
    interpolated: list[BBox] = []
    for p_box in prev_boxes:
        if not remaining_next:
            break
        pcx, pcy = center(p_box)
        best_pos = min(
            range(len(remaining_next)),
            key=lambda pos: (
                (center(next_boxes[remaining_next[pos]])[0] - pcx) ** 2
                + (center(next_boxes[remaining_next[pos]])[1] - pcy) ** 2
            ),
        )
        n_box = next_boxes[remaining_next.pop(best_pos)]
        ix = (1.0 - alpha) * p_box[0] + alpha * n_box[0]
        iy = (1.0 - alpha) * p_box[1] + alpha * n_box[1]
        iw = (1.0 - alpha) * p_box[2] + alpha * n_box[2]
        ih = (1.0 - alpha) * p_box[3] + alpha * n_box[3]
        clamped = _clamp_bbox(ix, iy, iw, ih, frame_width, frame_height)
        if clamped is not None:
            interpolated.append(clamped)
    return interpolated


def _apply_feathered_gaussian_blur(
    image: np.ndarray,
    bboxes: Sequence[BBox],
    *,
    blur_kernel_min: int,
) -> np.ndarray:
    """Apply soft-feathered elliptical Gaussian blur to every bbox on ``image`` in-place."""
    if not bboxes or image.ndim < 2 or image.size == 0:
        return image

    frame_h, frame_w = image.shape[:2]
    is_color = image.ndim == 3

    for raw_box in bboxes:
        clamped = _clamp_bbox(*raw_box, frame_width=frame_w, frame_height=frame_h)
        if clamped is None:
            continue
        x, y, w, h = clamped
        roi = image[y : y + h, x : x + w]

        scaled = max(blur_kernel_min, int(round(max(w, h) * 0.45)))
        ksize = scaled if scaled % 2 == 1 else scaled + 1
        ksize = max(3, ksize)
        sigma = max(ksize / 3.0, 4.0)
        blurred = cv2.GaussianBlur(roi, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)

        mask = np.zeros((h, w), dtype=np.float32)
        axes = (max(1, int(round(w * 0.45))), max(1, int(round(h * 0.45))))
        cv2.ellipse(mask, (w // 2, h // 2), axes, 0.0, 0.0, 360.0, 1.0, thickness=-1)

        feather_raw = max(3, (min(w, h) // 5) | 1)
        feather_k = min(21, feather_raw if feather_raw % 2 == 1 else feather_raw + 1)
        mask = cv2.GaussianBlur(mask, (feather_k, feather_k), 0)
        max_val = float(mask.max())
        if max_val > 0.0:
            mask = mask / max_val
        else:
            mask.fill(1.0)

        alpha = mask[..., None] if is_color else mask
        blended = (
            roi.astype(np.float32) * (1.0 - alpha)
            + blurred.astype(np.float32) * alpha
        )
        if np.issubdtype(roi.dtype, np.integer):
            info = np.iinfo(roi.dtype)
            image[y : y + h, x : x + w] = np.clip(
                np.round(blended), info.min, info.max
            ).astype(roi.dtype)
        else:
            image[y : y + h, x : x + w] = blended.astype(roi.dtype)

    return image


class InMemoryFaceAnonymizer:
    """In-memory privacy gate that blurs faces via feathered Gaussian blur."""

    def __init__(
        self,
        detector: FaceDetector | None = None,
        *,
        blur_kernel_min: int = 21,
        max_gap_frames: int = 15,
        fallback_padding: float = 0.15,
        head_box_fraction: float = 0.14,
    ) -> None:
        if blur_kernel_min < 3:
            raise ValidationError("blur_kernel_min must be at least 3.")
        if max_gap_frames < 0:
            raise ValidationError("max_gap_frames must be non-negative.")
        if fallback_padding < 0.0:
            raise ValidationError("fallback_padding must be non-negative.")
        if head_box_fraction <= 0.0:
            raise ValidationError("head_box_fraction must be positive.")

        self.detector: FaceDetector = (
            detector if detector is not None else CompositeFaceDetector()
        )
        self.blur_kernel_min = (
            blur_kernel_min if blur_kernel_min % 2 == 1 else blur_kernel_min + 1
        )
        self.max_gap_frames = int(max_gap_frames)
        self.fallback_padding = float(fallback_padding)
        self.head_box_fraction = float(head_box_fraction)

    @property
    def _detector_backend_name(self) -> str:
        return str(getattr(self.detector, "backend_name", type(self.detector).__name__))

    def _head_keypoint_bbox(
        self,
        keypoint: tuple[float, float],
        frame_width: int,
        frame_height: int,
    ) -> BBox | None:
        kx, ky = float(keypoint[0]), float(keypoint[1])
        if not (math.isfinite(kx) and math.isfinite(ky)):
            return None
        base_size = max(16.0, min(frame_width, frame_height) * self.head_box_fraction)
        padded_size = base_size * (1.0 + 2.0 * self.fallback_padding)
        return _clamp_bbox(
            kx - padded_size * 0.5,
            ky - padded_size * 0.5,
            padded_size,
            padded_size,
            frame_width,
            frame_height,
        )

    def anonymize_stream(
        self,
        frames: Sequence[FramePacket],
        head_keypoints: Sequence[tuple[float, float] | None] | None = None,
    ) -> tuple[list[FramePacket], AnonymizationReport]:
        """Anonymize all image payloads in ``frames`` strictly in memory."""
        if head_keypoints is not None and len(head_keypoints) != len(frames):
            raise ValidationError(
                f"head_keypoints length ({len(head_keypoints)}) must match frames length ({len(frames)})."
            )

        backend = self._detector_backend_name
        if not frames:
            return [], AnonymizationReport(
                camera_id="",
                total_frames=0,
                direct_detections=0,
                interpolated_frames=0,
                keypoint_fallback_frames=0,
                unblurred_frames=0,
                detector_backend=backend,
            )

        camera_id = frames[0].camera_id
        num_frames = len(frames)

        copies: list[np.ndarray | None] = [None] * num_frames
        frame_dims: list[tuple[int, int] | None] = [None] * num_frames
        direct_boxes: list[list[BBox]] = [[] for _ in range(num_frames)]

        for idx, packet in enumerate(frames):
            if packet.payload is None:
                continue
            arr = np.asarray(packet.payload)
            if arr.ndim < 2 or arr.size == 0:
                raise ValidationError(
                    f"Frame payload must be a 2D/3D image array (camera={packet.camera_id}, seq={packet.sequence_number})."
                )
            img_copy = np.array(arr, copy=True)
            copies[idx] = img_copy
            h, w = img_copy.shape[:2]
            frame_dims[idx] = (w, h)
            detections = self.detector.detect(img_copy)
            boxes: list[BBox] = []
            for det in detections:
                clamped = _clamp_bbox(*det.bbox, frame_width=w, frame_height=h)
                if clamped is not None:
                    boxes.append(clamped)
            direct_boxes[idx] = boxes

        detected_indices = [idx for idx, boxes in enumerate(direct_boxes) if boxes]

        direct_count = 0
        interpolated_count = 0
        keypoint_count = 0
        unblurred_count = 0
        output_packets: list[FramePacket] = []

        for idx, packet in enumerate(frames):
            img_copy = copies[idx]
            dims = frame_dims[idx]
            if img_copy is None or dims is None:
                output_packets.append(
                    replace(packet, anonymized=True, face_regions=())
                )
                continue

            frame_w, frame_h = dims
            boxes = direct_boxes[idx]
            if boxes:
                direct_count += 1
                resolved_boxes = boxes
            else:
                resolved_boxes = self._resolve_fallback_boxes(
                    idx=idx,
                    detected_indices=detected_indices,
                    direct_boxes=direct_boxes,
                    frame_width=frame_w,
                    frame_height=frame_h,
                )
                if resolved_boxes:
                    interpolated_count += 1
                elif head_keypoints is not None and head_keypoints[idx] is not None:
                    kp_box = self._head_keypoint_bbox(
                        head_keypoints[idx],  # type: ignore[arg-type]
                        frame_w,
                        frame_h,
                    )
                    if kp_box is not None:
                        resolved_boxes = [kp_box]
                        keypoint_count += 1
                    else:
                        unblurred_count += 1
                else:
                    unblurred_count += 1

            if resolved_boxes:
                _apply_feathered_gaussian_blur(
                    img_copy,
                    resolved_boxes,
                    blur_kernel_min=self.blur_kernel_min,
                )

            output_packets.append(
                replace(
                    packet,
                    payload=img_copy,
                    anonymized=True,
                    face_regions=tuple(resolved_boxes),
                )
            )

        report = AnonymizationReport(
            camera_id=camera_id,
            total_frames=num_frames,
            direct_detections=direct_count,
            interpolated_frames=interpolated_count,
            keypoint_fallback_frames=keypoint_count,
            unblurred_frames=unblurred_count,
            detector_backend=backend,
        )
        return output_packets, report

    def _resolve_fallback_boxes(
        self,
        *,
        idx: int,
        detected_indices: Sequence[int],
        direct_boxes: Sequence[Sequence[BBox]],
        frame_width: int,
        frame_height: int,
    ) -> list[BBox]:
        if not detected_indices or self.max_gap_frames <= 0:
            return []

        prev_idx: int | None = None
        next_idx: int | None = None
        for det_idx in detected_indices:
            if det_idx < idx:
                prev_idx = det_idx
            elif det_idx > idx:
                next_idx = det_idx
                break

        if (
            prev_idx is not None
            and next_idx is not None
            and (next_idx - prev_idx) <= self.max_gap_frames
        ):
            alpha = (idx - prev_idx) / float(next_idx - prev_idx)
            interpolated = _match_and_interpolate_boxes(
                direct_boxes[prev_idx],
                direct_boxes[next_idx],
                alpha,
                frame_width,
                frame_height,
            )
            if interpolated:
                return interpolated

        candidates: list[tuple[int, int]] = []
        if prev_idx is not None and (idx - prev_idx) <= self.max_gap_frames:
            candidates.append((idx - prev_idx, prev_idx))
        if next_idx is not None and (next_idx - idx) <= self.max_gap_frames:
            candidates.append((next_idx - idx, next_idx))

        if not candidates:
            return []

        _, anchor_idx = min(candidates, key=lambda item: item[0])
        propagated: list[BBox] = []
        for box in direct_boxes[anchor_idx]:
            padded = _pad_bbox(box, self.fallback_padding, frame_width, frame_height)
            if padded is not None:
                propagated.append(padded)
        return propagated

    def anonymize_multiview(
        self,
        streams: Mapping[str, Sequence[FramePacket]],
        head_keypoints_by_camera: Mapping[str, Sequence[tuple[float, float] | None]] | None = None,
    ) -> tuple[dict[str, list[FramePacket]], dict[str, AnonymizationReport]]:
        """Anonymize multiple camera streams independently in memory."""
        anonymized_streams: dict[str, list[FramePacket]] = {}
        reports: dict[str, AnonymizationReport] = {}
        for camera_id, stream in streams.items():
            keypoints = (
                head_keypoints_by_camera.get(camera_id)
                if head_keypoints_by_camera is not None
                else None
            )
            anon_frames, report = self.anonymize_stream(stream, head_keypoints=keypoints)
            if not report.camera_id:
                report = replace(report, camera_id=camera_id)
            anonymized_streams[camera_id] = anon_frames
            reports[camera_id] = report
        return anonymized_streams, reports


def ensure_anonymized(frames: Iterable[FramePacket]) -> None:
    """Reject any frame packet carrying an unblurred image payload."""
    for frame in frames:
        if frame.payload is not None and not frame.anonymized:
            raise PrivacyViolationError(
                f"Unblurred frame payload rejected at privacy boundary "
                f"(camera={frame.camera_id}, seq={frame.sequence_number})."
            )


def assert_safe_for_remote_transfer(
    streams: Mapping[str, Sequence[FramePacket]],
) -> None:
    """Ensure every camera stream has passed the anonymization gate before transfer."""
    for frames in streams.values():
        ensure_anonymized(frames)
