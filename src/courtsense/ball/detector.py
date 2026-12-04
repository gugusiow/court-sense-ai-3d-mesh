"""2D basketball detectors for monocular camera frames."""

from __future__ import annotations

import math
from typing import Any, Protocol, runtime_checkable

import cv2
import numpy as np

from courtsense.domain.models import BallDetection2D
from courtsense.errors import ValidationError


def _validate_bgr_frame(frame_bgr: np.ndarray) -> None:
    if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValidationError("frame_bgr must be a 3-channel (H, W, 3) numpy array")
    if frame_bgr.shape[0] == 0 or frame_bgr.shape[1] == 0:
        raise ValidationError("frame_bgr must be non-empty")


@runtime_checkable
class BallDetector2D(Protocol):
    """Protocol for 2D per-frame basketball detectors."""

    def detect(
        self,
        frame_bgr: np.ndarray,
        camera_id: str,
        frame_index: int,
        timestamp_ns: int,
    ) -> list[BallDetection2D]:
        """Detect basketball candidates in a BGR frame sorted by confidence descending."""
        ...


class ColorCircleBallDetector:
    """HSV color-mask and circularity detector for basketballs without external weights."""

    def __init__(
        self,
        *,
        hsv_lower: tuple[int, int, int] = (4, 85, 50),
        hsv_upper: tuple[int, int, int] = (26, 255, 255),
        min_radius_px: float = 3.0,
        max_radius_px: float = 160.0,
        min_circularity: float = 0.50,
        min_fill_ratio: float = 0.55,
        morph_kernel_size: int = 5,
    ) -> None:
        if min_radius_px <= 0 or max_radius_px < min_radius_px:
            raise ValidationError("invalid radius bounds for ColorCircleBallDetector")
        if morph_kernel_size < 1:
            raise ValidationError("morph_kernel_size must be >= 1")
        self.hsv_lower = np.array(hsv_lower, dtype=np.uint8)
        self.hsv_upper = np.array(hsv_upper, dtype=np.uint8)
        self.min_radius_px = float(min_radius_px)
        self.max_radius_px = float(max_radius_px)
        self.min_circularity = float(min_circularity)
        self.min_fill_ratio = float(min_fill_ratio)
        self.morph_kernel_size = int(morph_kernel_size)

    def detect(
        self,
        frame_bgr: np.ndarray,
        camera_id: str,
        frame_index: int,
        timestamp_ns: int,
    ) -> list[BallDetection2D]:
        _validate_bgr_frame(frame_bgr)

        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)

        if self.morph_kernel_size > 1:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (self.morph_kernel_size, self.morph_kernel_size)
            )
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates: list[tuple[float, float, BallDetection2D]] = []
        min_area = math.pi * (self.min_radius_px ** 2) * 0.4

        for contour in contours:
            area = float(cv2.contourArea(contour))
            perim = float(cv2.arcLength(contour, True))
            if area < min_area or perim <= 0.0:
                continue

            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            radius = float(radius)
            if radius < self.min_radius_px or radius > self.max_radius_px:
                continue

            circularity = min(1.0, (4.0 * math.pi * area) / (perim * perim))
            circle_area = math.pi * (radius * radius)
            fill_ratio = min(1.0, area / circle_area) if circle_area > 0.0 else 0.0

            if circularity < self.min_circularity or fill_ratio < self.min_fill_ratio:
                continue

            confidence = float(np.clip(0.55 * circularity + 0.45 * fill_ratio, 0.0, 1.0))
            detection = BallDetection2D(
                camera_id=camera_id,
                frame_index=frame_index,
                timestamp_ns=timestamp_ns,
                center_px=(float(cx), float(cy)),
                radius_px=radius,
                confidence=confidence,
                source="color_circle",
            )
            candidates.append((confidence, area, detection))

        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in candidates]


class UltralyticsBallDetector:
    """Optional lazy-loaded YOLO sports-ball detector (COCO class 32)."""

    SPORTS_BALL_CLASS_ID = 32

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        *,
        conf_threshold: float = 0.25,
        class_id: int = SPORTS_BALL_CLASS_ID,
        device: str | None = None,
    ) -> None:
        self.model_path = model_path
        self.conf_threshold = float(conf_threshold)
        self.class_id = int(class_id)
        self.device = device
        self._model: Any = None

    def _ensure_model(self) -> Any:
        if self._model is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise ImportError(
                    "UltralyticsBallDetector requires the optional 'ultralytics' package. "
                    "Install it with `pip install ultralytics`."
                ) from exc
            self._model = YOLO(self.model_path)
        return self._model

    def detect(
        self,
        frame_bgr: np.ndarray,
        camera_id: str,
        frame_index: int,
        timestamp_ns: int,
    ) -> list[BallDetection2D]:
        _validate_bgr_frame(frame_bgr)
        model = self._ensure_model()

        predict_kwargs: dict[str, Any] = {
            "conf": self.conf_threshold,
            "classes": [self.class_id],
            "verbose": False,
        }
        if self.device is not None:
            predict_kwargs["device"] = self.device

        results = model.predict(frame_bgr, **predict_kwargs)
        detections: list[BallDetection2D] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            xyxy_arr = np.asarray(boxes.xyxy.cpu() if hasattr(boxes.xyxy, "cpu") else boxes.xyxy)
            conf_arr = np.asarray(boxes.conf.cpu() if hasattr(boxes.conf, "cpu") else boxes.conf)
            cls_arr = np.asarray(boxes.cls.cpu() if hasattr(boxes.cls, "cpu") else boxes.cls)
            for (x1, y1, x2, y2), conf, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
                if int(cls_id) != self.class_id:
                    continue
                cx = float((x1 + x2) * 0.5)
                cy = float((y1 + y2) * 0.5)
                radius = float(0.25 * ((x2 - x1) + (y2 - y1)))
                detections.append(
                    BallDetection2D(
                        camera_id=camera_id,
                        frame_index=frame_index,
                        timestamp_ns=timestamp_ns,
                        center_px=(cx, cy),
                        radius_px=max(1.0, radius),
                        confidence=float(np.clip(conf, 0.0, 1.0)),
                        source="ultralytics_yolo",
                    )
                )

        detections.sort(key=lambda det: det.confidence, reverse=True)
        return detections
