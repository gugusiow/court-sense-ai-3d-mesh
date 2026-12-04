"""In-memory multi-view and single-view video capture adapters."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import cv2
import numpy as np

from courtsense.domain.models import FramePacket

_DEFAULT_FALLBACK_FPS = 30.0
_NANOSECONDS_PER_SECOND = 1_000_000_000.0
_NANOSECONDS_PER_MILLISECOND = 1_000_000.0
_FPS_RESAMPLE_TOLERANCE_NS = 500.0


class MultiViewVideoCaptureAdapter:
    """Decode local video streams into in-memory BGR FramePacket lists without disk writes."""

    def capture_single_video(
        self,
        camera_id: str,
        path: str | Path,
        *,
        start_timestamp_ns: int = 0,
        max_frames: int | None = None,
        target_fps: float | None = None,
    ) -> list[FramePacket]:
        """Decode a single video file into FramePackets with monotonic nanosecond timestamps."""
        if not isinstance(camera_id, str) or not camera_id.strip():
            raise ValueError("camera_id must be a non-empty string")
        if max_frames is not None and (isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 0):
            raise ValueError(f"max_frames must be a non-negative integer, got {max_frames!r}")
        if target_fps is not None and (not np.isfinite(target_fps) or target_fps <= 0.0):
            raise ValueError(f"target_fps must be positive and finite, got {target_fps!r}")

        video_path = Path(path)
        if not video_path.is_file():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            raise ValueError(f"Failed to open video stream: {video_path}")

        try:
            if max_frames == 0:
                return []

            raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            fps = raw_fps if np.isfinite(raw_fps) and raw_fps > 0.0 else _DEFAULT_FALLBACK_FPS
            frame_period_ns = _NANOSECONDS_PER_SECOND / fps

            resample = target_fps is not None and float(target_fps) < fps
            target_period_ns = (_NANOSECONDS_PER_SECOND / float(target_fps)) if resample else 0.0
            next_keep_ns = 0.0

            packets: list[FramePacket] = []
            raw_index = 0
            prev_raw_ts_ns = -1

            while True:
                if max_frames is not None and len(packets) >= max_frames:
                    break
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break

                pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                if raw_index == 0:
                    if np.isfinite(pos_msec) and pos_msec >= 0.0:
                        rel_ts_ns = round(pos_msec * _NANOSECONDS_PER_MILLISECOND)
                    else:
                        rel_ts_ns = 0
                else:
                    fallback_ts_ns = round(raw_index * frame_period_ns)
                    if np.isfinite(pos_msec) and pos_msec > 0.0:
                        candidate_ns = round(pos_msec * _NANOSECONDS_PER_MILLISECOND)
                        rel_ts_ns = candidate_ns if candidate_ns > prev_raw_ts_ns else max(fallback_ts_ns, prev_raw_ts_ns + 1)
                    else:
                        rel_ts_ns = max(fallback_ts_ns, prev_raw_ts_ns + 1)

                prev_raw_ts_ns = rel_ts_ns
                raw_index += 1

                if resample:
                    if rel_ts_ns + _FPS_RESAMPLE_TOLERANCE_NS < next_keep_ns:
                        continue
                    while next_keep_ns <= rel_ts_ns + _FPS_RESAMPLE_TOLERANCE_NS:
                        next_keep_ns += target_period_ns

                packets.append(
                    FramePacket(
                        camera_id=camera_id,
                        timestamp_ns=int(start_timestamp_ns) + rel_ts_ns,
                        sequence_number=len(packets),
                        synthetic=False,
                        payload=np.ascontiguousarray(frame_bgr),
                        anonymized=False,
                    )
                )

            return packets
        finally:
            cap.release()

    def capture_videos(
        self,
        video_paths: Mapping[str, str | Path],
        *,
        start_timestamps_ns: Mapping[str, int] | None = None,
        max_frames: int | None = None,
        target_fps: float | None = None,
    ) -> dict[str, list[FramePacket]]:
        """Decode N >= 2 synchronized/unsynchronized camera video files into FramePackets."""
        if len(video_paths) < 2:
            raise ValueError(f"Multi-view capture requires at least 2 camera streams, got {len(video_paths)}")

        offsets = start_timestamps_ns or {}
        return {
            camera_id: self.capture_single_video(
                camera_id,
                path,
                start_timestamp_ns=offsets.get(camera_id, 0),
                max_frames=max_frames,
                target_fps=target_fps,
            )
            for camera_id, path in video_paths.items()
        }
