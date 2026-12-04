"""Command-line entry point for the M1 synthetic and M2 multi-view pipelines."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys

from courtsense.capture.calibration import load_calibration
from courtsense.domain.models import ComputeBoundary, ConsentRecord, Session
from courtsense.pipeline.runner import run_multiview_analysis, run_synthetic_analysis

_DEFAULT_SYNTHETIC_TOLERANCE_NS = 2_000_000
_DEFAULT_MULTIVIEW_TOLERANCE_NS = 40_000_000


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the offline CourtSense prototype")
    parser.add_argument("--session-id", default="demo-session")
    parser.add_argument("--participant-id", default="demo-participant")
    parser.add_argument(
        "--retention",
        choices=("none", "history", "training"),
        default="none",
    )
    parser.add_argument("--frame-count", type=int, default=30)
    parser.add_argument("--tolerance-ns", type=int, default=_DEFAULT_SYNTHETIC_TOLERANCE_NS)
    parser.add_argument(
        "--mode",
        choices=("synthetic", "multiview"),
        default="synthetic",
    )
    parser.add_argument(
        "--videos",
        nargs="+",
        default=None,
        help="Camera video mappings in camera_id=path format",
    )
    parser.add_argument("--calibration", default=None, help="Path to calibration-v1 JSON")
    parser.add_argument(
        "--compute-boundary",
        choices=("local", "remote_gpu"),
        default="local",
    )
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    return parser


def _parse_video_specs(specs: Sequence[str]) -> dict[str, Path]:
    video_paths: dict[str, Path] = {}
    for entry in specs:
        if "=" not in entry:
            raise ValueError(f"Invalid --videos entry {entry!r}; expected camera_id=path")
        cam_id, raw_path = entry.split("=", 1)
        cam_id = cam_id.strip()
        raw_path = raw_path.strip()
        if not cam_id or not raw_path:
            raise ValueError(f"Invalid --videos entry {entry!r}; expected camera_id=path")
        if cam_id in video_paths:
            raise ValueError(f"Duplicate camera_id {cam_id!r} in --videos")
        video_paths[cam_id] = Path(raw_path)
    return video_paths


def main(argv: Sequence[str] | None = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(raw_argv)

    consent = ConsentRecord(
        participant_id=args.participant_id,
        history_retention_allowed=args.retention in {"history", "training"},
        training_retention_allowed=args.retention == "training",
    )
    session = Session(args.session_id, args.participant_id)

    if args.mode == "synthetic":
        result = run_synthetic_analysis(
            session,
            consent,
            frame_count=args.frame_count,
            timestamp_tolerance_ns=args.tolerance_ns,
        )
        print(f"session={result.session.session_id}")
        print(f"retention={result.retention_mode.value}")
        print(f"provenance={result.sequence.provenance.value}")
        print(f"paired_frames={len(result.synchronization.pairs)}")
        print(f"quality={result.quality.status.value}")
        for feature in result.features:
            print(f"{feature.feature_name}={feature.value} {feature.units}")
        print(f"retained_artifacts={len(result.retained_artifact_ids)}")
        return

    if not args.videos:
        parser.error("--videos is required when --mode multiview")
    if not args.calibration:
        parser.error("--calibration is required when --mode multiview")

    try:
        video_paths = _parse_video_specs(args.videos)
    except ValueError as exc:
        parser.error(str(exc))

    tolerance_explicit = any(
        tok == "--tolerance-ns" or tok.startswith("--tolerance-ns=") for tok in raw_argv
    )
    tolerance_ns = args.tolerance_ns if tolerance_explicit else _DEFAULT_MULTIVIEW_TOLERANCE_NS

    calibration = load_calibration(args.calibration)
    mv_result = run_multiview_analysis(
        session,
        consent,
        calibration,
        video_paths=video_paths,
        compute_boundary=ComputeBoundary(args.compute_boundary),
        tolerance_ns=tolerance_ns,
        max_frames=args.max_frames,
        data_dir=args.data_dir,
    )
    print(f"session={mv_result.session.session_id}")
    print(f"retention={mv_result.retention_mode.value}")
    print(f"compute_boundary={mv_result.compute_boundary.value}")
    print(f"provenance={mv_result.sequence.provenance.value}")
    print(f"anonymized_cameras={len(mv_result.anonymization_reports)}")
    print(f"sync_groups={len(mv_result.synchronization.groups)}")
    print(f"sync_confidence={mv_result.synchronization.overall_confidence:.3f}")
    print(f"quality={mv_result.quality.status.value}")
    print(f"overall_score={mv_result.comparison.overall_score:.2f}")
    print(f"coaching_tips={len(mv_result.coaching.tips)}")
    print(f"retained_artifacts={len(mv_result.retained_artifact_ids)}")


if __name__ == "__main__":
    main()
