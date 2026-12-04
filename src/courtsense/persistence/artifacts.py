"""Atomic local artifact storage."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from courtsense.domain.models import (
    BallTrajectory3D,
    CoachingReport,
    ComparisonReport,
    FeatureRecord,
    QualityReport,
    ReconstructionSequence,
)
from courtsense.persistence.database import MetadataStore


def _safe_stem(identifier: str) -> str:
    """Convert logical artifact IDs into cross-platform filenames (Windows-safe)."""
    return identifier.replace(":", "__").replace("/", "_").replace("\\", "_")


def _json_ready(value: Any) -> Any:
    """Recursively convert dataclasses and NumPy scalars/arrays to JSON types."""
    if is_dataclass(value) and not isinstance(value, type):
        return {k: _json_ready(v) for k, v in asdict(value).items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    return value


class ArtifactStore:
    """Stores derived artifacts only; raw frames/FramePacket payloads are never persisted."""

    def __init__(self, root: str | Path, metadata: MetadataStore):
        self.root = Path(root)
        self.metadata = metadata
        self.root.mkdir(parents=True, exist_ok=True)

    def _finalize(
        self,
        artifact_id: str,
        artifact_type: str,
        owner_id: str,
        suffix: str,
        writer: Any,
        processing_version: str,
    ) -> str:
        relative = Path(artifact_type) / f"{_safe_stem(artifact_id)}{suffix}"
        final_path = self.root / relative
        final_path.parent.mkdir(parents=True, exist_ok=True)
        if final_path.exists():
            return artifact_id
        fd, temporary = tempfile.mkstemp(prefix=".tmp-", dir=final_path.parent)
        os.close(fd)
        temporary_path = Path(temporary)
        try:
            writer(temporary_path)
            checksum = hashlib.sha256(temporary_path.read_bytes()).hexdigest()
            os.replace(temporary_path, final_path)
            self.metadata.add_artifact(
                artifact_id, artifact_type, owner_id, str(relative), checksum, processing_version
            )
        finally:
            temporary_path.unlink(missing_ok=True)
        return artifact_id

    def write_sequence(self, sequence: ReconstructionSequence, owner_id: str) -> str:
        artifact_id = f"{owner_id}:trajectory:{sequence.reconstruction_version}"

        def writer(path: Path) -> None:
            arrays: dict[str, Any] = {
                "timestamps_ns": sequence.timestamps_ns,
                "joints": sequence.joints,
                "validity_mask": sequence.validity_mask,
                "joint_names": np.array(sequence.joint_names),
                "coordinate_system": sequence.coordinate_system,
                "units": sequence.units,
                "provenance": sequence.provenance.value,
            }
            if sequence.vertices is not None:
                arrays["vertices"] = sequence.vertices
            if sequence.faces is not None:
                arrays["faces"] = sequence.faces
            if sequence.reprojection_errors_px is not None:
                arrays["reprojection_errors_px"] = sequence.reprojection_errors_px
            if sequence.quality_flags:
                arrays["quality_flags"] = np.array(sequence.quality_flags)

            with path.open("wb") as handle:
                np.savez_compressed(handle, **arrays)

        return self._finalize(
            artifact_id, "trajectories", owner_id, ".npz", writer, sequence.reconstruction_version
        )

    def write_quality(self, report: QualityReport, owner_id: str) -> str:
        artifact_id = f"{owner_id}:quality:{report.quality_version}"

        def writer(path: Path) -> None:
            path.write_text(
                json.dumps(
                    {
                        "sequence_id": report.sequence_id,
                        "status": report.status.value,
                        "quality_version": report.quality_version,
                        "checks": [check.__dict__ for check in report.checks],
                    },
                    indent=2,
                )
            )

        return self._finalize(
            artifact_id, "quality", owner_id, ".json", writer, report.quality_version
        )

    def write_features(
        self, features: tuple[FeatureRecord, ...], owner_id: str, processing_version: str
    ) -> str:
        import pandas as pd

        artifact_id = f"{owner_id}:features:{processing_version}"

        def writer(path: Path) -> None:
            pd.DataFrame([feature.__dict__ for feature in features]).to_parquet(path, index=False)

        return self._finalize(
            artifact_id, "features", owner_id, ".parquet", writer, processing_version
        )

    def write_ball_trajectory(
        self,
        ball: BallTrajectory3D,
        owner_id: str,
        processing_version: str | None = None,
    ) -> str:
        version = processing_version or ball.ball_version
        artifact_id = f"{owner_id}:ball:{version}"

        def writer(path: Path) -> None:
            path.write_text(json.dumps(_json_ready(ball), indent=2))

        return self._finalize(artifact_id, "ball", owner_id, ".json", writer, version)

    def write_comparison(
        self,
        report: ComparisonReport,
        owner_id: str,
        processing_version: str | None = None,
    ) -> str:
        version = processing_version or report.comparison_version
        artifact_id = f"{owner_id}:comparison:{version}"

        def writer(path: Path) -> None:
            path.write_text(json.dumps(_json_ready(report), indent=2))

        return self._finalize(artifact_id, "comparison", owner_id, ".json", writer, version)

    def write_coaching(
        self,
        report: CoachingReport,
        owner_id: str,
        processing_version: str | None = None,
    ) -> str:
        version = processing_version or report.coaching_version
        artifact_id = f"{owner_id}:coaching:{version}"

        def writer(path: Path) -> None:
            path.write_text(json.dumps(_json_ready(report), indent=2))

        return self._finalize(artifact_id, "coaching", owner_id, ".json", writer, version)

    def path_for(self, artifact_id: str) -> Path:
        safe_name = _safe_stem(artifact_id)
        matches = list(self.root.rglob(f"{safe_name}.*"))
        if not matches and safe_name != artifact_id:
            matches = list(self.root.rglob(f"{artifact_id}.*"))
        if len(matches) != 1:
            raise FileNotFoundError(f"artifact not found or ambiguous: {artifact_id}")
        return matches[0]

    def delete_owner(self, owner_id: str) -> None:
        safe_owner = _safe_stem(owner_id)
        for path in self.root.rglob("*"):
            if not path.is_file():
                continue
            if (
                path.name.startswith(f"{safe_owner}__")
                or path.name.startswith(f"{owner_id}:")
                or path.stem in (owner_id, safe_owner)
            ):
                path.unlink()
