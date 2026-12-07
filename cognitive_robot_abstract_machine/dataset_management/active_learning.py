"""Collect difficult observations for annotation and explicit model qualification."""

from __future__ import annotations

# %% Imports
import json
from dataclasses import dataclass
from fcntl import LOCK_EX, flock
from math import isfinite
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile

from cognitive_robot_abstract_machine.dataset_management.exceptions import (
    DatasetManagementError,
)
from cognitive_robot_abstract_machine.dataset_management.storage import LocalCache


# %% Observation collection and evaluation gates
@dataclass(frozen=True, kw_only=True)
class RobotObservation:
    """Identity and decision context for one camera image from a running detector."""

    image: Path
    """File captured unchanged from the sensor stream."""
    session: str
    """Capture session to keep together during evaluation splitting."""
    model: str
    """Checkpoint identity that made the perception decision."""
    frame: str
    """Stable image name within the source session."""
    confidence: float | None = None
    """Confidence of the relevant result, if any."""
    failed: bool = False
    """Whether the robot or operator observed a failure."""
    scene_context: dict[str, str] | None = None
    """SDT context useful to reproduce a similar synthetic scene."""


@dataclass(kw_only=True)
class CaptureBuffer:
    """Retain uncertain or failed observations for a later immutable publication."""

    directory: Path
    """Staging tree subsequently registered with the image format adapter."""
    threshold: float = 0.4
    """Keep detections below this confidence for annotation triage."""

    def submit(self, *, observation: RobotObservation) -> Path | None:
        """Store an eligible observation once and preserve its original session."""
        confidence = observation.confidence
        if confidence is not None and (
            not isfinite(confidence) or not 0 <= confidence <= 1
        ):
            raise DatasetManagementError(
                problem="Observation confidence must be within [0, 1]."
            )
        if (
            not observation.failed
            and confidence is not None
            and confidence >= self.threshold
        ):
            return None
        image = observation.image
        checksum = LocalCache.digest(file=image, name=image.name).sha256
        filename = f"{checksum}{image.suffix.lower()}"
        target = self.directory / "images" / "train" / filename
        record = self.directory / "observations" / f"{checksum}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        record.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.directory.parent / f".{self.directory.name}.lock"
        with lock_path.open("a") as lock:
            flock(lock, LOCK_EX)
            if not target.is_file():
                with NamedTemporaryFile(
                    dir=self.directory.parent, delete=False
                ) as temporary:
                    intermediate = Path(temporary.name)
                try:
                    copyfile(image, intermediate)
                    intermediate.replace(target)
                finally:
                    intermediate.unlink(missing_ok=True)
            if not record.is_file():
                record.write_text(
                    json.dumps(
                        {
                            "image": target.relative_to(self.directory).as_posix(),
                            "session": observation.session,
                            "frame": observation.frame,
                            "model": observation.model,
                            "confidence": confidence,
                            "failed": observation.failed,
                            "scene_context": observation.scene_context,
                        }
                    )
                )
        return target


@dataclass(frozen=True, kw_only=True)
class QualificationPolicy:
    """Required accuracy and optionally latency before proposing deployment."""

    minimum_real_map: float
    """Lowest permitted box mAP50–95 on the independent real holdout."""
    maximum_p90_ms: float | None = None
    """Optional CPU latency bound at the evaluated deployment setting."""

    def evaluate(self, *, report: dict, expected_test_images: int) -> bool:
        """Check model metrics without applying a model change to the robot."""
        real = report.get("real_ycbv_bop19", {})
        if (
            real.get("images") != expected_test_images
            or not real.get("map50_95", -1) >= self.minimum_real_map
        ):
            return False
        if self.maximum_p90_ms is None:
            return True
        latency = real.get("inference_latency") or {}
        return latency.get("p90_ms", float("inf")) <= self.maximum_p90_ms
