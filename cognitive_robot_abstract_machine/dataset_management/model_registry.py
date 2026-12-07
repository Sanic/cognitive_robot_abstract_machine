"""Link trained weights to versioned inputs and independently scored test cohorts."""

from __future__ import annotations

# %% Imports
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile

from krrood.adapters.json_serializer import DataclassJSONSerializer, to_json

from cognitive_robot_abstract_machine.dataset_management.exceptions import (
    DatasetManagementError,
)
from cognitive_robot_abstract_machine.dataset_management.storage import LocalCache


# %% Experiment records
@dataclass(frozen=True, kw_only=True)
class ModelRecord:
    """One exact trained checkpoint and the provenance available for its fit."""

    checkpoint_sha256: str
    """Identity of the checkpoint contents."""
    checkpoint: str
    """Local location for retrieving the trained weights."""
    architecture: str
    """Model family and variant."""
    name: str
    """User-facing name of the run."""
    task: str
    """Perception objective of the checkpoint."""
    trained_at: str
    """UTC record of the completed fit."""
    dataset: str
    """Canonical local path of the dataset or collection view."""
    dataset_revision: str | None
    """Hash of the collection lock or available source manifest."""
    source_versions: tuple[str, ...] = ()
    """Published input versions used by a managed collection."""
    classes: tuple[str, ...] = ()
    """Training category order."""
    training_data: str = ""
    """Description of legacy or supplemental training inputs."""
    input_resolution: int | None = None
    """Model input size used for training, independent of stored image dimensions."""


@dataclass(frozen=True, kw_only=True)
class ModelEvaluation:
    """An independently retained evaluation of one checkpoint."""

    checkpoint_sha256: str
    """Checkpoint identity shared with the training record."""
    evaluated_at: str
    """UTC timestamp of the evaluation artifact."""
    cohort_sha256: str | None
    """Identity of the exact test images, labels and evaluation protocol."""
    cohort: str
    """Human-readable name of the test set."""
    metrics: dict[str, float | int] = field(default_factory=dict)
    """Scalar measures from one evaluation of this test cohort."""
    test_dataset: str | None = None
    """Dataset or collection evaluated when explicitly recorded."""
    test_split: str | None = None
    """Named split used for the evaluation."""


@dataclass(kw_only=True)
class ModelRegistry:
    """Store training and evaluation records next to experiment artifacts."""

    directory: Path
    """Experiment directory owning newly recorded artifacts."""

    @staticmethod
    def checkpoint_digest(*, checkpoint: Path) -> str:
        """Hash the downloadable weights independently of their filename."""
        return LocalCache.digest(file=checkpoint, name=checkpoint.name).sha256

    def record_training(
        self,
        *,
        checkpoint: Path,
        architecture: str,
        name: str,
        task: str,
        classes: tuple[str, ...],
        training_data: str = "",
        input_resolution: int | None = None,
    ) -> ModelRecord:
        """Record a fit against the exact collection revision available at completion."""
        lock = self.directory / "collection-lock.json"
        manifest = self.directory / "manifest.json"
        metadata = lock if lock.is_file() else manifest
        sources = (
            json.loads(lock.read_text()).get("images", []) if lock.is_file() else ()
        )
        versions = tuple(
            sorted(
                {item["version"] for item in sources if item.get("split") == "train"}
            )
        )
        identity = self.checkpoint_digest(checkpoint=checkpoint)
        target = self.directory / ".model-records" / f"{identity}.json"
        if target.is_file():
            return DataclassJSONSerializer.from_json(
                data=json.loads(target.read_text()), clazz=ModelRecord
            )
        archive = (
            self.directory / ".model-checkpoints" / f"{identity}{checkpoint.suffix}"
        )
        if not archive.is_file():
            archive.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=archive.parent, delete=False) as temporary:
                staged = Path(temporary.name)
            try:
                copyfile(checkpoint, staged)
                if self.checkpoint_digest(checkpoint=staged) != identity:
                    raise DatasetManagementError(
                        problem=f"Checkpoint changed while being archived: {checkpoint}."
                    )
                staged.replace(archive)
            finally:
                staged.unlink(missing_ok=True)
        record = ModelRecord(
            checkpoint_sha256=identity,
            checkpoint=str(archive.resolve()),
            architecture=architecture,
            name=name,
            task=task,
            trained_at=datetime.fromtimestamp(
                checkpoint.stat().st_mtime, timezone.utc
            ).isoformat(),
            dataset=str(self.directory.resolve()),
            dataset_revision=LocalCache.digest(file=metadata, name=metadata.name).sha256
            if metadata.is_file()
            else None,
            source_versions=versions,
            classes=classes,
            training_data=training_data,
            input_resolution=input_resolution,
        )
        self._write(target=target, payload=record)
        return record

    def record_evaluation(
        self,
        *,
        checkpoint_sha256: str,
        cohort: str,
        scores: dict,
        evaluated_at: str | None = None,
        cohort_sha256: str | None = None,
        test_dataset: str | None = None,
        test_split: str | None = None,
    ) -> None:
        """Retain a result without replacing earlier measurements of the same model."""
        timestamp = evaluated_at or datetime.now(timezone.utc).isoformat()
        metrics = {
            key: value
            for key, value in scores.items()
            if isinstance(value, (float, int)) and not isinstance(value, bool)
        }
        latency = scores.get("inference_latency") or {}
        metrics.update(
            {key: latency[key] for key in ("median_ms", "p90_ms") if key in latency}
        )
        entry = ModelEvaluation(
            checkpoint_sha256=checkpoint_sha256,
            evaluated_at=timestamp,
            cohort_sha256=cohort_sha256 or scores.get("cohort_sha256"),
            cohort=cohort,
            metrics=metrics,
            test_dataset=test_dataset,
            test_split=test_split,
        )
        digest = sha256(
            f"{checkpoint_sha256}:{timestamp}:{cohort}:{entry.cohort_sha256}".encode()
        ).hexdigest()
        self._write(
            target=self.directory / ".model-evaluations" / f"{digest}.json",
            payload=entry,
        )

    @staticmethod
    def cohort_digest(
        *, images: list[Path], labels: Path, classes: list[str], protocol: str
    ) -> str:
        """Pin the ordered input image and label bytes with class order and evaluator."""
        cohort = sha256(json.dumps([protocol, classes], ensure_ascii=False).encode())
        for image in images:
            label = labels / f"{image.stem}.txt"
            for filename in (image, label):
                cohort.update(
                    bytes.fromhex(
                        LocalCache.digest(file=filename, name=filename.name).sha256
                    )
                )
        return cohort.hexdigest()

    @staticmethod
    def _write(*, target: Path, payload: ModelRecord | ModelEvaluation) -> None:
        """Publish the complete record in one filesystem operation."""
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            dir=target.parent, mode="w", encoding="utf-8", delete=False
        ) as temporary:
            filename = Path(temporary.name)
            json.dump(to_json(payload), temporary, ensure_ascii=False)
        filename.replace(target)
