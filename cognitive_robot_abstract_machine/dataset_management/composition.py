"""Select, validate and materialize reproducible training collections."""

from __future__ import annotations

# %% Imports
import json
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from krrood.adapters.json_serializer import DataclassJSONSerializer, to_json

from cognitive_robot_abstract_machine.dataset_management.exceptions import (
    DatasetManagementError,
)
from cognitive_robot_abstract_machine.dataset_management.formats import (
    CocoDataset,
    FrameReader,
    YoloDataset,
)
from cognitive_robot_abstract_machine.dataset_management.models import (
    AnnotationStatus,
    DatasetFormat,
    DatasetVersion,
    FileDigest,
    Frame,
    Origin,
    Split,
    Task,
)
from cognitive_robot_abstract_machine.dataset_management.registry import DatasetRegistry
from cognitive_robot_abstract_machine.dataset_management.semantics import Taxonomy
from cognitive_robot_abstract_machine.dataset_management.storage import LocalCache


# %% Collection configuration
@dataclass(frozen=True, kw_only=True)
class AnnotationPolicy:
    """Restrict the annotation quality allowed for each evaluation role."""

    allow_ai_proposed: bool = False
    """Include unrevised model predictions in training when explicitly enabled."""

    def accepts(self, *, frame: Frame, origin: Origin) -> bool:
        """Keep validation and test reference data independent of model proposals."""
        if frame.split is not Split.TRAIN:
            return frame.status == (
                AnnotationStatus.HUMAN_VERIFIED
                if origin is Origin.REAL
                else AnnotationStatus.SIMULATION_GROUND_TRUTH
            )
        if frame.status is AnnotationStatus.AI_PROPOSED:
            return self.allow_ai_proposed
        return frame.status not in (
            AnnotationStatus.UNANNOTATED,
            AnnotationStatus.REJECTED,
        )


@dataclass(frozen=True, kw_only=True)
class CollectionMember:
    """One exact input version with its interpretation in this use case."""

    identity: DatasetVersion
    """Logical version to read from the registry."""
    representation: DatasetFormat
    """Representation to normalize for this collection."""
    splits: tuple[Split, ...] = tuple(Split)
    """Source splits eligible for the collection."""
    class_mapping: dict[str, str] = field(default_factory=dict)
    """Dataset-specific labels resolved ahead of taxonomy aliases."""
    groups: dict[str, str] = field(default_factory=dict)
    """Frame-to-session mapping for formats without sequence metadata."""
    session_namespace: str | None = None
    """Shared namespace for versions originating from the same session collection."""
    session_splits: dict[str, Split] = field(default_factory=dict)
    """Explicit split assignments for unpartitioned acquisition sessions."""


@dataclass(frozen=True, kw_only=True)
class Composition:
    """Reproducible training budget with fixed evaluation data."""

    training_images: int | None = None
    """Train split size, or all eligible images when unset."""
    synthetic_fraction: float | None = None
    """Requested synthetic share of the training image budget."""
    ai_real_fraction: float | None = None
    """Requested AI-annotated share among selected real training frames."""
    seed: int = 42
    """Sample order control independent of the warehouse backend."""

    def __post_init__(self) -> None:
        """Require a finite, nonnegative sample budget for explicit mixtures."""
        if self.training_images is not None and self.training_images < 0:
            raise DatasetManagementError(
                problem="Training image budget must be nonnegative."
            )
        for fraction in (self.synthetic_fraction, self.ai_real_fraction):
            if fraction is not None and (
                not 0 <= fraction <= 1 or self.training_images is None
            ):
                raise DatasetManagementError(
                    problem="A fraction within [0, 1] requires a whole training-image budget."
                )


@dataclass(frozen=True, kw_only=True)
class DatasetCollection:
    """Named training use case spanning one or more immutable versions."""

    name: str
    """Human-readable use case name."""
    task: Task
    """Perception objective the collection supports."""
    classes: tuple[str, ...]
    """Canonical training label order."""
    datasets: tuple[CollectionMember, ...]
    """Exact source versions and splits used by this use case."""
    policy: AnnotationPolicy = field(default_factory=AnnotationPolicy)
    """Annotation quality rules for selection."""
    composition: Composition = field(default_factory=Composition)
    """Training sample quotas, leaving holdouts unchanged."""


@dataclass(frozen=True, kw_only=True)
class SelectedFrame:
    """A normalized record pinned to its original image content."""

    identity: DatasetVersion
    """Catalogue origin of the selected observation."""
    origin: Origin
    """Acquisition mode for mixture sampling."""
    source: Path
    """Verified materialized source directory."""
    frame: Frame
    """Observation expressed in the collection's taxonomy."""
    sha256: str
    """Identity of the RGB bytes across different source versions."""


# %% Selection and validation
@dataclass(kw_only=True)
class CollectionBuilder:
    """Apply the same quality and leakage checks for every trainer."""

    registry: DatasetRegistry
    """Data access and immutable version resolution."""
    taxonomy: Taxonomy = field(default_factory=Taxonomy)
    """Alias and ancestry rules across contributing datasets."""

    def select(self, *, collection: DatasetCollection) -> tuple[SelectedFrame, ...]:
        """Resolve versions, apply annotation policy and sample training frames."""
        frames = tuple(
            item
            for member in collection.datasets
            for item in self._member(member=member, collection=collection)
        )
        self._check_leakage(frames=frames)
        training = [item for item in frames if item.frame.split is Split.TRAIN]
        holdouts = tuple(
            {
                item.sha256: item
                for item in frames
                if item.frame.split is not Split.TRAIN
            }.values()
        )
        return (
            *self._sample(frames=training, composition=collection.composition),
            *holdouts,
        )

    def _member(
        self, *, member: CollectionMember, collection: DatasetCollection
    ) -> tuple[SelectedFrame, ...]:
        """Read one member without exposing its storage backend to the trainer."""
        manifest = self.registry.lookup(identity=member.identity)
        if (
            member.representation not in manifest.metadata.formats
            or collection.task not in manifest.metadata.tasks
        ):
            raise DatasetManagementError(
                problem=f"Incompatible task or format for {member.identity.key}"
            )
        source = self.registry.checkout(identity=member.identity)
        files = {record.path: record.sha256 for record in manifest.files}
        origin = manifest.metadata.origin
        reader = FrameReader.from_format(
            representation=member.representation,
            directory=source,
            status=manifest.metadata.annotation_status,
            groups=member.groups,
            classes=manifest.metadata.classes,
        )
        selected = []
        for split in member.splits:
            for source_frame in reader.read_frames(split=split):
                assigned_split = member.session_splits.get(
                    source_frame.group, source_frame.split
                )
                if (
                    source_frame.split is not Split.TRAIN
                    and assigned_split is not source_frame.split
                ):
                    raise DatasetManagementError(
                        problem=f"Existing holdout cannot be reassigned: {source_frame.image}"
                    )
                frame = replace(source_frame, split=assigned_split)
                if not collection.policy.accepts(frame=frame, origin=origin):
                    continue
                if frame.depth is not None and frame.depth not in files:
                    raise DatasetManagementError(
                        problem=f"Depth image is not in the published file inventory: {frame.depth}"
                    )
                instances = []
                for item in frame.instances:
                    semantic = self.taxonomy.resolve(
                        label=item.category,
                        contexts=manifest.metadata.contexts,
                        mapping=member.class_mapping,
                    )
                    category = self.taxonomy.project(
                        category=semantic, training_classes=collection.classes
                    )
                    if category is not None:
                        instances.append(replace(item, category=category))
                if collection.task is Task.SEGMENTATION and any(
                    not item.segmentation and not item.mask for item in instances
                ):
                    raise DatasetManagementError(
                        problem=f"Missing instance mask for {frame.image}."
                    )
                if collection.task is Task.POSE and (
                    not frame.camera or any(item.pose is None for item in instances)
                ):
                    raise DatasetManagementError(
                        problem=f"Missing calibrated model poses for {frame.image}."
                    )
                namespace = member.session_namespace or member.identity.dataset_id
                normalized = replace(
                    frame,
                    group=f"{namespace}:{frame.group}",
                    instances=tuple(instances),
                )
                selected.append(
                    SelectedFrame(
                        identity=member.identity,
                        origin=origin,
                        source=source,
                        frame=normalized,
                        sha256=files[frame.image],
                    )
                )
        return tuple(selected)

    def _check_leakage(self, *, frames: tuple[SelectedFrame, ...]) -> None:
        """Reject split crossings by content and capture session before sampling."""
        assignments = {}
        for item in frames:
            for key in (("checksum", item.sha256), ("session", item.frame.group)):
                previous = assignments.setdefault(key, item.frame.split)
                if previous != item.frame.split:
                    raise DatasetManagementError(
                        problem=f"{key[0]} crosses {previous} and {item.frame.split}: {key[1]}"
                    )

    def _sample(
        self, *, frames: list[SelectedFrame], composition: Composition
    ) -> tuple[SelectedFrame, ...]:
        """Sample exact reproducible quotas without reusing a frame."""
        unique = {item.sha256: item for item in reversed(frames)}
        available = list(reversed(unique.values()))
        if composition.training_images is None:
            return tuple(available)
        rng = Random(composition.seed)
        total = composition.training_images
        if (
            composition.synthetic_fraction is None
            and composition.ai_real_fraction is None
        ):
            return self._take(pool=available, size=total, rng=rng)
        synthetic = [item for item in available if item.origin is Origin.SYNTHETIC]
        real = [item for item in available if item.origin is Origin.REAL]
        synthetic_fraction = composition.synthetic_fraction
        if synthetic_fraction is None:
            synthetic_fraction = len(synthetic) / len(available) if available else 0.0
        simulated_count = round(total * synthetic_fraction)
        selected = self._take(pool=synthetic, size=simulated_count, rng=rng)
        real_count = total - simulated_count
        if composition.ai_real_fraction is None:
            return (*selected, *self._take(pool=real, size=real_count, rng=rng))
        automatic_status = (
            AnnotationStatus.AI_PROPOSED,
            AnnotationStatus.AUTO_VALIDATED,
        )
        automatic = [item for item in real if item.frame.status in automatic_status]
        manual = [item for item in real if item.frame.status not in automatic_status]
        automatic_count = round(real_count * composition.ai_real_fraction)
        return (
            *selected,
            *self._take(pool=automatic, size=automatic_count, rng=rng),
            *self._take(pool=manual, size=real_count - automatic_count, rng=rng),
        )

    @staticmethod
    def _take(
        *, pool: list[SelectedFrame], size: int, rng: Random
    ) -> tuple[SelectedFrame, ...]:
        """Reject an impossible quota instead of silently shifting the mixture."""
        if size > len(pool):
            raise DatasetManagementError(
                problem=f"Collection quota requests {size} images with only {len(pool)} available."
            )
        return tuple(rng.sample(pool, k=size))

    def export_detection(self, *, collection: DatasetCollection, output: Path) -> Path:
        """Create COCO and YOLO views plus a lockfile recording exact training inputs."""
        selected = self.select(collection=collection)
        if not selected or output.exists():
            raise DatasetManagementError(
                problem=f"Empty collection or existing output: {output}"
            )
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as temporary:
            staging = Path(temporary) / "dataset"
            annotations = staging / "coco" / "annotations"
            annotations.mkdir(parents=True)
            frames = defaultdict(list)
            for index, item in enumerate(selected):
                frame = item.frame
                relative = (
                    Path("images")
                    / frame.split
                    / f"{index:07d}{Path(frame.image).suffix}"
                )
                target = staging / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to((item.source / frame.image).absolute())
                depth_path = None
                if frame.depth is not None:
                    depth_path = (
                        Path("depth")
                        / frame.split
                        / f"{relative.stem}{Path(frame.depth).suffix}"
                    )
                    destination = staging / depth_path
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.symlink_to((item.source / frame.depth).absolute())
                normalized = replace(
                    frame,
                    image=relative.as_posix(),
                    depth=depth_path.as_posix() if depth_path else None,
                )
                frames[frame.split].append(normalized)
                label = staging / "labels" / frame.split / f"{relative.stem}.txt"
                label.parent.mkdir(parents=True, exist_ok=True)
                label.write_text(
                    YoloDataset.labels(frame=normalized, categories=collection.classes)
                )
            for split, images in frames.items():
                (annotations / f"instances_{split}.json").write_text(
                    json.dumps(
                        CocoDataset.annotations(
                            frames=tuple(images), categories=collection.classes
                        )
                    )
                )
            descriptor = {split.value: f"images/{split}" for split in frames}
            descriptor.update(
                path=str(output.absolute()), names=list(collection.classes)
            )
            (staging / "dataset.yaml").write_text(json.dumps(descriptor))
            (staging / "manifest.json").write_text(
                json.dumps(
                    {
                        "resolution": max(item.frame.width for item in selected),
                        "classes": list(collection.classes),
                        "renderer": f"Dataset Collection · {collection.name}",
                        "seed": collection.composition.seed,
                        "rgb_only": True,
                        "records": [
                            {
                                "split": frame.split,
                                "image": frame.image,
                                "width": frame.width,
                                "height": frame.height,
                                "boxes": [
                                    {
                                        "category": collection.classes.index(
                                            item.category
                                        ),
                                        "left": item.box.left,
                                        "top": item.box.top,
                                        "right": item.box.left + item.box.width,
                                        "bottom": item.box.top + item.box.height,
                                    }
                                    for item in frame.instances
                                ],
                            }
                            for images in frames.values()
                            for frame in images
                        ],
                    }
                )
            )
            sources = [
                {
                    "version": item.identity.key,
                    "origin": item.origin,
                    "image": item.frame.image,
                    "split": item.frame.split,
                    "session": item.frame.group,
                    "sha256": item.sha256,
                    "annotation_status": item.frame.status,
                }
                for item in selected
            ]
            (staging / "collection-lock.json").write_text(
                json.dumps(
                    {
                        "collection": to_json(collection),
                        "images": sources,
                        "files": [
                            to_json(
                                LocalCache.digest(
                                    file=file, name=file.relative_to(staging).as_posix()
                                )
                            )
                            for file in sorted(staging.rglob("*"))
                            if file.is_file()
                        ],
                    }
                )
            )
            staging.rename(output)
        return output


@dataclass(kw_only=True)
class CollectionInput:
    """A trainer-facing materialization tied to immutable input checksums."""

    directory: Path
    """Resolved training dataset with its lockfile."""

    def validate(self) -> str:
        """Verify trainer inputs and return the lock's content hash for provenance."""
        lock = self.directory / "collection-lock.json"
        information = json.loads(lock.read_text())
        for item in information["files"]:
            expected = DataclassJSONSerializer.from_json(data=item, clazz=FileDigest)
            file = self.directory / expected.path
            if (
                not file.is_file()
                or LocalCache.digest(file=file, name=expected.path) != expected
            ):
                raise DatasetManagementError(
                    problem=f"Collection input changed after selection: {expected.path}"
                )
        return LocalCache.digest(file=lock, name=lock.name).sha256
