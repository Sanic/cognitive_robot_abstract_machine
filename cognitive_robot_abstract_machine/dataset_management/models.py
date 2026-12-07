"""Records shared by the warehouse, annotation review and training adapters."""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from pathlib import PurePosixPath
from re import fullmatch

from cognitive_robot_abstract_machine.dataset_management.exceptions import (
    DatasetManagementError,
)


# %% Vocabulary
class Origin(StrEnum):
    """How the images entered the catalogue."""

    REAL = "real"
    SYNTHETIC = "synthetic"


class Task(StrEnum):
    """Supervision available for a perception model."""

    DETECTION = "object_detection"
    SEGMENTATION = "instance_segmentation"
    POSE = "pose_estimation_6d"


class DatasetFormat(StrEnum):
    """Interchange conventions supported by the catalogue."""

    COCO = "coco"
    YOLO = "yolo"
    BOP = "bop"
    LABEL_STUDIO = "label_studio"
    IMAGES = "images"


class Split(StrEnum):
    """Evaluation role assigned to a frame."""

    TRAIN = "train"
    VALIDATION = "val"
    TEST = "test"


class AnnotationStatus(StrEnum):
    """Review state independent of who produced the annotations."""

    UNANNOTATED = "unannotated"
    AI_PROPOSED = "ai_proposed"
    HUMAN_ANNOTATED = "human_annotated"
    HUMAN_VERIFIED = "human_verified"
    SIMULATION_GROUND_TRUTH = "simulation_ground_truth"
    AUTO_VALIDATED = "auto_validated"
    REJECTED = "rejected"


class AnnotationProducer(StrEnum):
    """Provenance retained after corrections or validation."""

    HUMAN = "human"
    MODEL = "model"
    HUMAN_ASSISTED_BY_MODEL = "human_assisted_by_model"
    SIMULATION = "simulation"


# %% Dataset versions
@dataclass(frozen=True, kw_only=True)
class DatasetVersion:
    """Immutable logical identity independent of storage."""

    dataset_id: str
    """Identifier shared across versions."""
    version: str
    """Exact revision requested by the caller."""

    def __post_init__(self) -> None:
        """Restrict catalogue identities to single portable path components."""
        for token in (self.dataset_id, self.version):
            if not fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", token):
                raise DatasetManagementError(
                    problem=f"Invalid dataset identity: {token!r}"
                )

    @property
    def key(self) -> str:
        """Version-relative catalogue address."""
        return f"{self.dataset_id}/{self.version}"


@dataclass(frozen=True, kw_only=True)
class FileDigest:
    """Integrity record for one version-relative file."""

    path: str
    """Canonical POSIX path inside the version."""
    sha256: str
    """Hash of the entire file."""
    size: int
    """Byte length used to reject incomplete transfers."""

    def __post_init__(self) -> None:
        """Check that the inventory record points to a file inside its version."""
        path = PurePosixPath(self.path)
        if (
            path.is_absolute()
            or ".." in path.parts
            or path.as_posix() != self.path
            or self.path == "."
        ):
            raise DatasetManagementError(
                problem=f"Invalid version-relative path: {self.path!r}"
            )
        if self.size < 0 or not fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise DatasetManagementError(
                problem=f"Invalid checksum or size for {self.path!r}"
            )


@dataclass(frozen=True, kw_only=True)
class DatasetMetadata:
    """Searchable facts about the data and how it was produced."""

    origin: Origin
    """Real acquisition or simulation."""
    tasks: tuple[Task, ...]
    """Intended supervision tasks."""
    formats: tuple[DatasetFormat, ...]
    """Representations present in this version."""
    classes: tuple[str, ...]
    """Source class names in their native order."""
    contexts: tuple[str, ...] = ()
    """Environment tags such as kitchen and tabletop."""
    annotation_status: AnnotationStatus = AnnotationStatus.UNANNOTATED
    """Default status when the source has no frame-level review data."""
    generation: dict[str, str | int] = field(default_factory=dict)
    """Optional renderer, asset library and random seed."""


@dataclass(frozen=True, kw_only=True)
class DatasetManifest:
    """Published catalogue entry pointing at checksummed bytes."""

    identity: DatasetVersion
    """Identifier consumed by experiments and collections."""
    metadata: DatasetMetadata
    """Facts available without opening the data payload."""
    source: str
    """Configured warehouse backend name."""
    path: str
    """Payload directory relative to the warehouse root."""
    files: tuple[FileDigest, ...]
    """Complete inventory of the published version."""


# %% Normalized records
@dataclass(frozen=True, kw_only=True)
class BoundingBox:
    """Visible object bounds in pixel coordinates."""

    left: float
    """Left edge measured from the image origin."""
    top: float
    """Top edge measured from the image origin."""
    width: float
    """Horizontal extent in pixels."""
    height: float
    """Vertical extent in pixels."""

    def validate(self, *, image_width: int, image_height: int) -> None:
        """Check nonempty finite bounds against the image dimensions."""
        if (
            not all(map(isfinite, (self.left, self.top, self.width, self.height)))
            or self.left < -1e-4
            or self.top < -1e-4
            or self.width <= 0
            or self.height <= 0
            or self.left + self.width > image_width + 1e-4
            or self.top + self.height > image_height + 1e-4
        ):
            raise DatasetManagementError(
                problem=f"Bounding box outside the image: {self}"
            )


@dataclass(frozen=True, kw_only=True)
class ObjectInstance:
    """An object with optional segmentation, 6D pose and confidence."""

    category: str
    """Source class name, mapped when composing a collection."""
    box: BoundingBox
    """Visible object bounds in the image."""
    segmentation: dict | list | None = None
    """COCO polygons or a run-length encoded instance mask."""
    segmented_area: float | None = None
    """Area in pixels of the visible mask when known."""
    pose: dict | None = None
    """BOP model, rotation and translation when known."""
    mask: str | None = None
    """Relative per-instance mask file when supplied separately."""
    confidence: float | None = None
    """Confidence supplied by an automatic annotator."""
    crowd: bool = False
    """Whether the region marks a COCO crowd."""


@dataclass(frozen=True, kw_only=True)
class Frame:
    """An observation with supervision, geometry and capture provenance."""

    image: str
    """Version-relative POSIX path to the RGB image."""
    width: int
    """Image width in pixels."""
    height: int
    """Image height in pixels."""
    split: Split
    """Original evaluation role of this observation."""
    group: str
    """Capture session or simulated scene used to keep related frames together."""
    status: AnnotationStatus
    """Review state used by collection policies."""
    instances: tuple[ObjectInstance, ...] = ()
    """Instances in the frame, including an explicit empty annotation."""
    depth: str | None = None
    """Optional aligned depth image relative to the version root."""
    camera: dict | None = None
    """Optional calibration and extrinsics supplied by the source."""
    semantic_relations: tuple[str, ...] = ()
    """Semantic relations supplied by a scene producer."""

    def validate(self) -> None:
        """Check annotation geometry before use as supervision."""
        if not self.group or min(self.width, self.height) < 1:
            raise DatasetManagementError(
                problem=f"Invalid frame dimensions or group: {self.image}"
            )
        for instance in self.instances:
            instance.box.validate(image_width=self.width, image_height=self.height)
            polygons = instance.segmentation
            if isinstance(polygons, list) and any(
                len(polygon) < 6
                or len(polygon) % 2
                or any(
                    not isfinite(x) or not 0 <= x <= self.width for x in polygon[::2]
                )
                or any(
                    not isfinite(y) or not 0 <= y <= self.height for y in polygon[1::2]
                )
                for polygon in polygons
            ):
                raise DatasetManagementError(
                    problem=f"Invalid segmentation polygon in {self.image}."
                )
            if isinstance(polygons, dict) and (
                polygons.get("size") != [self.height, self.width]
                or "counts" not in polygons
            ):
                raise DatasetManagementError(
                    problem=f"Invalid segmentation mask dimensions in {self.image}."
                )
            pose = instance.pose
            if pose is not None and (
                len(pose.get("cam_R_m2c", ())) != 9
                or len(pose.get("cam_t_m2c", ())) != 3
                or not pose.get("obj_id")
            ):
                raise DatasetManagementError(
                    problem=f"Incomplete BOP pose in {self.image}."
                )
