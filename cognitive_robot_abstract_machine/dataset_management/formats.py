"""
Read existing datasets through a common frame and instance interface.
"""

from __future__ import annotations

# %% Imports
import json
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from os.path import abspath
from pathlib import Path
from shutil import copytree

import numpy as np
import yaml
from numpy.typing import NDArray
from PIL import Image

from cognitive_robot_abstract_machine.dataset_management.exceptions import (
    DatasetManagementError,
)
from cognitive_robot_abstract_machine.dataset_management.models import (
    AnnotationStatus,
    BoundingBox,
    DatasetFormat,
    Frame,
    ObjectInstance,
    Split,
)


# %% Common input contract
@dataclass(kw_only=True)
class FrameReader(ABC):
    """
    Expose the observations available in one version of a dataset.
    """

    directory: Path
    """
    Local or materialized root of a version.
    """

    status: AnnotationStatus
    """
    Default provenance state assigned by the registry.
    """

    groups: dict[str, str] = field(default_factory=dict)
    """
    Explicit source paths to acquisition session or simulation scene IDs.
    """

    @classmethod
    def from_format(
        cls,
        *,
        representation: DatasetFormat,
        directory: Path,
        status: AnnotationStatus,
        groups: dict[str, str],
        classes: tuple[str, ...],
    ) -> FrameReader:
        """
        Open a format adapter for the declared representation.
        """
        options = {"directory": directory, "status": status, "groups": groups}
        if representation is DatasetFormat.BOP:
            registry = directory / "object_registry.json"
            labels = (
                {
                    int(number): classes[item["category"]]
                    for number, item in json.loads(registry.read_text()).items()
                }
                if registry.exists()
                else {}
            )
            return BopDataset(**options, model_classes=labels)
        readers = {
            DatasetFormat.COCO: CocoDataset,
            DatasetFormat.YOLO: YoloDataset,
            DatasetFormat.IMAGES: ImageDirectoryDataset,
        }
        if representation not in readers:
            raise DatasetManagementError(
                problem="Import Label Studio results into a version before reading its frames."
            )
        return readers[representation](**options)

    @abstractmethod
    def read_frames(self, *, split: Split) -> tuple[Frame, ...]:
        """
        Read a split while retaining source names and geometric supervision.
        """

    def group_for_image(self, *, image: str) -> str:
        """
        Resolve the supplied grouping or derive one from standard sequence names.
        """
        stem = Path(image).stem
        prefix, separator, suffix = stem.partition("_")
        if separator and prefix.isdecimal() and suffix.isdecimal():
            return self.groups.get(image, prefix)
        return self.groups.get(image, image)

    def relative_image(self, *, path: Path) -> str:
        """
        Require version-contained image references for portable materialization.
        """
        root = Path(abspath(self.directory))
        absolute = Path(abspath(path))
        if not absolute.is_relative_to(root) or not path.is_file():
            raise DatasetManagementError(
                problem=f"Missing or out-of-version image: {path}"
            )
        return absolute.relative_to(root).as_posix()


# %% COCO
@dataclass(kw_only=True)
class CocoDataset(FrameReader):
    """
    COCO detection or segmentation with original category and image IDs.
    """

    def read_frames(self, *, split: Split) -> tuple[Frame, ...]:
        annotations = self.directory / "coco" / "annotations"
        if not annotations.is_dir():
            annotations = self.directory / "annotations"
        filename = annotations / f"instances_{split}.json"
        if not filename.is_file():
            return ()
        data = json.loads(filename.read_text())
        categories = {entry["id"]: entry["name"] for entry in data["categories"]}
        instances = defaultdict(list)
        for annotation in data["annotations"]:
            left, top, width, height = annotation["bbox"]
            instances[annotation["image_id"]].append(
                ObjectInstance(
                    category=categories[annotation["category_id"]],
                    box=BoundingBox(left=left, top=top, width=width, height=height),
                    segmentation=annotation.get("segmentation") or None,
                    segmented_area=annotation.get("area"),
                    pose=annotation.get("object_pose"),
                    crowd=bool(annotation.get("iscrowd", 0)),
                )
            )
        frames = []
        for image in data["images"]:
            path = self.directory / image["file_name"]
            if not path.is_file():
                path = annotations.parent / image["file_name"]
            relative = self.relative_image(path=path)
            with Image.open(path) as pixels:
                if pixels.size != (image["width"], image["height"]):
                    raise DatasetManagementError(
                        problem=f"COCO image dimensions disagree with {relative}."
                    )
            frame = Frame(
                image=relative,
                width=image["width"],
                height=image["height"],
                split=split,
                group=self.groups.get(
                    relative,
                    str(image.get("video_id") or self.group_for_image(image=relative)),
                ),
                status=AnnotationStatus(image.get("annotation_status", self.status)),
                instances=tuple(instances[image["id"]]),
                camera=image.get("camera"),
                depth=image.get("depth"),
                semantic_relations=tuple(image.get("semantic_relations", ())),
            )
            frame.validate()
            frames.append(frame)
        return tuple(frames)

    @staticmethod
    def annotations(
        *, frames: tuple[Frame, ...], categories: tuple[str, ...]
    ) -> dict[str, list]:
        """
        Produce COCO detection and available segmentation annotations.
        """
        identifiers = {
            category: index for index, category in enumerate(categories, start=1)
        }
        images = []
        instances = []
        for image_number, frame in enumerate(frames, start=1):
            images.append(
                {
                    "id": image_number,
                    "file_name": frame.image,
                    "width": frame.width,
                    "height": frame.height,
                    "video_id": frame.group,
                    "annotation_status": frame.status,
                    **({"camera": frame.camera} if frame.camera else {}),
                    **({"depth": frame.depth} if frame.depth else {}),
                    **(
                        {"semantic_relations": frame.semantic_relations}
                        if frame.semantic_relations
                        else {}
                    ),
                }
            )
            for instance in frame.instances:
                box = instance.box
                instances.append(
                    {
                        "id": len(instances) + 1,
                        "image_id": image_number,
                        "category_id": identifiers[instance.category],
                        "bbox": [box.left, box.top, box.width, box.height],
                        "area": instance.segmented_area
                        if instance.segmented_area is not None
                        else box.width * box.height,
                        "iscrowd": int(instance.crowd),
                        "segmentation": instance.segmentation or [],
                        **({"object_pose": instance.pose} if instance.pose else {}),
                    }
                )
        return {
            "images": images,
            "annotations": instances,
            "categories": [
                {"id": number, "name": label} for label, number in identifiers.items()
            ],
        }

    @staticmethod
    def encode_mask(*, mask: NDArray[np.bool_]) -> dict[str, list[int]]:
        """
        Encode a binary image as a lossless, column-major COCO instance mask.
        """
        flattened = mask.ravel(order="F")
        transitions = np.flatnonzero(flattened[1:] != flattened[:-1]) + 1
        counts = np.diff(np.concatenate(([0], transitions, [flattened.size]))).tolist()
        if flattened[0]:
            counts.insert(0, 0)
        return {"size": list(mask.shape), "counts": counts}


# %% YOLO
@dataclass(kw_only=True)
class YoloDataset(FrameReader):
    """
    Read Ultralytics detection boxes and polygon segmentation labels.
    """

    def read_frames(self, *, split: Split) -> tuple[Frame, ...]:
        descriptor_file = self.directory / "dataset.yaml"
        if not descriptor_file.is_file():
            descriptor_file = self.directory / "data.yaml"
        descriptor = yaml.safe_load(descriptor_file.read_text())
        configured = descriptor.get(split.value)
        if not configured:
            return ()
        names = descriptor["names"]
        categories = (
            dict(enumerate(names))
            if isinstance(names, list)
            else {int(number): name for number, name in names.items()}
        )
        candidates = configured if isinstance(configured, list) else [configured]
        configured_root = self.directory / descriptor.get("path", ".")
        root = (
            configured_root
            if configured_root.is_dir()
            and configured_root.resolve().is_relative_to(self.directory.resolve())
            else self.directory
        )
        images = [
            image
            for candidate in candidates
            for image in self._images(path=root / candidate)
        ]
        frames = []
        for path in sorted(set(images)):
            relative = self.relative_image(path=path)
            segments = list(Path(relative).parts)
            if "images" in segments:
                segments[segments.index("images")] = "labels"
            label = (self.directory / Path(*segments)).with_suffix(".txt")
            with Image.open(path) as image:
                width, height = image.size
            rows = label.read_text().splitlines() if label.exists() else ()
            instances = tuple(
                self._instance(
                    row=row, categories=categories, width=width, height=height
                )
                for row in rows
                if row.strip()
            )
            frame = Frame(
                image=relative,
                width=width,
                height=height,
                split=split,
                group=self.group_for_image(image=relative),
                status=self.status,
                instances=instances,
            )
            frame.validate()
            frames.append(frame)
        return tuple(frames)

    def _images(self, *, path: Path) -> list[Path]:
        """
        Expand a YOLO directory, image-list file, or single image.
        """
        if path.is_dir():
            return [
                image
                for image in path.rglob("*")
                if image.is_file()
                and image.suffix.lower() in Image.registered_extensions()
            ]
        if path.suffix == ".txt":
            return [
                path.parent / entry.strip()
                for entry in path.read_text().splitlines()
                if entry.strip()
            ]
        return [path]

    def _instance(
        self, *, row: str, categories: dict[int, str], width: int, height: int
    ) -> ObjectInstance:
        """
        Convert normalized box or polygon geometry into pixel coordinates.
        """
        number, *geometry = row.split()
        values = list(map(float, geometry))
        if len(values) == 4:
            center_x, center_y, span_x, span_y = values
            box = BoundingBox(
                left=(center_x - span_x / 2) * width,
                top=(center_y - span_y / 2) * height,
                width=span_x * width,
                height=span_y * height,
            )
            return ObjectInstance(category=categories[int(number)], box=box)
        if len(values) < 6 or len(values) % 2:
            raise DatasetManagementError(
                problem=f"Invalid YOLO annotation geometry: {row}"
            )
        columns = [coordinate * width for coordinate in values[::2]]
        rows = [coordinate * height for coordinate in values[1::2]]
        box = BoundingBox(
            left=min(columns),
            top=min(rows),
            width=max(columns) - min(columns),
            height=max(rows) - min(rows),
        )
        polygon = [
            coordinate
            for pair in zip(columns, rows, strict=True)
            for coordinate in pair
        ]
        return ObjectInstance(
            category=categories[int(number)], box=box, segmentation=[polygon]
        )

    @staticmethod
    def labels(*, frame: Frame, categories: tuple[str, ...]) -> str:
        """
        Encode detection boxes in the collection's explicit category order.
        """
        annotations = []
        for instance in frame.instances:
            box = instance.box
            coordinates = (
                (box.left + box.width / 2) / frame.width,
                (box.top + box.height / 2) / frame.height,
                box.width / frame.width,
                box.height / frame.height,
            )
            annotations.append(
                f"{categories.index(instance.category)} "
                + " ".join(f"{coordinate:.8f}" for coordinate in coordinates)
            )
        return "".join(f"{line}\n" for line in annotations)


# %% Unannotated RGB
@dataclass(kw_only=True)
class ImageDirectoryDataset(FrameReader):
    """
    Open an image inventory for human or model annotation.
    """

    def read_frames(self, *, split: Split) -> tuple[Frame, ...]:
        base = self.directory / "images"
        folder = base / split.value
        if not folder.is_dir() and split is Split.TRAIN:
            folder = base
        frames = []
        for path in sorted(folder.rglob("*")):
            if (
                not path.is_file()
                or path.suffix.lower() not in Image.registered_extensions()
            ):
                continue
            if folder == base and path.relative_to(base).parts[0] in tuple(Split):
                continue
            relative = self.relative_image(path=path)
            with Image.open(path) as image:
                width, height = image.size
            captured = self.directory / "observations" / f"{path.stem}.json"
            group = self.group_for_image(image=relative)
            if captured.is_file():
                group = self.groups.get(
                    relative, json.loads(captured.read_text())["session"]
                )
            frames.append(
                Frame(
                    image=relative,
                    width=width,
                    height=height,
                    split=split,
                    group=group,
                    status=self.status,
                )
            )
        return tuple(frames)


# %% BOP
@dataclass(kw_only=True)
class BopDataset(FrameReader):
    """
    Read calibrated RGB-D frames with object-model poses and visible masks.
    """

    model_classes: dict[int, str] = field(default_factory=dict)
    """
    Named classes by BOP object ID, defaulting to the model identifier.
    """

    def export(self, *, output: Path) -> Path:
        """
        Export existing BOP assets only after validating their pose references.
        """
        frames = tuple(
            frame for split in Split for frame in self.read_frames(split=split)
        )
        self.validate_models(frames=frames)
        return copytree(self.bop_directory, output)

    @property
    def bop_directory(self) -> Path:
        """
        Dataset root containing native BOP split and model folders.
        """
        nested = self.directory / "bop"
        return nested if nested.is_dir() else self.directory

    def validate_models(self, *, frames: tuple[Frame, ...]) -> None:
        """
        Check calibration and every native annotation's referenced model asset.
        """
        base = self.bop_directory
        models = base / "models"
        if not frames or not (models / "models_info.json").is_file():
            raise DatasetManagementError(
                problem="BOP export requires calibrated frames and BOP models with models_info.json."
            )
        model_ids = {
            pose["obj_id"]
            for source in base.glob("*/*/scene_gt.json")
            for poses in json.loads(source.read_text()).values()
            for pose in poses
        }
        missing_assets = [
            model
            for model in model_ids
            if not (models / f"obj_{model:06d}.ply").is_file()
        ]
        if missing_assets or any(
            not frame.camera or len(frame.camera.get("cam_K", ())) != 9
            for frame in frames
        ):
            raise DatasetManagementError(
                problem=f"Incomplete BOP assets or calibration, missing models: {missing_assets}."
            )

    def read_frames(self, *, split: Split) -> tuple[Frame, ...]:
        base = self.bop_directory
        scenes = ("train_pbr", "train") if split is Split.TRAIN else (split.value,)
        frames = []
        for name in scenes:
            for ground_truth in sorted((base / name).glob("*/scene_gt.json")):
                frames.extend(self._scene(truth=ground_truth, split=split))
        return tuple(frames)

    def _scene(self, *, truth: Path, split: Split) -> tuple[Frame, ...]:
        """
        Read the camera, poses and visible geometry registered to each RGB frame.
        """
        scene = truth.parent
        source = json.loads(truth.read_text())
        cameras = json.loads((scene / "scene_camera.json").read_text())
        visibility = json.loads((scene / "scene_gt_info.json").read_text())
        frames = []
        for stamp, poses in source.items():
            filename = f"{int(stamp):06d}"
            image = next(iter(sorted((scene / "rgb").glob(f"{filename}.*"))))
            relative = self.relative_image(path=image)
            with Image.open(image) as data:
                width, height = data.size
            depth = scene / "depth" / f"{filename}.png"
            instances = tuple(
                self._pose_instance(
                    pose=pose,
                    info=info,
                    mask=scene / "mask_visib" / f"{filename}_{index:06d}.png",
                )
                for index, (pose, info) in enumerate(
                    zip(poses, visibility[stamp], strict=True)
                )
                if info["bbox_visib"][2] > 0 and info["bbox_visib"][3] > 0
            )
            frame = Frame(
                image=relative,
                width=width,
                height=height,
                split=split,
                group=self.groups.get(relative, f"{scene.parent.name}/{scene.name}"),
                status=self.status,
                instances=instances,
                depth=depth.relative_to(self.directory).as_posix()
                if depth.is_file()
                else None,
                camera=cameras[stamp],
            )
            frame.validate()
            frames.append(frame)
        return tuple(frames)

    def _pose_instance(self, *, pose: dict, info: dict, mask: Path) -> ObjectInstance:
        """
        Keep model coordinates and visible bounds for an annotated object.
        """
        left, top, width, height = info["bbox_visib"]
        number = pose["obj_id"]
        segmentation = None
        if mask.is_file():
            with Image.open(mask) as image:
                segmentation = CocoDataset.encode_mask(
                    mask=np.asarray(image.convert("L")) > 0
                )
        return ObjectInstance(
            category=self.model_classes.get(number, f"obj_{number:06d}"),
            box=BoundingBox(left=left, top=top, width=width, height=height),
            pose=pose,
            segmentation=segmentation,
            segmented_area=info.get("px_count_visib"),
            mask=mask.relative_to(self.directory).as_posix()
            if mask.is_file()
            else None,
        )
