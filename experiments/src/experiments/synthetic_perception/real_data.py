"""
Import real benchmark images or COCO annotations into the detector dataset contract.
"""

from __future__ import annotations

import json

# %% Imports
from dataclasses import dataclass
from os import link
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile

from experiments.synthetic_perception.dataset import DetectionBox

# %% Real benchmark split


@dataclass(kw_only=True)
class YcbVideoBenchmark:
    """
    Materialize the real BOP19 frames with the experiment's YCB classes.
    """

    archive: Path
    """
    Official BOP19 YCB-Video test archive.
    """

    output: Path
    """
    Destination for the real RGB images and labels.
    """

    classes: list[str]
    """
    Detector class order shared with the synthetic dataset.
    """

    def prepare(self) -> Path:
        """
        Keep hard negatives while recording each image's source video.
        """
        descriptor = self.output / "dataset.yaml"
        if descriptor.is_file():
            return descriptor
        image_directory = self.output / "images"
        label_directory = self.output / "labels"
        image_directory.mkdir(parents=True, exist_ok=True)
        label_directory.mkdir(parents=True, exist_ok=True)
        records = []
        categories = {
            2: self.classes.index("cracker box"),
            4: self.classes.index("tomato soup can"),
            5: self.classes.index("mustard bottle"),
        }
        with ZipFile(self.archive) as source:
            scenes = sorted(
                Path(name).parent.as_posix()
                for name in source.namelist()
                if name.endswith("/scene_gt.json")
            )
            for scene in scenes:
                poses = json.loads(source.read(f"{scene}/scene_gt.json"))
                statistics = json.loads(source.read(f"{scene}/scene_gt_info.json"))
                calibrations = json.loads(source.read(f"{scene}/scene_camera.json"))
                for frame, objects in poses.items():
                    source_stem = f"{int(frame):06d}"
                    stem = f"{Path(scene).name}_{source_stem}"
                    rgb = source.read(f"{scene}/rgb/{source_stem}.png")
                    (image_directory / f"{stem}.png").write_bytes(rgb)
                    boxes = []
                    for pose, info in zip(objects, statistics[frame], strict=True):
                        if (
                            pose["obj_id"] not in categories
                            or not info["px_count_visib"]
                        ):
                            continue
                        left, top, width, height = info["bbox_visib"]
                        box = DetectionBox(
                            category=categories[pose["obj_id"]],
                            left=left,
                            top=top,
                            right=left + width,
                            bottom=top + height,
                        )
                        boxes.append(box.yolo_label(resolution=640, image_height=480))
                    (label_directory / f"{stem}.txt").write_text("\n".join(boxes))
                    records.append(
                        {
                            "image": f"images/{stem}.png",
                            "sequence": Path(scene).name,
                            "frame": int(frame),
                            "camera": calibrations[frame],
                        }
                    )
        (self.output / "manifest.json").write_text(
            json.dumps({"source": "YCB-V BOP19", "records": records}, indent=2)
        )
        descriptor.write_text(
            json.dumps(
                {
                    "path": str(self.output),
                    "names": self.classes,
                    "train": [],
                    "val": "images",
                    "test": "images",
                },
                indent=2,
            )
        )
        return descriptor


@dataclass(kw_only=True)
class CocoDetectionImport:
    """
    Adapt externally annotated COCO boxes to existing detector class indices.
    """

    annotation_file: Path
    """
    COCO instance JSON, such as a Label Studio export.
    """

    image_root: Path
    """
    Directory against which COCO file names are resolved.
    """

    output: Path
    """
    Directory for one externally assigned split.
    """

    classes: list[str]
    """
    Experiment classes to match by name.
    """

    def import_split(self) -> None:
        """
        Write YOLO input layouts with the source image's own width and height.
        """
        data = json.loads(self.annotation_file.read_text())
        categories = {
            entry["id"]: self.classes.index(entry["name"])
            for entry in data["categories"]
            if entry["name"] in self.classes
        }
        annotations: dict[int, list[DetectionBox]] = {}
        for record in data["annotations"]:
            if record["category_id"] not in categories or record.get("iscrowd", 0):
                continue
            left, top, width, height = record["bbox"]
            annotations.setdefault(record["image_id"], []).append(
                DetectionBox(
                    category=categories[record["category_id"]],
                    left=left,
                    top=top,
                    right=left + width,
                    bottom=top + height,
                )
            )
        images = self.output / "images"
        labels = self.output / "labels"
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for record in data["images"]:
            source = self.image_root / record["file_name"]
            stem = str(record["id"])
            copyfile(source, images / f"{stem}{source.suffix}")
            output = [
                box.yolo_label(
                    resolution=record["width"], image_height=record["height"]
                )
                for box in annotations.get(record["id"], [])
            ]
            (labels / f"{stem}.txt").write_text("\n".join(output))


@dataclass(kw_only=True)
class RealSequencePartition:
    """
    Reserve independent real sequences for mixed-training experiments.
    """

    source: Path
    """
    Real dataset with sequence IDs in its manifest.
    """

    training: Path
    """
    Separate YOLO layout with only the assigned training videos.
    """

    training_sequences: tuple[str, ...]
    """
    Real sequences that may be used for training in this experiment.
    """

    def prepare(self) -> tuple[str, ...]:
        """
        Materialize real training images and return the disjoint holdout sequences.
        """
        frames = json.loads((self.source / "manifest.json").read_text())["records"]
        image_directory = self.training / "images"
        label_directory = self.training / "labels"
        image_directory.mkdir(parents=True, exist_ok=True)
        label_directory.mkdir(parents=True, exist_ok=True)
        holdout = set()
        for frame in frames:
            if frame["sequence"] not in self.training_sequences:
                holdout.add(frame["sequence"])
                continue
            image = Path(frame["image"])
            label = f"{image.stem}.txt"
            for source, target in (
                (self.source / image, image_directory / image.name),
                (self.source / "labels" / label, label_directory / label),
            ):
                if not target.is_file():
                    link(source, target)
        return tuple(sorted(holdout))


@dataclass(kw_only=True)
class YcbVideoPoseData:
    """
    Prepare the real BOP benchmark geometry for the experiment's YCB categories.
    """

    frames: Path
    """
    YCB-V BOP19 test archive.
    """

    models: Path
    """
    Official BOP YCB-V model archive.
    """

    output: Path
    """
    Prepared BOP dataset root.
    """

    @property
    def categories(self) -> dict[int, int]:
        """
        BOP object numbers for cracker box, soup can and mustard bottle.
        """
        return {2: 0, 4: 1, 5: 2}

    def prepare(self) -> None:
        """
        Extract only the assets used by the real pose evaluation.
        """
        marker = self.output / "categories.json"
        if marker.is_file():
            return
        model_names = {f"obj_{number:06d}.ply" for number in self.categories}
        with ZipFile(self.models) as archive:
            for name in archive.namelist():
                path = Path(name)
                if (
                    path.parent.as_posix() == "models_eval"
                    and path.name in model_names | {"models_info.json"}
                ):
                    archive.extract(name, path=self.output)
        with ZipFile(self.frames) as archive:
            for name in archive.namelist():
                path = Path(name)
                if not path.parts or path.parts[0] != "test":
                    continue
                if path.suffix == ".json" or path.parent.name in (
                    "rgb",
                    "depth",
                    "mask_visib",
                ):
                    archive.extract(name, path=self.output)
        marker.write_text(json.dumps(self.categories))
