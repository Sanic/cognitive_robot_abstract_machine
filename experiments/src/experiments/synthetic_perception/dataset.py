"""
Write a scene-disjoint dataset with YOLO boxes and aligned RGB-D ground truth.
"""

from __future__ import annotations

import json

# %% Imports
from dataclasses import asdict, dataclass
from os import link
from pathlib import Path

import mujoco
import numpy as np
from experiments.synthetic_perception.bop import BopWriter
from experiments.synthetic_perception.coco import InstanceExport
from experiments.synthetic_perception.robocasa_assets import RoboCasaCategory
from experiments.synthetic_perception.tabletop import (
    SampledScene,
    Split,
    Tabletop,
    TabletopConfiguration,
    TabletopSampler,
    YcbObject,
)
from numpy.typing import NDArray
from physics_simulators.filament_capture import FilamentCapture
from PIL import Image

# %% Annotations


@dataclass(kw_only=True)
class DetectionBox:
    """
    Visible pixel bounds for one instance, with exclusive right and bottom edges.
    """

    category: int
    """
    Zero-based YOLO category index.
    """

    left: int
    """
    First included column.
    """

    top: int
    """
    First included row.
    """

    right: int
    """
    First column outside the box on its right.
    """

    bottom: int
    """
    First row outside the box on its bottom.
    """

    @classmethod
    def from_mask(
        cls, *, mask: NDArray[np.uint8], categories: range
    ) -> list[DetectionBox]:
        """
        Compute tight visible boxes from one-based instance IDs in a pixel mask.
        """
        boxes = []
        for category in categories:
            rows, columns = np.nonzero(mask == category + 1)
            if rows.size:
                boxes.append(
                    cls(
                        category=category,
                        left=int(columns.min()),
                        top=int(rows.min()),
                        right=int(columns.max()) + 1,
                        bottom=int(rows.max()) + 1,
                    )
                )
        return boxes

    def yolo_label(self, *, resolution: int, image_height: int | None = None) -> str:
        """
        Serialize the center and extent normalized to their respective image axes.
        """
        image_height = image_height or resolution
        center_x = (self.left + self.right) / (2 * resolution)
        center_y = (self.top + self.bottom) / (2 * image_height)
        width = (self.right - self.left) / resolution
        height = (self.bottom - self.top) / image_height
        return f"{self.category} {center_x:.8f} {center_y:.8f} {width:.8f} {height:.8f}"


@dataclass(kw_only=True)
class DatasetWriter:
    """
    Generate aligned samples and persist the training and review inputs.
    """

    output: Path
    """
    A new experiment directory.
    """

    configuration: TabletopConfiguration
    """
    Sampling and asset configuration recorded in the manifest.
    """

    @property
    def classes(self) -> list[str]:
        """
        Class names in the order expected by the dataset adapters.
        """
        classes = [asset.category for asset in YcbObject]
        if self.configuration.robocasa:
            classes.extend(category.label for category in RoboCasaCategory)
        return classes

    def generate(self) -> None:
        """
        Generate separate scene sets and publish their index after completion.
        """
        self.output.mkdir(parents=True, exist_ok=False)
        if self.configuration.robocasa:
            self.configuration.robocasa.prepare()
        records = []
        registry: dict[int, dict] = {}
        split_seeds = np.random.SeedSequence(self.configuration.seed).spawn(len(Split))
        annotations = InstanceExport(
            directory=self.output,
            width=self.configuration.resolution,
            height=self.configuration.height,
            classes=self.classes,
        )
        for (split, count), seed in zip(
            self.configuration.split_sizes.items(), split_seeds, strict=True
        ):
            records.extend(
                self._generate_split(
                    split=split,
                    count=count,
                    seed=seed,
                    annotations=annotations,
                    registry=registry,
                )
            )
        self._write_indexes(records=records)
        (self.output / "object_registry.json").write_text(
            json.dumps(registry, indent=2)
        )
        dataset_variants = {
            "resolution": [self.configuration.resolution, self.configuration.height],
            "seed": self.configuration.seed,
            "splits": self.configuration.split_sizes,
            "physics_steps": self.configuration.physics_steps,
        }
        (self.output / "config.yaml").write_text(json.dumps(dataset_variants, indent=2))

    def _generate_split(
        self,
        *,
        split: Split,
        count: int,
        seed: np.random.SeedSequence,
        annotations: InstanceExport,
        registry: dict[int, dict],
    ) -> list[dict[str, object]]:
        """
        Build a partition with the variants assigned to it and export its samples.
        """
        scene_directory = self.output / "scenes" / split
        scene_directory.mkdir(parents=True)
        scene = Tabletop(configuration=self.configuration).compile_scene(
            directory=scene_directory, split=split
        )
        capture = FilamentCapture(
            model=scene.model,
            width=self.configuration.resolution,
            height=self.configuration.height,
            software_rendering=self.configuration.software_rendering,
        )
        sampler = TabletopSampler(
            capture=capture,
            data=mujoco.MjData(scene.model),
            configuration=self.configuration,
            objects=scene.objects,
            distractor_bodies=scene.distractor_bodies,
        )
        pose_export = BopWriter(root=self.output / "bop", split=split, scene=scene)
        pose_export.prepare()
        for item in scene.objects:
            entry = registry.setdefault(
                item.model_number,
                {"source": item.source, "category": item.category, "splits": []},
            )
            entry["splits"].append(split)
        for folder in ("images", "labels", "depth", "masks"):
            (self.output / folder / split).mkdir(parents=True)
        random = np.random.default_rng(seed)
        records = [
            self._write_sample(
                sample=sampler.sample(random=random),
                split=split,
                index=index,
                categories=sampler.geometry_categories,
                annotations=annotations,
                pose_export=pose_export,
            )
            for index in range(count)
        ]
        annotations.finish(split=split)
        pose_export.finish()
        print(f"{split}: {count} independently settled scenes", flush=True)
        return records

    def _write_sample(
        self,
        *,
        sample: SampledScene,
        split: Split,
        index: int,
        categories: dict[int, int],
        annotations: InstanceExport | None = None,
        pose_export: BopWriter | None = None,
    ) -> dict[str, object]:
        """
        Write review images and labels from the same registered geometry array.
        """
        frame = sample.frame
        name = f"{index:05d}"
        image_path = Path("images") / split / f"{name}.jpg"
        depth_path = Path("depth") / split / f"{name}.png"
        mask_path = Path("masks") / split / f"{name}.png"
        instances = np.zeros_like(frame.geometry, dtype=np.uint8)
        for geometry, category in categories.items():
            instances[frame.geometry == geometry] = category + 1
        boxes = DetectionBox.from_mask(
            mask=instances, categories=range(len(self.classes))
        )
        depth_millimeters = np.rint(frame.depth * 1000).clip(0, 65535).astype(np.uint16)
        Image.fromarray(frame.color).save(self.output / image_path, quality=94)
        Image.fromarray(depth_millimeters).save(self.output / depth_path)
        Image.fromarray(instances).save(self.output / mask_path)
        labels = "".join(
            box.yolo_label(
                resolution=self.configuration.resolution,
                image_height=self.configuration.height,
            )
            + "\n"
            for box in boxes
        )
        (self.output / "labels" / split / f"{name}.txt").write_text(labels)
        poses = []
        if annotations:
            annotations.record(image=image_path, instance_mask=instances, split=split)
        if pose_export:
            poses = pose_export.write_frame(
                index=index,
                sample=sample,
                rgb=self.output / image_path,
                depth=self.output / depth_path,
                depth_values=depth_millimeters,
            )
        return {
            "split": split,
            "image": image_path.as_posix(),
            "depth": depth_path.as_posix(),
            "mask": mask_path.as_posix(),
            "boxes": [asdict(box) for box in boxes],
            "intrinsics": frame.intrinsics.tolist(),
            "world_from_camera": frame.world_from_camera.tolist(),
            "qpos": sample.state,
            "table_color": sample.table_color,
            "lighting": sample.lighting,
            "poses": poses,
        }

    def _write_indexes(self, *, records: list[dict[str, object]]) -> None:
        """
        Publish the manifest and Ultralytics dataset descriptor.
        """
        classes = self.classes
        descriptor = {
            "path": str(self.output),
            **{split.value: f"images/{split}" for split in Split},
            "names": classes,
        }
        (self.output / "dataset.yaml").write_text(json.dumps(descriptor, indent=2))
        segmentation = self.output / "segmentation"
        if segmentation.exists():
            for split in Split:
                target = segmentation / "images" / split
                target.mkdir(parents=True)
                for image in (self.output / "images" / split).iterdir():
                    link(image, target / image.name)
            segmentation_descriptor = {**descriptor, "path": str(segmentation)}
            (segmentation / "dataset.yaml").write_text(
                json.dumps(segmentation_descriptor, indent=2)
            )
        manifest = {
            "renderer": f"MuJoCo {mujoco.__version__} / Filament",
            "seed": self.configuration.seed,
            "resolution": self.configuration.resolution,
            "height": self.configuration.height,
            "physics_steps": self.configuration.physics_steps,
            "classes": classes,
            "assets": list(YcbObject),
            "training_distractors": list(self.configuration.distractors),
            "depth_unit": "millimeter",
            "records": records,
        }
        (self.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
