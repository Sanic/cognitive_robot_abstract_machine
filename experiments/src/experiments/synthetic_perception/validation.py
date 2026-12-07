"""
Verify scene independence and agreement between labels and pixel annotations.
"""

from __future__ import annotations

import hashlib
import json

# %% Imports
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from experiments.synthetic_perception.dataset import DetectionBox
from experiments.synthetic_perception.exceptions import DatasetGenerationError
from experiments.synthetic_perception.export_validation import ExportValidator
from experiments.synthetic_perception.tabletop import Split
from PIL import Image

# %% Validation


@dataclass(kw_only=True)
class DatasetCounts:
    """
    Counts for the splits of a validated dataset.
    """

    images: dict[Split, int]
    """
    Number of unique scenes in each split.
    """

    instances: dict[Split, int]
    """
    Number of visible instances with YOLO labels in each split.
    """


@dataclass(kw_only=True)
class DatasetValidator:
    """
    Check that the inputs read by a detector agree with the dataset manifest.
    """

    dataset: Path
    """
    Directory containing the manifest, images, and labels.
    """

    def validate(self) -> DatasetCounts:
        """
        Verify file geometry, YOLO annotations and uniqueness across splits.
        """
        manifest = json.loads((self.dataset / "manifest.json").read_text())
        resolution = manifest["resolution"]
        height = manifest.get("height", resolution)
        classes = len(manifest["classes"])
        states = set()
        image_hashes = set()
        images = dict.fromkeys(Split, 0)
        instances = dict.fromkeys(Split, 0)
        for record in manifest["records"]:
            split = Split(record["split"])
            image_path = self.dataset / record["image"]
            digest = hashlib.sha256(image_path.read_bytes()).digest()
            state = tuple(record["qpos"])
            if state in states or digest in image_hashes:
                raise DatasetGenerationError(
                    problem=f"Repeated scene or RGB image: {record['image']}"
                )
            states.add(state)
            image_hashes.add(digest)
            boxes = [DetectionBox(**box) for box in record["boxes"]]
            self._verify_annotation(
                record=record,
                split=split,
                boxes=boxes,
                resolution=resolution,
                height=height,
                classes=classes,
            )
            images[split] += 1
            instances[split] += len(boxes)
        if not all(images.values()):
            raise DatasetGenerationError(
                problem="Every dataset split must have at least one scene."
            )
        if (self.dataset / "bop").exists():
            ExportValidator(dataset=self.dataset).validate()
        return DatasetCounts(images=images, instances=instances)

    def _verify_annotation(
        self,
        *,
        record: dict,
        split: Split,
        boxes: list[DetectionBox],
        resolution: int,
        height: int,
        classes: int,
    ) -> None:
        """
        Check registered dimensions, mask bounds and the corresponding YOLO text.
        """
        image_path = self.dataset / record["image"]
        with (
            Image.open(image_path) as image,
            Image.open(self.dataset / record["mask"]) as mask_image,
            Image.open(self.dataset / record["depth"]) as depth_image,
        ):
            expected_size = (resolution, height)
            if (image.size, mask_image.size, depth_image.size) != (expected_size,) * 3:
                raise DatasetGenerationError(
                    problem=f"RGB, depth and mask dimensions disagree for {image_path}"
                )
            mask = np.asarray(mask_image)
            depth = np.asarray(depth_image)
        if (
            mask.ndim != 2
            or mask.max() > classes
            or depth.dtype != np.uint16
            or np.any(depth[mask != 0] == 0)
        ):
            raise DatasetGenerationError(
                problem=f"Invalid mask values or depth for {image_path}"
            )
        measured_boxes = DetectionBox.from_mask(mask=mask, categories=range(classes))
        if measured_boxes != boxes:
            raise DatasetGenerationError(
                problem=f"The recorded boxes disagree with the mask for {image_path}"
            )
        label_file = self.dataset / "labels" / split / f"{image_path.stem}.txt"
        expected = [
            box.yolo_label(resolution=resolution, image_height=height) for box in boxes
        ]
        if label_file.read_text().strip().splitlines() != expected:
            raise DatasetGenerationError(
                problem=f"YOLO labels disagree with the registered mask for {image_path}"
            )
