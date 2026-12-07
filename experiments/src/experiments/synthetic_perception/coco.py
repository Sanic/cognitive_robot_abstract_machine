"""
Export registered instance annotations in COCO and YOLO segmentation formats.
"""

from __future__ import annotations

import json

# %% Imports
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from experiments.synthetic_perception.tabletop import Split
from numpy.typing import NDArray

from cognitive_robot_abstract_machine.dataset_management.formats import CocoDataset

# %% Segmentation exporters


@dataclass(kw_only=True)
class InstanceExport:
    """
    Write the same visible masks for portable COCO and YOLO segmentation.
    """

    directory: Path
    """
    Root of the experiment containing the RGB and mask directories.
    """

    width: int
    """
    Number of image columns.
    """

    height: int
    """
    Number of image rows.
    """

    classes: list[str]
    """
    Detector class index to human-readable category name.
    """

    images: list[dict] = field(default_factory=list, init=False)
    """
    COCO image entries for the current split.
    """

    annotations: list[dict] = field(default_factory=list, init=False)
    """
    COCO annotations for the current split.
    """

    @staticmethod
    def decode_mask(*, segmentation: dict) -> NDArray[np.uint8]:
        """
        Decode an uncompressed COCO raster in column-major order.
        """
        counts = segmentation["counts"]
        return np.repeat(np.arange(len(counts), dtype=np.uint8) % 2, counts).reshape(
            segmentation["size"], order="F"
        )

    def record(
        self, *, image: Path, instance_mask: NDArray[np.uint8], split: Split
    ) -> None:
        """
        Append boxes and exact masks and write their derived YOLO polygons.
        """
        image_number = len(self.images) + 1
        self.images.append(
            {
                "id": image_number,
                "file_name": image.as_posix(),
                "width": self.width,
                "height": self.height,
            }
        )
        labels = []
        for label in np.unique(instance_mask):
            if label == 0:
                continue
            mask = instance_mask == label
            rows, columns = np.nonzero(mask)
            category = int(label)
            self.annotations.append(
                {
                    "id": len(self.annotations) + 1,
                    "image_id": image_number,
                    "category_id": category,
                    "area": int(rows.size),
                    "iscrowd": 0,
                    "bbox": [
                        int(columns.min()),
                        int(rows.min()),
                        int(np.ptp(columns)) + 1,
                        int(np.ptp(rows)) + 1,
                    ],
                    "segmentation": CocoDataset.encode_mask(mask=mask),
                }
            )
            contours, _ = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            polygon = max(contours, key=cv2.contourArea).reshape(-1, 2)
            if len(polygon) >= 3:
                normalized = polygon / [self.width, self.height]
                labels.append(
                    f"{category - 1} "
                    + " ".join(f"{coordinate:.8f}" for coordinate in normalized.ravel())
                )
        target = (
            self.directory / "segmentation" / "labels" / split / f"{image.stem}.txt"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(labels) + "\n")

    def finish(self, *, split: Split) -> None:
        """
        Publish the COCO index and release the accumulated annotations.
        """
        target = self.directory / "coco" / "annotations"
        target.mkdir(parents=True, exist_ok=True)
        payload = {
            "images": self.images,
            "annotations": self.annotations,
            "categories": [
                {"id": index, "name": label, "supercategory": "tabletop"}
                for index, label in enumerate(self.classes, start=1)
            ],
        }
        (target / f"instances_{split}.json").write_text(json.dumps(payload))
        self.images.clear()
        self.annotations.clear()
