"""
Cross-check COCO instance encodings and BOP RGB-D annotations.
"""

from __future__ import annotations

import json

# %% Imports
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from experiments.synthetic_perception.coco import InstanceExport
from experiments.synthetic_perception.exceptions import DatasetGenerationError
from experiments.synthetic_perception.tabletop import Split
from PIL import Image

# %% Export validation


@dataclass(kw_only=True)
class ExportValidator:
    """
    Verify all exported visible masks, calibration, poses and model references.
    """

    dataset: Path
    """
    Experiment containing the synchronized export layouts.
    """

    def validate(self) -> None:
        """
        Check that both exchange formats agree with the source instance raster.
        """
        model_info = json.loads(
            (self.dataset / "bop" / "models" / "models_info.json").read_text()
        )
        registry = json.loads((self.dataset / "object_registry.json").read_text())
        for split in Split:
            self._validate_split(split=split, model_info=model_info, registry=registry)

    def _validate_split(
        self, *, split: Split, model_info: dict, registry: dict
    ) -> None:
        """
        Validate scene formats before exposing them to external loaders.
        """
        coco_path = self.dataset / "coco" / "annotations" / f"instances_{split}.json"
        coco = json.loads(coco_path.read_text())
        coco_entries: dict[int, list[dict]] = {}
        for annotation in coco["annotations"]:
            coco_entries.setdefault(annotation["image_id"], []).append(annotation)
        scene = (
            self.dataset
            / "bop"
            / ("train_pbr" if split is Split.TRAIN else split)
            / "000001"
        )
        cameras = json.loads((scene / "scene_camera.json").read_text())
        poses = json.loads((scene / "scene_gt.json").read_text())
        visibility = json.loads((scene / "scene_gt_info.json").read_text())
        for number, image in enumerate(coco["images"]):
            frame = str(number)
            instance_path = (
                self.dataset
                / "masks"
                / split
                / (Path(image["file_name"]).stem + ".png")
            )
            with Image.open(instance_path) as source:
                instance_mask = np.asarray(source)
            self._validate_coco(
                annotations=coco_entries.get(image["id"], []),
                mask=instance_mask,
                filename=image["file_name"],
            )
            camera = cameras[frame]
            intrinsics = np.asarray(camera["cam_K"]).reshape(3, 3)
            if (
                np.any(np.diag(intrinsics) <= 0)
                or not np.isfinite(intrinsics).all()
                or camera["depth_scale"] <= 0
            ):
                raise DatasetGenerationError(
                    problem=f"Invalid BOP camera for {split}/{frame}"
                )
            for index, (pose, stats) in enumerate(
                zip(poses[frame], visibility[frame], strict=True)
            ):
                model_number = str(pose["obj_id"])
                if (
                    model_number not in model_info
                    or split not in registry[model_number]["splits"]
                ):
                    raise DatasetGenerationError(
                        problem=f"Invalid BOP model {model_number} referenced by {split}/{frame}"
                    )
                rotation = np.asarray(pose["cam_R_m2c"]).reshape(3, 3)
                if not np.allclose(
                    rotation @ rotation.T, np.eye(3), atol=1e-5
                ) or not np.isclose(np.linalg.det(rotation), 1):
                    raise DatasetGenerationError(
                        problem=f"Invalid BOP pose rotation for {split}/{frame}"
                    )
                basename = f"{number:06d}_{index:06d}.png"
                with (
                    Image.open(scene / "mask" / basename) as full_file,
                    Image.open(scene / "mask_visib" / basename) as visible_file,
                ):
                    full = np.asarray(full_file) > 0
                    visible = np.asarray(visible_file) > 0
                expected = instance_mask == registry[model_number]["category"] + 1
                if not np.array_equal(expected, visible) or np.any(visible & ~full):
                    raise DatasetGenerationError(
                        problem=f"Registered BOP mask mismatch: {split}/{basename}"
                    )
                if (int(full.sum()), int(visible.sum())) != (
                    stats["px_count_all"],
                    stats["px_count_visib"],
                ):
                    raise DatasetGenerationError(
                        problem=f"Incorrect BOP visibility statistics for {split}/{basename}"
                    )

    def _validate_coco(
        self, *, annotations: list[dict], mask: np.ndarray, filename: str
    ) -> None:
        """
        Decode run lengths in column-major order and compare every annotated category.
        """
        categories = set(np.unique(mask)) - {0}
        if categories != {entry["category_id"] for entry in annotations}:
            raise DatasetGenerationError(
                problem=f"Missing COCO instance for {filename}"
            )
        for annotation in annotations:
            decoded = InstanceExport.decode_mask(
                segmentation=annotation["segmentation"]
            )
            expected = mask == annotation["category_id"]
            if (
                not np.array_equal(expected, decoded)
                or expected.sum() != annotation["area"]
            ):
                raise DatasetGenerationError(
                    problem=f"COCO mask or area mismatch for {filename}"
                )
