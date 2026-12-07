"""
Integrity checks for the images and labels supplied to YOLO.
"""

from __future__ import annotations

# %% Imports
import json
from pathlib import Path

import numpy as np
import pytest
from experiments.synthetic_perception.dataset import DatasetWriter
from experiments.synthetic_perception.exceptions import DatasetGenerationError
from experiments.synthetic_perception.tabletop import (
    SampledScene,
    Split,
    TabletopConfiguration,
    YcbObject,
)
from experiments.synthetic_perception.validation import DatasetValidator
from physics_simulators.filament_capture import FilamentFrame
from PIL import Image

# %% Dataset fixtures


@pytest.fixture
def labeled_dataset(tmp_path: Path) -> Path:
    """
    Write one independent sample for each split without a graphics context.
    """
    resolution = 16
    writer = DatasetWriter(
        output=tmp_path,
        configuration=TabletopConfiguration(
            assets=tmp_path, resolution=resolution, height=resolution
        ),
    )
    records = []
    geometry = np.full((resolution, resolution), -1, dtype=np.int32)
    for category in range(len(YcbObject)):
        geometry[2:6, category * 4 : category * 4 + 3] = category
    for index, split in enumerate(Split):
        for folder in ("images", "labels", "masks", "depth"):
            (tmp_path / folder / split).mkdir(parents=True)
        frame = FilamentFrame(
            color=np.full((resolution, resolution, 3), 30 * index, dtype=np.uint8),
            depth=np.full((resolution, resolution), 0.6, dtype=np.float32),
            geometry=geometry,
            intrinsics=np.eye(3),
            world_from_camera=np.eye(4),
        )
        records.append(
            writer._write_sample(
                sample=SampledScene(
                    frame=frame, state=[float(index)], table_color=[0.6, 0.6, 0.6, 1.0]
                ),
                split=split,
                index=0,
                categories=dict(enumerate(range(len(YcbObject)))),
            )
        )
    writer._write_indexes(records=records)
    return tmp_path


# %% Integrity checks


def test_reports_instance_counts_by_split(labeled_dataset: Path) -> None:
    """
    Count only annotations present in each validated split.
    """
    result = DatasetValidator(dataset=labeled_dataset).validate()

    assert result.images == dict.fromkeys(Split, 1)
    assert result.instances == dict.fromkeys(Split, len(YcbObject))


def test_rejects_split_with_a_reused_simulated_scene(labeled_dataset: Path) -> None:
    """
    A second image of a training scene cannot enter the holdout.
    """
    manifest = labeled_dataset / "manifest.json"
    payload = json.loads(manifest.read_text())
    payload["records"][-1]["qpos"] = payload["records"][0]["qpos"]
    manifest.write_text(json.dumps(payload))

    with pytest.raises(DatasetGenerationError):
        DatasetValidator(dataset=labeled_dataset).validate()


def test_rejects_a_label_that_disagrees_with_its_mask(labeled_dataset: Path) -> None:
    """
    Check that the ground truth consumed by YOLO matches the pixel mask.
    """
    label = labeled_dataset / "labels" / Split.TEST / "00000.txt"
    text = label.read_text()
    label.write_text(text.replace("0.09375000", "0.12500000"))

    with pytest.raises(DatasetGenerationError):
        DatasetValidator(dataset=labeled_dataset).validate()


def test_counts_no_instances_in_a_background_image(labeled_dataset: Path) -> None:
    """
    Accept whitespace-only legacy labels when the training mask has no targets.
    """
    manifest = labeled_dataset / "manifest.json"
    payload = json.loads(manifest.read_text())
    record = next(
        record for record in payload["records"] if record["split"] == Split.TRAIN
    )
    record["boxes"] = []
    manifest.write_text(json.dumps(payload))
    mask = labeled_dataset / record["mask"]
    with Image.open(mask) as existing_mask:
        background = Image.new(existing_mask.mode, existing_mask.size)
    background.save(mask)
    label = labeled_dataset / "labels" / Split.TRAIN / "00000.txt"
    label.write_text("\n")

    assert (
        DatasetValidator(dataset=labeled_dataset).validate().instances[Split.TRAIN] == 0
    )
