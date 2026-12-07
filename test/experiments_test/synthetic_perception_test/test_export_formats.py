"""
Portable annotation contracts for rectangular perception images.
"""

from __future__ import annotations

# %% Imports
import json
from pathlib import Path

import numpy as np
from experiments.synthetic_perception.coco import InstanceExport
from experiments.synthetic_perception.dataset import DetectionBox
from experiments.synthetic_perception.export_validation import ExportValidator
from experiments.synthetic_perception.tabletop import Split

# %% Non-square images


def test_yolo_normalizes_the_two_image_axes_independently() -> None:
    """
    The normalized height is based on the number of image rows.
    """
    box = DetectionBox(category=2, left=160, top=120, right=480, bottom=360)

    assert box.yolo_label(resolution=640, image_height=480) == (
        "2 0.50000000 0.50000000 0.50000000 0.50000000"
    )


def test_coco_retains_disconnected_visible_pixels(tmp_path: Path) -> None:
    """
    The two sides of an occluded object survive COCO encoding exactly.
    """
    mask = np.array([[0, 0, 1, 0, 1], [1, 0, 0, 0, 1]], dtype=np.uint8)
    export = InstanceExport(directory=tmp_path, width=5, height=2, classes=["visible"])
    export.record(
        image=Path("images/test/split.png"), instance_mask=mask, split=Split.TEST
    )
    export.finish(split=Split.TEST)
    payload = json.loads(
        (tmp_path / "coco" / "annotations" / "instances_test.json").read_text()
    )

    ExportValidator(dataset=tmp_path)._validate_coco(
        annotations=payload["annotations"], mask=mask, filename="split.png"
    )
    assert payload["annotations"][0]["area"] == int(np.count_nonzero(mask))
