"""
Verify the point prompt returns a box in source-image coordinates.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass
from pathlib import Path

import numpy
import pytest
import torch
from PIL import Image
from ultralytics.engine.results import Results

from cognitive_robot_abstract_machine.dataset_management.models import BoundingBox
from experiments.synthetic_perception.click_box import ClickBox


# %% Prompted geometry
@dataclass(kw_only=True)
class PromptedSegment:
    """
    Supply one proposed region from a predictable decoder output.
    """

    pixels: numpy.ndarray
    """
    Original image used to scale the predicted box.
    """

    box: BoundingBox
    """
    Region returned by the mock decoder.
    """

    def __call__(self, *, points: list[list[int]], labels: list[int]) -> list[Results]:
        return [
            Results(
                orig_img=self.pixels,
                path="frame.png",
                names={0: "region"},
                boxes=torch.tensor(
                    [
                        [
                            self.box.left,
                            self.box.top,
                            self.box.left + self.box.width,
                            self.box.top + self.box.height,
                            1,
                            0,
                        ]
                    ]
                ),
            )
        ]


def test_click_box_uses_region_containing_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Propose the known region for a point inside it and reject an unrelated region.
    """
    image = tmp_path / "frame.png"
    Image.new("RGB", (20, 10)).save(image)
    bounds = BoundingBox(left=2, top=3, width=8, height=6)
    assistant = ClickBox(weights=tmp_path / "weights.pt")
    region = PromptedSegment(
        pixels=numpy.zeros((10, 20, 3), dtype=numpy.uint8), box=bounds
    )
    monkeypatch.setattr(assistant, "predictor", region)
    assistant.encoded_image = image

    assert assistant.propose(image=image, x=5, y=5) == bounds
    assert assistant.propose(image=image, x=12, y=5) is None
