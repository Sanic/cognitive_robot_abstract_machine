"""
Turn a prompt on a source image into an editable visible bounding box.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock

import cv2
import torch
from ultralytics.models.sam import Predictor

from cognitive_robot_abstract_machine.dataset_management.models import BoundingBox


# %% Point prompt inference
@dataclass(kw_only=True)
class ClickBox:
    """
    Reuse the MobileSAM encoder output while clicking the same image.
    """

    weights: Path
    """
    Locally installed MobileSAM checkpoint.
    """

    threads: int = 5
    """
    Number of Torch threads used for CPU inference.
    """

    predictor: Predictor | None = field(init=False, default=None, repr=False)
    """
    Initialized promptable segmentation model.
    """

    encoded_image: Path | None = field(init=False, default=None)
    """
    Immutable observation currently in the encoder cache.
    """

    lock: RLock = field(default_factory=RLock, init=False, repr=False)
    """
    Protect the shared predictor and its single-image cache.
    """

    def propose(self, *, image: Path, x: int, y: int) -> BoundingBox | None:
        """
        Return the bounds of the segment containing the foreground point.
        """
        with self.lock:
            if self.predictor is None:
                torch.set_num_threads(self.threads)
                self.predictor = Predictor(
                    overrides={
                        "model": str(self.weights),
                        "device": "cpu",
                        "verbose": False,
                        "save": False,
                    }
                )
            if image != self.encoded_image:
                pixels = cv2.imread(str(image))
                if pixels is None:
                    return None
                self.predictor.reset_image()
                self.predictor.set_image(pixels)
                self.encoded_image = image
            result = self.predictor(points=[[x, y]], labels=[1])[0]
            if result.boxes is None or not len(result.boxes):
                return None
            left, top, right, bottom = next(iter(result.boxes.xyxy.tolist()))
            if (
                right <= left
                or bottom <= top
                or not (left <= x <= right and top <= y <= bottom)
            ):
                return None
            return BoundingBox(
                left=left, top=top, width=right - left, height=bottom - top
            )
