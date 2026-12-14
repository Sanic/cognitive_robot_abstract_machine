"""
Detect and classify objects in a camera frame using the configured YOLO model.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.yolo_annotator import YoloDetectionModel
from robokudo.annotators.statechart.model import ModelAnnotatorNode

if TYPE_CHECKING:
    from robokudo.cas import CAS

# %% Native model annotator


@dataclass(eq=False, repr=False, kw_only=True)
class YoloAnnotator(YoloDetectionModel, ModelAnnotatorNode):
    """
    Detect and classify objects in a camera frame using the configured YOLO model.
    """

    def annotate(self, *, cas: CAS) -> bool:
        return self.annotate_detections(cas=cas)
