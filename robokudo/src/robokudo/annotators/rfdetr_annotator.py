"""RF-DETR object detection and instance segmentation for RoboKudo.

Install the optional ``rfdetr`` extra before setting up the annotator.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, field
from enum import StrEnum
from importlib import import_module
from pathlib import Path

import cv2
import numpy as np
from py_trees.common import Status
from typing_extensions import TYPE_CHECKING, Any, Callable

from robokudo.annotators.core import ThreadedAnnotator
from robokudo.annotators.object_detection import (
    DetectionParameters,
    ObjectDetection,
    ObjectDetector,
)
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
from robokudo.types.annotation import Classification
from robokudo.types.cv import Rect
from robokudo.utils.decorators import timer_decorator

if TYPE_CHECKING:
    import numpy.typing as npt
    from rfdetr import RFDETR


# %% Model selection
class PredictionField(StrEnum):
    """Per-object metadata supplied alongside RF-DETR boxes."""

    CLASS_NAME = "class_name"


@dataclass(kw_only=True)
class RFDETRParameters(DetectionParameters):
    """Select a pretrained detector, instance segmenter or locally trained checkpoint."""

    model: Callable[[], RFDETR] | Path | None = None
    """Model constructor or checkpoint to load during setup. Defaults to pretrained RF-DETR Nano."""

    threshold: float = 0.5
    """Minimum confidence for reporting an instance."""


@dataclass(kw_only=True)
class RFDETRDescriptor(AnnotatorDescriptor[RFDETRParameters]):
    """Configuration shared between the two execution modes."""

    parameters: RFDETRParameters = field(default_factory=RFDETRParameters.from_defaults)
    """Detection settings initialized from application defaults."""


# %% Inference
@dataclass(kw_only=True, eq=False)
class RFDETRDetectionModel(ObjectDetector):
    """Convert RF-DETR predictions into detections in the camera image.
    Each prediction carries its label because category ids may be sparse.
    """

    descriptor: RFDETRDescriptor = field(default_factory=RFDETRDescriptor, repr=False)
    """Model selection and settings for processing predictions."""

    model: RFDETR = field(init=False, repr=False)
    """Loaded model reused across CAS instances."""

    def prepare_model(self) -> None:
        """Load the selected weights once during annotator setup."""
        selection = self.descriptor.parameters.model
        if callable(selection):
            self.model = selection()
            return
        library = import_module("rfdetr")
        self.model = (
            library.RFDETRNano()
            if selection is None
            else library.RFDETR.from_checkpoint(path=selection)
        )

    def _detect(
        self, *, detection_image: npt.NDArray[np.uint8]
    ) -> list[ObjectDetection]:
        predictions = self.model.predict(
            images=cv2.cvtColor(detection_image, cv2.COLOR_BGR2RGB),
            threshold=self.descriptor.parameters.threshold,
        )
        height, width = detection_image.shape[:2]
        detections = []
        for index, box in enumerate(predictions.xyxy):
            left, top, right, bottom = np.clip(box, 0, [width, height, width, height])
            region = Rect.from_corner_points(x1=left, y1=top, x2=right, y2=bottom)
            if region.width <= 0 or region.height <= 0:
                continue
            detections.append(
                ObjectDetection(
                    bounding_box=region,
                    classification=Classification(
                        source=type(self).__name__,
                        classname=str(
                            predictions.data[PredictionField.CLASS_NAME][index]
                        ),
                        class_id=int(predictions.class_id[index]),
                        confidence=float(predictions.confidence[index]),
                    ),
                    mask=None if predictions.mask is None else predictions.mask[index],
                )
            )
        return detections


# %% Behavior-tree lifecycle


@dataclass(kw_only=True, eq=False)
class RFDETRAnnotator(RFDETRDetectionModel, ThreadedAnnotator[RFDETRDescriptor]):
    """Run the RFDETRDetectionModel on the image in the behavior tree's CAS."""

    def setup(self, **kwargs: Any) -> bool:
        """Load models at :meth:`ThreadedAnnotator.setup`."""
        self.prepare_model()
        return super().setup(**kwargs)

    @timer_decorator
    def compute(self) -> Status:
        """Record detections in the CAS at :meth:`ThreadedAnnotator.compute`."""
        return (
            Status.SUCCESS
            if self.annotate_detections(
                output=self.get_annotator_output_struct(), cas=self.get_cas()
            )
            else Status.FAILURE
        )
