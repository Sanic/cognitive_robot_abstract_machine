"""
Use a trained RoboKudo YOLO checkpoint to propose dataset annotations.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, field
from pathlib import Path

import cv2
from robokudo.annotators.yolo_annotator import YoloAnnotator

from cognitive_robot_abstract_machine.dataset_management.annotation import (
    AnnotationBackend,
)
from cognitive_robot_abstract_machine.dataset_management.models import (
    BoundingBox,
    ObjectInstance,
)


# %% Proposal backend
@dataclass(kw_only=True)
class YoloProposalBackend(AnnotationBackend):
    """
    Run the same detector as RoboKudo while preserving proposal confidence.
    """

    checkpoint: Path
    """
    Trained Ultralytics weights, with a matching class vocabulary.
    """

    resolution: int = 416
    """
    Input size used by the loaded detector.
    """

    confidence: float = 0.25
    """
    Lowest score retained in the annotation proposal.
    """

    annotator: YoloAnnotator = field(init=False)
    """
    Initialized inference adapter shared across images.
    """

    def __post_init__(self) -> None:
        """
        Initialize a CPU predictor once for the supplied checkpoint.
        """
        descriptor = YoloAnnotator.Descriptor()
        descriptor.parameters.models_directory = self.checkpoint.parent
        descriptor.parameters.pretrained_model = self.checkpoint.name
        descriptor.parameters.inference_resolution = self.resolution
        descriptor.parameters.inference_device = "cpu"
        descriptor.parameters.threshold = self.confidence
        self.annotator = YoloAnnotator(descriptor=descriptor)
        self.annotator.setup()

    def predict(
        self, *, image: Path, classes: tuple[str, ...]
    ) -> tuple[ObjectInstance, ...]:
        proposals = []
        for detection in self.annotator.detect_image(
            detection_image=cv2.imread(str(image))
        ):
            left, top, right, bottom = detection.bounding_box.get_corner_points()
            classification = detection.classification
            if classification.classname in classes:
                proposals.append(
                    ObjectInstance(
                        category=classification.classname,
                        box=BoundingBox(
                            left=left, top=top, width=right - left, height=bottom - top
                        ),
                        confidence=classification.confidence,
                    )
                )
        return tuple(proposals)
