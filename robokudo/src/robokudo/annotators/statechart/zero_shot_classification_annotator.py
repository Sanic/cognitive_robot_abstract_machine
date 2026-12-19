"""
Classify CAS images and object regions against a configurable vocabulary.
"""

from __future__ import annotations

# %% Imports

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.zero_shot_classification_annotator import (
    ZeroShotClassification,
    ZeroShotClassificationDescriptor,
)
from robokudo.statechart.nodes import ThreadedAnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

# %% Native classifier contract


@dataclass(eq=False, repr=False, kw_only=True)
class ZeroShotClassificationAnnotator(
    ZeroShotClassification, ThreadedAnnotatorNode, ABC
):
    """
    Classify the CAS image or its object regions with the configured model.
    """

    descriptor: ZeroShotClassificationDescriptor = field(
        default_factory=ZeroShotClassificationDescriptor, repr=False
    )
    """
    Vocabulary and selection of the image or hypothesis analysis scope.
    """

    def set_up(self) -> None:
        """
        Prepare the model at :meth:`ThreadedAnnotatorNode.set_up`.
        """
        super().set_up()
        self.prepare_model()

    @abstractmethod
    def prepare_model(self) -> None:
        """
        Load the model resources required to classify images.
        """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        return self.classify_image_content(cas=cas, output=visualization_output)
