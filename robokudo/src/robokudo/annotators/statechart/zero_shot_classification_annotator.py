"""
Classify CAS images and object regions against a configurable vocabulary.
"""

from __future__ import annotations

# %% Imports

from abc import ABC
from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.statechart.model import ModelAnnotatorNode
from robokudo.annotators.zero_shot_classification_annotator import (
    ZeroShotClassification,
    ZeroShotClassificationDescriptor,
)

if TYPE_CHECKING:
    from robokudo.cas import CAS

# %% Native classifier contract


@dataclass(eq=False, repr=False, kw_only=True)
class ZeroShotClassificationAnnotator(ZeroShotClassification, ModelAnnotatorNode, ABC):
    """
    Classify the CAS image or its object regions with the configured model.
    """

    descriptor: ZeroShotClassificationDescriptor = field(
        default_factory=ZeroShotClassificationDescriptor, repr=False
    )
    """
    Vocabulary and selection of the image or hypothesis analysis scope.
    """

    def annotate(self, *, cas: CAS) -> bool:
        return self.classify_image_content(cas=cas)
