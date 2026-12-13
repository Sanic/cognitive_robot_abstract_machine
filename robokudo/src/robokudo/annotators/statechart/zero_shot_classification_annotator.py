"""
Classify the active frame against a configurable vocabulary.
"""

from __future__ import annotations

# %% Imports

from abc import ABC
from dataclasses import dataclass, field

from robokudo.annotators.statechart.model import ModelAnnotatorNode
from robokudo.annotators.zero_shot_classification_annotator import (
    ZeroShotClassification,
    ZeroShotClassificationDescriptor,
)

# %% Native classifier contract


@dataclass(eq=False, repr=False, kw_only=True)
class ZeroShotClassificationAnnotator(ZeroShotClassification, ModelAnnotatorNode, ABC):
    """
    Apply an injected zero-shot model to the active perception frame.
    """

    descriptor: ZeroShotClassificationDescriptor = field(
        default_factory=ZeroShotClassificationDescriptor, repr=False
    )
    """
    Vocabulary and selection of the image or hypothesis analysis scope.
    """
