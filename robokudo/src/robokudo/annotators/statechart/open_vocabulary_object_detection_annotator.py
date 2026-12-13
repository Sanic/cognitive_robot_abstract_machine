"""
Detect text-specified classes and refine their image regions.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from robokudo.annotators.open_vocabulary_object_detection_annotator import (
    OpenVocabularyDetectionModel,
)
from robokudo.annotators.statechart.model import ModelAnnotatorNode

# %% Native model annotator


@dataclass(eq=False, repr=False, kw_only=True)
class OpenVocabularyObjectDetectionAnnotator(
    OpenVocabularyDetectionModel, ModelAnnotatorNode
):
    """
    Detect text-specified classes and refine their image regions.
    """
