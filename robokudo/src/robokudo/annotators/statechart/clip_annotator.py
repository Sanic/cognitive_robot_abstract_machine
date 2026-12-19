"""
Classify image regions using CLIP's visual and text embeddings.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from robokudo.annotators.clip_annotator import CLIPDescriptor, CLIPImageClassifier
from robokudo.annotators.statechart.zero_shot_classification_annotator import (
    ZeroShotClassificationAnnotator,
)

# %% Native zero-shot classification


@dataclass(eq=False, repr=False, kw_only=True)
class CLIPAnnotator(CLIPImageClassifier, ZeroShotClassificationAnnotator):
    """
    Classify the CAS image or its object regions against a CLIP vocabulary.
    """

    descriptor: CLIPDescriptor = field(default_factory=CLIPDescriptor, repr=False)
    """
    CLIP model and vocabulary settings.
    """
