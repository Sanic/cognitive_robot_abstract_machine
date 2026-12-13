"""
Estimate and track object mesh poses across camera frames.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass
from robokudo.annotators.foundation_pose import FoundationPoseInference
from robokudo.annotators.statechart.model import ModelAnnotatorNode

# %% Native pose annotation


@dataclass(eq=False, repr=False, kw_only=True)
class FoundationPoseAnnotator(FoundationPoseInference, ModelAnnotatorNode):
    """
    Estimate and track object mesh poses across camera frames.
    """
