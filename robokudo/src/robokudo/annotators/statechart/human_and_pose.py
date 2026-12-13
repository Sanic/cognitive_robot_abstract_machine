"""
Detect humans and annotate their keypoints using the configured pose model.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from robokudo.annotators.human_and_pose import HumanPoseModel
from robokudo.annotators.statechart.model import ModelAnnotatorNode

# %% Native model annotator


@dataclass(eq=False, repr=False, kw_only=True)
class HumanAndPoseAnnotator(HumanPoseModel, ModelAnnotatorNode):
    """
    Detect humans and annotate their keypoints using the configured pose model.
    """
