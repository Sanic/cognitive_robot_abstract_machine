"""
Detect humans and annotate their keypoints using the configured pose model.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.human_and_pose import HumanPoseModel
from robokudo.annotators.statechart.model import ModelAnnotatorNode

if TYPE_CHECKING:
    from robokudo.cas import CAS

# %% Native model annotator


@dataclass(eq=False, repr=False, kw_only=True)
class HumanAndPoseAnnotator(HumanPoseModel, ModelAnnotatorNode):
    """
    Detect humans and annotate their keypoints using the configured pose model.
    """

    def annotate(self, *, cas: CAS) -> bool:
        return self.annotate_human_poses(cas=cas)
