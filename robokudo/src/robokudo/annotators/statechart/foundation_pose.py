"""
Estimate and track object mesh poses across camera frames.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.foundation_pose import FoundationPoseInference
from robokudo.annotators.statechart.model import ModelAnnotatorNode

if TYPE_CHECKING:
    from robokudo.cas import CAS

# %% Native pose annotation


@dataclass(eq=False, repr=False, kw_only=True)
class FoundationPoseAnnotator(FoundationPoseInference, ModelAnnotatorNode):
    """
    Estimate and track object mesh poses across camera frames.
    """

    def annotate(self, *, cas: CAS) -> bool:
        return self.estimate_object_poses(cas=cas)
