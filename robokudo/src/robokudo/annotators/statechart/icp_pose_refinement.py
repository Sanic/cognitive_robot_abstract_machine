"""
Refine object poses by aligning model points to the observation.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass


from robokudo.annotators.icp_pose_refinement import ICPPoseRefinement
from robokudo.annotators.statechart.model import ModelAnnotatorNode

# %% Native pose annotation


@dataclass(eq=False, repr=False, kw_only=True)
class ICPPoseRefinementAnnotator(ICPPoseRefinement, ModelAnnotatorNode):
    """
    Refine object poses by aligning model points to the observation.
    """
