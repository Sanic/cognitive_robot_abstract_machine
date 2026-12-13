"""
Draw poses already annotated on the frame's hypotheses.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.object_pose_visualizer import (
    visualize_object_poses,
)
from robokudo.statechart.nodes import AnnotatorNode

if TYPE_CHECKING:
    from robokudo.cas import CAS

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class ObjectPoseVisualizer(AnnotatorNode):
    """
    Draw poses already annotated on the frame's hypotheses.
    """

    def annotate(self, *, cas: CAS) -> bool:
        return visualize_object_poses(
            cas=cas,
            output=self.get_annotator_output_struct(),
        )
