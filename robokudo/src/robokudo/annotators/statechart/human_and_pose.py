"""
Detect humans and annotate their keypoints using the configured pose model.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.human_and_pose import HumanPoseModel
from robokudo.statechart.nodes import ThreadedAnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

# %% Native model annotator


@dataclass(eq=False, repr=False, kw_only=True)
class HumanAndPoseAnnotator(HumanPoseModel, ThreadedAnnotatorNode):
    """
    Detect humans and annotate their keypoints using the configured pose model.
    """

    def set_up(self) -> None:
        """
        Prepare the model at :meth:`ThreadedAnnotatorNode.set_up`.
        """
        super().set_up()
        self.prepare_model()

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        return self.annotate_human_poses(cas=cas, output=visualization_output)
