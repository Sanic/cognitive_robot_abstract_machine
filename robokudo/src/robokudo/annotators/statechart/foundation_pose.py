"""
Estimate and track object mesh poses across camera frames.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.foundation_pose import FoundationPoseInference
from robokudo.statechart.nodes import ThreadedAnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

# %% Native pose annotation


@dataclass(eq=False, repr=False, kw_only=True)
class FoundationPoseAnnotator(FoundationPoseInference, ThreadedAnnotatorNode):
    """
    Estimate and track object mesh poses across camera frames.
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
        return self.estimate_object_poses(cas=cas, output=visualization_output)
