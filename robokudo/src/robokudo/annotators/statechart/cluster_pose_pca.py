"""
Estimate each cluster pose from its principal axes.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.cluster_pose_pca import (
    annotate_principal_axes,
)
from robokudo.statechart.nodes import ThreadedAnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class ClusterPosePCAAnnotator(ThreadedAnnotatorNode):
    """
    Estimate each cluster pose from its principal axes.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        return annotate_principal_axes(
            cas=cas,
            output=visualization_output,
            annotation_source=type(self).__name__,
        )
