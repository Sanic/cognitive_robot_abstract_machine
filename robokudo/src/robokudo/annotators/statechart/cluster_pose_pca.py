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
    from robokudo.cas import CAS

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class ClusterPosePCAAnnotator(ThreadedAnnotatorNode):
    """
    Estimate each cluster pose from its principal axes.
    """

    def annotate(self, *, cas: CAS) -> bool:
        return annotate_principal_axes(
            cas=cas,
            output=self.get_annotator_output_struct(),
            annotation_source=type(self).__name__,
        )
