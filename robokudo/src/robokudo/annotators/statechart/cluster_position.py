"""
Find and visualize the centroids of the frame's hypotheses.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.cluster_position import ClusterCentroidEstimation
from robokudo.statechart.nodes import AnnotatorNode

if TYPE_CHECKING:
    from robokudo.cas import CAS

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class ClusterPositionAnnotator(ClusterCentroidEstimation, AnnotatorNode):
    """
    Find and visualize the centroids of the frame's hypotheses.
    """

    def annotate(self, *, cas: CAS) -> bool:
        return self.process_frame(cas=cas)
