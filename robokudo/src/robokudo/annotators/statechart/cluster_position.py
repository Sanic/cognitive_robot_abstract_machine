"""
Find and visualize the centroids of the CAS hypotheses.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.cluster_position import ClusterCentroidEstimation
from robokudo.statechart.nodes import AnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class ClusterPositionAnnotator(ClusterCentroidEstimation, AnnotatorNode):
    """
    Find and visualize the centroids of the CAS hypotheses.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        return self.estimate_centroids(cas=cas, output=visualization_output)
