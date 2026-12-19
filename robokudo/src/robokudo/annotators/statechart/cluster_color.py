"""
Record dominant colors and render the per-object color distribution.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.cluster_color import ClusterColorAnalysis
from robokudo.statechart.nodes import AnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class ClusterColorAnnotator(ClusterColorAnalysis, AnnotatorNode):
    """
    Record dominant colors and render the per-object color distribution.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        return self.annotate_cluster_colors(cas=cas, output=visualization_output)
