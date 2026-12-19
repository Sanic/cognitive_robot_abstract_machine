"""
Calculate hue and saturation histograms for object regions.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.cluster_color_histogram import ClusterColorHistograms
from robokudo.statechart.nodes import ThreadedAnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class ClusterColorHistogramAnnotator(ClusterColorHistograms, ThreadedAnnotatorNode):
    """
    Calculate hue and saturation histograms for object regions.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        return self.annotate_color_histograms(cas=cas, output=visualization_output)
