"""
Calculate hue and saturation histograms for object regions.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from robokudo.annotators.cluster_color_histogram import ClusterColorHistograms
from robokudo.annotators.statechart.frame_processing import ThreadedFrameProcessingNode

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class ClusterColorHistogramAnnotator(
    ClusterColorHistograms, ThreadedFrameProcessingNode
):
    """
    Calculate hue and saturation histograms for object regions.
    """
