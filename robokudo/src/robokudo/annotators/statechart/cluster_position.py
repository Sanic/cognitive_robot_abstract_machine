"""
Find and visualize the centroids of the frame's hypotheses.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from robokudo.annotators.cluster_position import ClusterCentroidEstimation
from robokudo.annotators.statechart.frame_processing import FrameProcessingNode

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class ClusterPositionAnnotator(ClusterCentroidEstimation, FrameProcessingNode):
    """
    Find and visualize the centroids of the frame's hypotheses.
    """
