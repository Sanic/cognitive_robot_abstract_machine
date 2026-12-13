"""
Record dominant colors and render the per-object color distribution.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from robokudo.annotators.cluster_color import ClusterColorAnalysis
from robokudo.annotators.statechart.frame_processing import FrameProcessingNode

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class ClusterColorAnnotator(ClusterColorAnalysis, FrameProcessingNode):
    """
    Record dominant colors and render the per-object color distribution.
    """
