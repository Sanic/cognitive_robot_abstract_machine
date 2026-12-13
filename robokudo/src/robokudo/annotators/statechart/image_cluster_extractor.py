"""
Extract object hypotheses using color thresholds and depth.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from robokudo.annotators.image_cluster_extractor import ImageColorSegmentation
from robokudo.annotators.statechart.frame_processing import FrameProcessingNode

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class ImageClusterExtractor(ImageColorSegmentation, FrameProcessingNode):
    """
    Extract object hypotheses using color thresholds and depth.
    """
