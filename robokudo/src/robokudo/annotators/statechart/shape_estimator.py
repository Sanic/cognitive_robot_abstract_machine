"""
Fit geometric shapes to the frame's object hypotheses.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from robokudo.annotators.shape_estimator import ObjectShapeEstimation
from robokudo.annotators.statechart.frame_processing import ThreadedFrameProcessingNode

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class ShapeEstimatorAnnotator(ObjectShapeEstimation, ThreadedFrameProcessingNode):
    """
    Fit geometric shapes to the frame's object hypotheses.
    """
