"""
Show perceived object hypotheses and their geometry.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from robokudo.annotators.object_hypothesis_visualizer import ObjectHypothesisDrawing
from robokudo.annotators.statechart.frame_processing import FrameProcessingNode

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class ObjectHypothesisVisualizer(ObjectHypothesisDrawing, FrameProcessingNode):
    """
    Show perceived object hypotheses and their geometry.
    """
