"""
Detect instances of objects whose geometry and placement are known.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from robokudo.annotators.static_object_detector import StaticObjectDetection
from robokudo.annotators.statechart.frame_processing import ThreadedFrameProcessingNode

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class StaticObjectDetectorAnnotator(StaticObjectDetection, ThreadedFrameProcessingNode):
    """
    Detect instances of objects whose geometry and placement are known.
    """
