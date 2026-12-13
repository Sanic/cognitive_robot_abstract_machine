"""
Track detections across camera frames using ByteTrack.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from robokudo.annotators.byte_track_annotator import ByteTrackTracking
from robokudo.annotators.statechart.frame_processing import FrameProcessingNode

# %% Native tracking


@dataclass(eq=False, repr=False, kw_only=True)
class ByteTrackAnnotator(ByteTrackTracking, FrameProcessingNode):
    """
    Update and display tracks for the active frame on the tick thread.
    """
