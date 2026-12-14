"""
Track detections across camera frames using ByteTrack.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.byte_track_annotator import ByteTrackTracking
from robokudo.statechart.nodes import AnnotatorNode

if TYPE_CHECKING:
    from robokudo.cas import CAS

# %% Native tracking


@dataclass(eq=False, repr=False, kw_only=True)
class ByteTrackAnnotator(ByteTrackTracking, AnnotatorNode):
    """
    Update and display tracks for the active frame on the tick thread.
    """

    def annotate(self, *, cas: CAS) -> bool:
        return self.process_frame(cas=cas)
