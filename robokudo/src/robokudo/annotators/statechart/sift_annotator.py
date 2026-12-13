"""
Record SIFT features and display their reprojected points.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

import cv2
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.sift_annotator import ObjectImageFeatures
from robokudo.statechart.nodes import ThreadedAnnotatorNode

if TYPE_CHECKING:
    from robokudo.cas import CAS

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class SIFTAnnotator(ThreadedAnnotatorNode):
    """
    Record SIFT features and display their reprojected points.
    """

    def annotate(self, *, cas: CAS) -> bool:
        return ObjectImageFeatures(feature_extractor=cv2.SIFT_create()).annotate(
            cas=cas,
            output=self.get_annotator_output_struct(),
        )
