"""
Extract object hypotheses using color thresholds and depth.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.image_cluster_extractor import ImageColorSegmentation
from robokudo.statechart.nodes import AnnotatorNode

if TYPE_CHECKING:
    from robokudo.cas import CAS

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class ImageClusterExtractor(ImageColorSegmentation, AnnotatorNode):
    """
    Extract object hypotheses using color thresholds and depth.
    """

    def annotate(self, *, cas: CAS) -> bool:
        return self.extract_image_clusters(cas=cas)
