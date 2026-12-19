"""
Record cluster dimensions and display oriented bounding boxes.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.size_bounding_box import (
    annotate_cluster_size,
)
from robokudo.statechart.nodes import ThreadedAnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class SizeBoundingBoxAnnotator(ThreadedAnnotatorNode):
    """
    Record cluster dimensions and display oriented bounding boxes.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        return annotate_cluster_size(
            cas=cas,
            output=visualization_output,
        )
