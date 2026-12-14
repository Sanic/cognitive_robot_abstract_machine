"""
Fit geometric shapes to the frame's object hypotheses.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.shape_estimator import ObjectShapeEstimation
from robokudo.statechart.nodes import ThreadedAnnotatorNode

if TYPE_CHECKING:
    from robokudo.cas import CAS

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class ShapeEstimatorAnnotator(ObjectShapeEstimation, ThreadedAnnotatorNode):
    """
    Fit geometric shapes to the frame's object hypotheses.
    """

    def annotate(self, *, cas: CAS) -> bool:
        return self.process_frame(cas=cas)
