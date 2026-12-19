"""
Fit geometric shapes to the object hypotheses in the CAS.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.shape_estimator import ObjectShapeEstimation
from robokudo.statechart.nodes import ThreadedAnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class ShapeEstimatorAnnotator(ObjectShapeEstimation, ThreadedAnnotatorNode):
    """
    Fit geometric shapes to the object hypotheses in the CAS.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        return self.fit_shapes(cas=cas, output=visualization_output)
