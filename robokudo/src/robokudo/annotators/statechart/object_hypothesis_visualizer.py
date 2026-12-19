"""
Show perceived object hypotheses and their geometry.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.object_hypothesis_visualizer import ObjectHypothesisDrawing
from robokudo.statechart.nodes import AnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class ObjectHypothesisVisualizer(ObjectHypothesisDrawing, AnnotatorNode):
    """
    Show perceived object hypotheses and their geometry.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        return self.draw_object_hypotheses(cas=cas, output=visualization_output)
