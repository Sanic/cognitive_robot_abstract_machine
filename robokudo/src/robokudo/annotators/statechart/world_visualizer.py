"""
Draw predefined objects and semantic region bounds in camera coordinates.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field


from typing_extensions import TYPE_CHECKING

from robokudo.annotators.world_visualizer import (
    WorldBoundsVisualization,
    WorldVisualizerParameters,
)
from robokudo.statechart.nodes import ThreadedAnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class WorldVisualizer(ThreadedAnnotatorNode):
    """
    Draw predefined objects and semantic region bounds in camera coordinates.
    """

    parameters: WorldVisualizerParameters = field(
        default_factory=WorldVisualizerParameters.from_defaults
    )
    """
    Effective settings for this annotator.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        return WorldBoundsVisualization(
            parameters=self.parameters, world=self.context.world
        ).annotate(
            cas=cas,
            output=visualization_output,
        )
