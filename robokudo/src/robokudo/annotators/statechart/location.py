"""
Determine which world regions contain the perceived objects.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field


from typing_extensions import TYPE_CHECKING

from robokudo.annotators.location import RegionLocationEstimation, LocationParameters
from robokudo.statechart.nodes import ThreadedAnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class LocationAnnotator(ThreadedAnnotatorNode):
    """
    Determine which world regions contain the perceived objects.
    """

    parameters: LocationParameters = field(
        default_factory=LocationParameters.from_defaults
    )
    """
    Effective settings for this annotator.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        return RegionLocationEstimation(
            parameters=self.parameters, world=self.context.world
        ).annotate(
            cas=cas,
        )
