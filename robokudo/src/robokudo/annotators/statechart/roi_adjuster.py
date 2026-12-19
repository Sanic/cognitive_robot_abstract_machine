"""
Expand or contract object image regions and their masks.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.roi_adjuster import (
    ROIAdjusterParameters,
    adjust_hypothesis_regions,
)
from robokudo.statechart.nodes import AnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class ROIAdjusterAnnotator(AnnotatorNode):
    """
    Expand or contract object image regions and their masks.
    """

    parameters: ROIAdjusterParameters = field(
        default_factory=ROIAdjusterParameters.from_defaults
    )
    """
    Effective settings for this annotator.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        return adjust_hypothesis_regions(
            cas=cas,
            parameters=self.parameters,
        )
