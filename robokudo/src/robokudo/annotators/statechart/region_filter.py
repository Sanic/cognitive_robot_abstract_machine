"""
Restrict the frame cloud to regions selected from the world.
"""

from __future__ import annotations

# %% Imports

import logging
from contextlib import suppress
from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.exceptions import RequestedRegionMissing
from robokudo.annotators.region_filter import RegionCloudFilter, RegionFilterParameters
from robokudo.statechart.nodes import ThreadedAnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class RegionFilter(ThreadedAnnotatorNode):
    """
    Restrict the frame cloud to regions selected from the world.
    """

    parameters: RegionFilterParameters = field(
        default_factory=RegionFilterParameters.from_defaults
    )
    """
    Effective settings for this annotator.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        with suppress(RequestedRegionMissing):
            return RegionCloudFilter(
                parameters=self.parameters, world=self.context.world
            ).annotate(
                cas=cas,
                output=visualization_output,
            )
        logging.getLogger(__name__).warning(
            "The query's region is absent from the world."
        )
        return False
