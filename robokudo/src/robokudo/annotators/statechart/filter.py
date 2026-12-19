"""
Keep annotations that satisfy the configured predicate.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.filter import (
    FilterParameters,
    filter_annotations,
)
from robokudo.statechart.nodes import AnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class FilterAnnotator(AnnotatorNode):
    """
    Keep annotations that satisfy the configured predicate.
    """

    parameters: FilterParameters = field(default_factory=FilterParameters.from_defaults)
    """
    Effective settings for this annotator.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        return filter_annotations(
            cas=cas,
            parameters=self.parameters,
        )
