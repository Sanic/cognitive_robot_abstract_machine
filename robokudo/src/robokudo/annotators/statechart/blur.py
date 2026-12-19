"""
Measure image sharpness and show it on the color image.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.blur import (
    BlurParameters,
    annotate_image_blur,
    measure_image_sharpness,
)
from robokudo.statechart.nodes import AnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class BlurAnnotator(AnnotatorNode):
    """
    Measure image sharpness and show it on the color image.
    """

    parameters: BlurParameters = field(default_factory=BlurParameters.from_defaults)
    """
    Effective settings for this annotator.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        return annotate_image_blur(
            cas=cas,
            output=visualization_output,
            measure_sharpness=measure_image_sharpness,
        )
