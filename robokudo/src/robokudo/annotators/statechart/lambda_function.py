"""
Run an analysis engine callback with access to the pipeline's CAS.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.lambda_function import LambdaFunctionParameters
from robokudo.statechart.nodes import AnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

# %% Engine-defined computation


@dataclass(eq=False, repr=False, kw_only=True)
class LambdaFunctionAnnotator(AnnotatorNode):
    """
    Run a callback with this annotator as its first argument.
    """

    parameters: LambdaFunctionParameters = field(
        default_factory=LambdaFunctionParameters.from_defaults
    )
    """
    Callback and arguments supplied by the analysis engine.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        function = self.parameters.function
        if function is not None:
            function(
                self,
                *(self.parameters.function_arguments or ()),
                **(self.parameters.function_keyword_arguments or {}),
            )
        return True
