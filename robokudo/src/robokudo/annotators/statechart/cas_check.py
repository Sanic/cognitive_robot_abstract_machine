"""
Evaluate CAS preconditions in a perception statechart.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.cas_check import any_of_type_present, check_cas
from krrood.patterns.called_positionally import called_positionally

from robokudo.statechart.nodes import AnnotatorNode
from robokudo.types.scene import ObjectHypothesis

if TYPE_CHECKING:
    from collections.abc import Callable

    from robokudo.cas import CAS

# %% CAS conditions


@dataclass(eq=False, repr=False, kw_only=True)
class CASCheckFunction(AnnotatorNode):
    """
    Succeed if the supplied predicate holds for the active CAS.
    """

    function: Callable[[CAS], bool]
    """
    Condition evaluated against the current frame.
    """

    raise_with_str: str = ""
    """
    Error message used when a failed check should raise.
    """

    def annotate(self, *, cas: CAS) -> bool:
        return check_cas(
            cas=cas, predicate=self.function, failure_message=self.raise_with_str
        )


@dataclass(eq=False, repr=False, kw_only=True)
class CASCheckAnnotationTypeExists(CASCheckFunction):
    """
    Succeed when the CAS contains an annotation of the expected type.
    """

    annotation_type: type
    """
    Annotation type whose presence satisfies the condition.
    """

    function: Callable[[CAS], bool] = field(init=False, repr=False)
    """
    Predicate configured for the requested annotation type.
    """

    def __post_init__(self) -> None:
        """
        Bind the type check before :meth:`AnnotatorNode.__post_init__`.
        """
        self.function = self._annotation_type_exists
        super().__post_init__()

    @called_positionally
    def _annotation_type_exists(self, cas: CAS) -> bool:
        """
        Check the frame for the configured annotation type.
        """
        return any_of_type_present(self.annotation_type, cas)


@dataclass(eq=False, repr=False, kw_only=True)
class CASCheckObjectHypothesisExists(CASCheckAnnotationTypeExists):
    """
    Succeed if at least one object hypothesis was found.
    """

    annotation_type: type = field(default=ObjectHypothesis, init=False)
    """
    The object hypothesis type checked in each frame.
    """
