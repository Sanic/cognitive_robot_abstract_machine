"""
Filter annotator for RoboKudo.

This module provides an annotator for filtering annotations based on custom conditions.
It supports:

* Dynamic filtering through callable functions
* Custom filter arguments
* In-place annotation list modification
* Flexible condition evaluation

The module is used for:

* Annotation filtering
* Data preprocessing
* Result refinement
* Conditional processing
"""

# %% Imports
from __future__ import annotations

from dataclasses import dataclass, field

from py_trees.common import Status
from typing_extensions import Callable

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.core import BaseAnnotator
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
from robokudo.datastructures.annotator_parameters import AnnotatorParameters

if TYPE_CHECKING:
    from robokudo.cas import CAS

# %% Filter parameters


@dataclass(kw_only=True)
class FilterParameters(AnnotatorParameters):
    """Parameter container for filter configuration."""

    function: Callable | None = None
    """Filter function to apply"""

    function_arguments: tuple | None = None
    """Positional arguments for filter function"""

    function_keyword_arguments: dict | None = None
    """Keyword arguments for filter function"""


# %% Filter descriptor


@dataclass(kw_only=True)
class FilterDescriptor(AnnotatorDescriptor[FilterParameters]):
    """Declarative configuration of :class:`FilterAnnotator`."""

    parameters: FilterParameters = field(default_factory=FilterParameters.from_defaults)
    """Effective settings initialized from application and annotator defaults."""


# %% Filter annotator


@dataclass(kw_only=True, eq=False)
class FilterAnnotator(BaseAnnotator[FilterDescriptor]):
    """
    Annotator for applying filter conditions to annotations.

    This annotator applies a provided filter function to the current set of
    annotations, modifying the annotation list in-place based on the filter results.
    """

    def update(self) -> Status:
        """Keep annotations that satisfy the configured predicate."""
        succeeded = filter_annotations(
            cas=self.get_cas(),
            parameters=self.descriptor.parameters,
        )
        return Status.SUCCESS if succeeded else Status.FAILURE


# %% Frame processing


def filter_annotations(*, cas: CAS, parameters: FilterParameters) -> bool:
    """Keep annotations that satisfy the configured predicate."""
    function = parameters.function

    if function:
        function_arguments = parameters.function_arguments or []
        function_keyword_arguments = parameters.function_keyword_arguments or {}

        temporary_annotations = cas.annotations
        temporary_annotations = [
            annotation
            for annotation in temporary_annotations
            if function(annotation, *function_arguments, **function_keyword_arguments)
        ]
        cas.annotations = temporary_annotations

    return True
