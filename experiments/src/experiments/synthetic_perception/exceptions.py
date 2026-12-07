"""
Diagnostic errors for dataset generation.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.exceptions import DataclassException

# %% Dataset requirements


@dataclass(kw_only=True)
class DatasetGenerationError(DataclassException):
    """
    The selected setup did not produce the requested annotated dataset.
    """

    problem: str
    """
    The failed invariant or missing input.
    """

    def error_message(self) -> str:
        return self.problem

    def suggest_correction(self) -> str:
        return "Check the scene configuration and YCB assets before generating again."
