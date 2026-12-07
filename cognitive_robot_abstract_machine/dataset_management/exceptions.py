"""
Dataset catalogue and annotation workflow errors.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass

from krrood.exceptions import DataclassException


# %% Input and integrity errors
@dataclass(kw_only=True)
class DatasetManagementError(DataclassException):
    """
    The request conflicts with dataset metadata or data integrity.
    """

    problem: str
    """
    The operation that could not be completed.
    """

    def error_message(self) -> str:
        return self.problem

    def suggest_correction(self) -> str:
        return "Check the dataset configuration, source files, and annotation policy."
