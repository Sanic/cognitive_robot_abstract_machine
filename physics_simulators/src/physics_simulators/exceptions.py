"""
Common errors raised by the physics simulator adapters.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass

from krrood.exceptions import DataclassException

# %% Camera selection


@dataclass(kw_only=True)
class InvalidFilamentCameraError(DataclassException):
    """
    The frame capture requires a fixed perspective camera from the model.
    """

    camera_index: int
    """
    Requested index of the camera in the compiled model.
    """

    def error_message(self) -> str:
        return f"Camera index {self.camera_index} does not select a perspective camera."

    def suggest_correction(self) -> str:
        return "Select the index of a named perspective camera in the model."
