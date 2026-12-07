"""
Apply calibrated pinhole optics to a rendered RGB sensor.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass
from math import isfinite

import mujoco

from experiments.synthetic_perception.exceptions import DatasetGenerationError


# %% Camera calibration


@dataclass(kw_only=True)
class SensorCalibration:
    """
    OpenCV calibration of the rectified camera at the acquisition resolution.
    """

    focal_x: float
    """
    Horizontal focal length in pixels.
    """

    focal_y: float
    """
    Vertical focal length in pixels.
    """

    center_x: float
    """
    Horizontal principal point in pixels from the left edge.
    """

    center_y: float
    """
    Vertical principal point in pixels from the top edge.
    """

    @classmethod
    def from_matrix(cls, *, matrix: list[list[float]]) -> SensorCalibration:
        """
        Read a rectified OpenCV intrinsic matrix in row order.
        """
        if (
            len(matrix) != 3
            or any(len(row) != 3 for row in matrix)
            or not all(isfinite(value) for row in matrix for value in row)
            or matrix[0][0] <= 0
            or matrix[1][1] <= 0
            or matrix[0][1] != 0
            or matrix[1][0] != 0
            or matrix[2] != [0, 0, 1]
        ):
            raise DatasetGenerationError(
                problem="camera_intrinsics must be a rectified 3 × 3 pinhole matrix."
            )
        return cls(
            focal_x=matrix[0][0],
            focal_y=matrix[1][1],
            center_x=matrix[0][2],
            center_y=matrix[1][2],
        )

    def apply(self, *, camera: mujoco.MjsCamera, width: int, height: int) -> None:
        """
        Set the fixed camera without rounding fractional pixel coordinates.
        """
        sensor_pitch = 0.00001  # A common physical scale preserves the pinhole ratios.
        camera.resolution = [width, height]
        camera.sensor_size = [width * sensor_pitch, height * sensor_pitch]
        camera.focal_pixel = [self.focal_x, self.focal_y]
        camera.principal_pixel = [width / 2 - self.center_x, height / 2 - self.center_y]
