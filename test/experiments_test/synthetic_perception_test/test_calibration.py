"""
Sensor calibration is expressed in pixels at the saved image size.
"""

from __future__ import annotations

# %% Imports
import mujoco
import numpy as np
from experiments.synthetic_perception.calibration import SensorCalibration

# %% Off-center sensor geometry


def test_camera_keeps_fractional_focal_lengths_and_principal_point() -> None:
    """
    The calibrated model preserves the same projection as the rectified camera.
    """
    calibration = SensorCalibration.from_matrix(
        matrix=[[1066.778, 0, 312.9869], [0, 1067.487, 241.3109], [0, 0, 1]]
    )
    specification = mujoco.MjSpec()
    camera = specification.worldbody.add_camera(name="sensor")
    width, height = 640, 480
    calibration.apply(camera=camera, width=width, height=height)
    model = specification.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    view = mujoco.MjvCamera()
    view.type = mujoco.mjtCamera.mjCAMERA_FIXED
    view.fixedcamid = 0
    projection = mujoco.mjv_camera2GLCamera(model, data, view)
    scale_x = width / (2 * projection.frustum_width)
    scale_y = height / (projection.frustum_top - projection.frustum_bottom)

    np.testing.assert_allclose(
        [
            projection.frustum_near * scale_x,
            projection.frustum_near * scale_y,
            width / 2 - projection.frustum_center * scale_x,
            projection.frustum_top * scale_y,
        ],
        [
            calibration.focal_x,
            calibration.focal_y,
            calibration.center_x,
            calibration.center_y,
        ],
        atol=0.001,
    )
