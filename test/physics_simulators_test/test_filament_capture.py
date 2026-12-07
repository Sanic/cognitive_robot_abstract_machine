"""
Integration checks for Filament geometry IDs and camera calibration.
"""

from __future__ import annotations

# %% Imports
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest
from physics_simulators.filament_capture import FilamentCapture, FilamentFrame

# %% Camera registration


@pytest.fixture
def registered_frame() -> tuple[mujoco.MjModel, FilamentFrame]:
    """
    Capture a visible face covered by an invisible collision shape.
    """
    scene = Path(__file__).parent / "dataset" / "filament_registration.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    visibility = mujoco.MjvOption()
    visibility.geomgroup[3] = 0
    capture = FilamentCapture(
        model=model,
        height=120,
        width=160,
        software_rendering=True,
        visibility=visibility,
    )
    return model, capture.capture(data=data, camera_index=0)


@pytest.mark.skipif(
    not os.environ.get("CRAM_TEST_FILAMENT"), reason="Requires a software Vulkan device"
)
def test_asymmetric_camera_reprojects_visible_geometry(
    registered_frame: tuple[mujoco.MjModel, FilamentFrame],
) -> None:
    """
    An object centered on the axis lands at the calibrated principal point.
    """
    model, frame = registered_frame
    geometry_index = model.geom("visible").id
    rows, columns = np.nonzero(frame.geometry == geometry_index)

    assert [columns.mean() + 0.5, rows.mean() + 0.5] == pytest.approx(
        [frame.intrinsics[0, 2], frame.intrinsics[1, 2]], abs=0.6
    )
    assert [frame.intrinsics[0, 0], frame.intrinsics[1, 1]] == pytest.approx([140, 120])


@pytest.mark.skipif(
    not os.environ.get("CRAM_TEST_FILAMENT"), reason="Requires a software Vulkan device"
)
def test_hidden_collision_geometry_does_not_occlude_depth(
    registered_frame: tuple,
) -> None:
    """
    Every visible face pixel reports the depth of the visible mesh.
    """
    model, frame = registered_frame

    assert np.unique(frame.geometry).tolist() == [-1, model.geom("visible").id]
    assert np.unique(
        frame.depth[frame.geometry == model.geom("visible").id]
    ) == pytest.approx([1.9])
