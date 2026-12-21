"""
Construction contracts shared by live, simulated and recorded camera interfaces.
"""

from __future__ import annotations

# %% Imports
from dataclasses import fields, is_dataclass
from inspect import Parameter, signature

import pytest
from robokudo.descriptors.camera_configs.base_camera_config import BaseCameraConfig
from robokudo.io.camera_interface import (
    CameraInterface,
    KinectCameraInterface,
    ROSCameraInterface,
)
from robokudo.io.camera_without_depth_interface import OpenCVCameraWithoutDepthInterface
from robokudo.io.file_reader_interface import (
    FileReaderInterface,
    RGBDFileReaderInterface,
)
from robokudo.io.ray_tracing_camera_interface import RayTracingCameraInterface
from robokudo.io.rectified_depth_camera_interface import RectifiedDepthCameraInterface
from robokudo.io.ros_camera_without_depth_interface import (
    ROSCameraWithoutDepthInterface,
)
from robokudo.io.storage_reader_interface import StorageReaderInterface

# %% Camera construction


@pytest.mark.parametrize(
    "interface",
    [
        CameraInterface,
        ROSCameraInterface,
        KinectCameraInterface,
        RectifiedDepthCameraInterface,
        ROSCameraWithoutDepthInterface,
        OpenCVCameraWithoutDepthInterface,
        FileReaderInterface,
        RGBDFileReaderInterface,
        RayTracingCameraInterface,
        StorageReaderInterface,
    ],
)
def test_camera_constructor_accepts_only_keyword_configuration(
    *, interface: type[CameraInterface]
) -> None:
    """
    Only configuration and an optional borrowed ROS node belong in a constructor.
    """
    assert is_dataclass(interface)
    expected = {"camera_configuration"}
    if issubclass(interface, ROSCameraInterface):
        expected.add("node")
    assert {
        attribute.name for attribute in fields(interface) if attribute.init
    } == expected
    assert {
        name: parameter.kind
        for name, parameter in signature(interface).parameters.items()
    } == dict.fromkeys(expected, Parameter.KEYWORD_ONLY)


def test_cameras_with_shared_configuration_keep_separate_state() -> None:
    """
    Two cameras can read the same configuration without sharing a lifetime.
    """
    configuration = BaseCameraConfig(interface_type="test")
    first = CameraInterface(camera_configuration=configuration)
    second = CameraInterface(camera_configuration=configuration)
    assert first != second
    assert first._cleanup is not second._cleanup
