"""
Show RGB-D reconstruction and cropping on the Kinect topics used by demo.py.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.statechart.image_preprocessor import ImagePreprocessorAnnotator
from robokudo.annotators.statechart.pointcloud_crop import PointcloudCropAnnotator
from robokudo.descriptors.camera_configs.config_kinect_robot_wo_transform import (
    KinectWoTfCameraConfig,
)
from robokudo.io.camera_interface import KinectCameraInterface
from robokudo.statechart.nodes import CameraReaderNode, PerceptionPipeline
from robokudo.statechart.runner import StatechartAnalysisEngine, StatechartEngine

if TYPE_CHECKING:
    from semantic_digital_twin.world import World


@dataclass(kw_only=True)
class AnalysisEngine(StatechartAnalysisEngine):
    """
    Build the RGB-D preview that accepts live or replayed Kinect messages.
    """

    def build(self, *, world: World) -> StatechartEngine:
        configuration = KinectWoTfCameraConfig()
        return StatechartEngine(
            pipeline=PerceptionPipeline(
                name="RGBDDemo",
                camera_name=configuration.registry_name,
                nodes=[
                    CameraReaderNode(),
                    ImagePreprocessorAnnotator(),
                    PointcloudCropAnnotator(),
                ],
            ),
            cameras={
                configuration.registry_name: KinectCameraInterface(
                    camera_configuration=configuration
                )
            },
        )
