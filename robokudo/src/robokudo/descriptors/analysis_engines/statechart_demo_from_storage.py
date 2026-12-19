"""
Segment and localize tabletop objects from a recorded camera stream.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.statechart.cluster_pose_bounding_box import (
    ClusterPoseBoundingBoxAnnotator,
)
from robokudo.annotators.statechart.image_preprocessor import ImagePreprocessorAnnotator
from robokudo.annotators.statechart.outlier_removal_objecthypothesis import (
    OutlierRemovalOnObjectHypothesisAnnotator,
)
from robokudo.annotators.statechart.plane import PlaneAnnotator
from robokudo.annotators.statechart.pointcloud_cluster_extractor import (
    PointCloudClusterExtractor,
)
from robokudo.annotators.statechart.pointcloud_crop import PointcloudCropAnnotator
from robokudo.annotators.statechart.world_updating import WorldUpdatingAnnotator
from robokudo.descriptors.camera_configs.config_mongodb_playback import (
    MongoCameraConfig,
)
from robokudo.io.storage_reader_interface import StorageReaderInterface
from robokudo.statechart.nodes import CameraReaderNode, PerceptionPipeline
from robokudo.statechart.analysis_engine import StatechartAnalysisEngine
from robokudo.statechart.perception_context import PerceptionContext

if TYPE_CHECKING:
    from cramph.context import StatechartContext

    from robokudo.io.camera_interface import CameraInterface

# %% Analysis engine


@dataclass(kw_only=True)
class AnalysisEngine(StatechartAnalysisEngine):
    """
    Build the storage-backed tabletop sequence with pose and world updates.
    """

    camera_interface: CameraInterface | None = None
    """
    Recorded frame source; defaults to the standard MongoDB playback configuration.
    """

    def build(self, *, context: StatechartContext) -> PerceptionPipeline:
        perception = context.require_extension(extension_type=PerceptionContext)
        camera = self.camera_interface
        if camera is None:
            camera = StorageReaderInterface(camera_configuration=MongoCameraConfig())
        camera_name = camera.camera_configuration.registry_name
        perception.register_camera(camera_name=camera_name, camera=camera)
        return PerceptionPipeline(
            name="StoragePipeline",
            camera_name=camera_name,
            nodes=[
                CameraReaderNode(),
                ImagePreprocessorAnnotator(),
                PointcloudCropAnnotator(),
                PlaneAnnotator(),
                PointCloudClusterExtractor(),
                OutlierRemovalOnObjectHypothesisAnnotator(),
                ClusterPoseBoundingBoxAnnotator(),
                WorldUpdatingAnnotator(),
            ],
        )
