"""
Compare the storage tabletop stages on a recorded RGB-D frame.
"""

from __future__ import annotations

# %% Imports

from datetime import timedelta
from threading import current_thread

import numpy as np
import pytest
from cramph.data_types import LifeCycleValue
from py_trees.common import Status
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.cluster_pose_bounding_box import (
    ClusterPoseBoundingBoxAnnotator,
)
from robokudo.annotators.image_preprocessor import ImagePreprocessorAnnotator
from robokudo.annotators.outlier_removal_objecthypothesis import (
    OutlierRemovalOnObjectHypothesisAnnotator,
    OutlierRemovalOnObjectHypothesisDescriptor,
)
from robokudo.annotators.plane import PlaneAnnotator
from robokudo.annotators.pointcloud_cluster_extractor import PointCloudClusterExtractor
from robokudo.annotators.pointcloud_crop import PointcloudCropAnnotator
from robokudo.annotators.statechart.cluster_color_histogram import (
    ClusterColorHistogramAnnotator,
)
from robokudo.annotators.statechart.tsdf_annotator import TSDFAnnotator
from robokudo.annotators.tsdf_annotator import TSDFAnnotatorVisualizationModes
from robokudo.annotators.world_updating import WorldUpdatingAnnotator
from robokudo.cas import CAS
from robokudo.descriptors.analysis_engines.statechart_demo_from_storage import (
    AnalysisEngine,
)
from robokudo.descriptors.camera_configs.config_filereader_playback import (
    FileReaderCameraConfig,
)
from robokudo.io.file_reader_interface import RGBDFileReaderInterface
from robokudo.pipeline import Pipeline
from robokudo.statechart.runner import compile_perception_engine
from robokudo.statechart.visualization import PerceptionVisualizationContext
from robokudo.types.annotation import (
    BoundingBox3DAnnotation,
    ColorHistogram,
    TSDFAnnotation,
)
from robokudo.types.scene import ObjectHypothesis

from .._perception_world import wait_until, world_with_a_head_camera

if TYPE_CHECKING:
    from pathlib import Path
    from threading import Thread

    from rclpy.node import Node
    from semantic_digital_twin.world import World

    from robokudo.annotators.outputs import (
        AnnotatorOutputPerPipelineMap,
        AnnotatorOutputStruct,
    )
    from robokudo.annotators.tsdf_annotator import VolumeIntegrationFrame
    from robokudo.statechart.runner import StatechartEngine

# %% Recorded tabletop processing


@pytest.fixture
def cup_recording_configuration(
    *, cup_on_counter_directory: Path
) -> FileReaderCameraConfig:
    """
    Provide recorded RGB-D frames with a calibrated static camera.
    """
    return FileReaderCameraConfig(
        target_directory=str(cup_on_counter_directory),
        static_camera_transform_enabled=True,
    )


@pytest.fixture
def tabletop_world() -> World:
    """
    Provide the world in which the recorded head camera was calibrated.
    """
    return world_with_a_head_camera()


@pytest.fixture
def tabletop_engine(
    *, tabletop_world: World, cup_recording_configuration: FileReaderCameraConfig
) -> StatechartEngine:
    """
    Build the tabletop stages with deterministic segmentation for the recorded cup.
    """
    camera = RGBDFileReaderInterface(camera_configuration=cup_recording_configuration)
    engine = AnalysisEngine(camera_interface=camera).build(world=tabletop_world)
    _, _, crop, plane, _, outlier_removal, _, _ = engine.pipeline.nodes
    crop.parameters.minimum_x = -0.3
    crop.parameters.maximum_x = 0.3
    plane.parameters.random_seed = 31
    outlier_removal.parameters.clustering_minimum_point_count = 25
    return engine


def test_storage_tabletop_matches_the_legacy_box_and_pose(
    *,
    tabletop_engine: StatechartEngine,
    tabletop_world: World,
    cup_recording_configuration: FileReaderCameraConfig,
    node: Node,
    annotator_output_buffer: AnnotatorOutputPerPipelineMap,
) -> None:
    """
    Both runners fit the same box after refining a cluster in the same recording.
    """
    _, _, crop, plane, _, outlier_removal, _, _ = tabletop_engine.pipeline.nodes
    legacy = Pipeline(
        children=[
            ImagePreprocessorAnnotator(),
            PointcloudCropAnnotator(),
            PlaneAnnotator(),
            PointCloudClusterExtractor(),
            OutlierRemovalOnObjectHypothesisAnnotator(
                descriptor=OutlierRemovalOnObjectHypothesisDescriptor(
                    parameters=outlier_removal.parameters
                )
            ),
            ClusterPoseBoundingBoxAnnotator(),
            WorldUpdatingAnnotator(),
        ]
    )
    legacy.world = world_with_a_head_camera()
    legacy.children[1].descriptor.parameters = crop.parameters
    legacy.children[2].descriptor.parameters = plane.parameters
    legacy.setup()
    recorded_frame = RGBDFileReaderInterface(
        camera_configuration=cup_recording_configuration
    ).read_new_frame(world=legacy.world)
    assert isinstance(recorded_frame, CAS)
    legacy.create_new_cas(acquired_cas=recorded_frame)

    def legacy_finished() -> bool:
        """
        Advance the reference tree until the pass reaches an outcome.
        """
        legacy.tick_once()
        return legacy.status in (Status.SUCCESS, Status.FAILURE)

    assert wait_until(legacy_finished, timeout=timedelta(seconds=15))
    assert legacy.status == Status.SUCCESS

    executor = compile_perception_engine(
        world=tabletop_world,
        engine=tabletop_engine,
        visualization=PerceptionVisualizationContext(),
        once=True,
        tick_rate=30,
    )
    executor.tick_until_end(timeout=300)

    assert tabletop_engine.pipeline.life_cycle_state == LifeCycleValue.SUCCEEDED
    (cup,) = tabletop_engine.pipeline.cas.filter_annotations_by_type(
        type_to_include=ObjectHypothesis
    )
    box = cup.latest_annotation_of_type(annotation_type=BoundingBox3DAnnotation)
    (legacy_cup,) = recorded_frame.filter_annotations_by_type(
        type_to_include=ObjectHypothesis
    )
    legacy_box = legacy_cup.latest_annotation_of_type(
        annotation_type=BoundingBox3DAnnotation
    )
    np.testing.assert_allclose(
        np.asarray(cup.points.points), np.asarray(legacy_cup.points.points)
    )
    np.testing.assert_allclose(
        [box.x_length, box.y_length, box.z_length],
        [legacy_box.x_length, legacy_box.y_length, legacy_box.z_length],
    )
    np.testing.assert_allclose(box.pose.translation, legacy_box.pose.translation)
    np.testing.assert_allclose(box.pose.rotation, legacy_box.pose.rotation)


def test_storage_tabletop_histogram_publishes_worker_plot(
    *, tabletop_engine: StatechartEngine, tabletop_world: World, node: Node
) -> None:
    """
    The native histogram records the distribution and publishes its plot.
    """
    histogram = ClusterColorHistogramAnnotator()
    histogram.descriptor.parameters.generate_plot_output = True
    tabletop_engine.pipeline.nodes.insert(5, histogram)
    visualization = PerceptionVisualizationContext()
    executor = compile_perception_engine(
        world=tabletop_world,
        engine=tabletop_engine,
        visualization=visualization,
        once=True,
        tick_rate=30,
    )
    executor.tick_until_end(timeout=300)

    assert tabletop_engine.pipeline.life_cycle_state == LifeCycleValue.SUCCEEDED
    (cup,) = tabletop_engine.pipeline.cas.filter_annotations_by_type(
        type_to_include=ObjectHypothesis
    )
    distribution = cup.latest_annotation_of_type(annotation_type=ColorHistogram)
    assert distribution.hist.sum() == pytest.approx(1.0)
    (publication,) = visualization.snapshots
    (plot,) = (
        snapshot
        for snapshot in publication.visualizations
        if snapshot.name == type(histogram).__name__
    )
    assert plot.image.shape[-1] == 3


def test_storage_tabletop_integrates_volume_on_worker(
    *,
    tabletop_engine: StatechartEngine,
    tabletop_world: World,
    node: Node,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Keep TSDF integration off the tick thread and record its volume on the CAS.
    """
    reconstruction = TSDFAnnotator()
    reconstruction.descriptor.parameters.geometry_visualization_mode = (
        TSDFAnnotatorVisualizationModes.NONE
    )
    integrate = reconstruction.integrate_volumes
    integration_threads: list[Thread] = []

    def record_integration_thread(
        *,
        frame: VolumeIntegrationFrame,
        output: AnnotatorOutputStruct,
        annotation_source: str,
    ) -> None:
        """
        Record the calling thread and run the actual volume integration.
        """
        integration_threads.append(current_thread())
        integrate(frame=frame, output=output, annotation_source=annotation_source)

    monkeypatch.setattr(reconstruction, "integrate_volumes", record_integration_thread)
    tabletop_engine.pipeline.nodes.insert(-1, reconstruction)
    executor = compile_perception_engine(
        world=tabletop_world,
        engine=tabletop_engine,
        visualization=PerceptionVisualizationContext(),
        once=True,
        tick_rate=30,
    )
    executor.tick_until_end(timeout=300)

    assert tabletop_engine.pipeline.life_cycle_state == LifeCycleValue.SUCCEEDED
    (cup,) = tabletop_engine.pipeline.cas.filter_annotations_by_type(
        type_to_include=ObjectHypothesis
    )
    volume = cup.latest_annotation_of_type(annotation_type=TSDFAnnotation)
    (tracked_cup,) = reconstruction.tracked_objects
    assert volume.volume is tracked_cup["volume"]
    (integration_thread,) = integration_threads
    assert integration_thread is not current_thread()
