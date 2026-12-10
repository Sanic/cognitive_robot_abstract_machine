"""
Compare the native RGB-D demo and legacy annotators on one recorded acquisition.
"""

from __future__ import annotations

# %% Imports

import numpy as np
from cramph.data_types import LifeCycleValue
from py_trees.common import Status
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.image_preprocessor import ImagePreprocessorAnnotator
from robokudo.annotators.pointcloud_crop import PointcloudCropAnnotator
from robokudo.cas import CAS, CASViews
from robokudo.descriptors.analysis_engines.statechart_rgbd_demo import AnalysisEngine
from robokudo.descriptors.camera_configs.config_filereader_playback import (
    FileReaderCameraConfig,
)
from robokudo.io.file_reader_interface import RGBDFileReaderInterface
from robokudo.pipeline import Pipeline
from robokudo.statechart.runner import StatechartRunner
from semantic_digital_twin.world import World

if TYPE_CHECKING:
    from pathlib import Path

    from rclpy.node import Node

    from robokudo.annotators.outputs import AnnotatorOutputPerPipelineMap

# %% Recorded input parity


def test_native_rgbd_demo_publishes_the_legacy_cropped_cloud(
    cup_on_counter_directory: Path,
    node: Node,
    annotator_output_buffer: AnnotatorOutputPerPipelineMap,
) -> None:
    """
    The same recorded frame yields the same cropped points, colors and preview.
    """
    configuration = FileReaderCameraConfig(
        target_directory=str(cup_on_counter_directory)
    )
    legacy = Pipeline(
        children=[ImagePreprocessorAnnotator(), PointcloudCropAnnotator()]
    )
    legacy.setup()
    frame = RGBDFileReaderInterface(camera_configuration=configuration).read_new_frame(
        world=legacy.world
    )
    assert isinstance(frame, CAS)
    legacy.create_new_cas(acquired_cas=frame)
    legacy.tick_once()
    assert legacy.status == Status.SUCCESS

    world = World()
    engine = AnalysisEngine().build(world=world)
    engine.cameras[engine.pipeline.camera_name] = RGBDFileReaderInterface(
        camera_configuration=configuration
    )
    runner = StatechartRunner(world=world, engine=engine)
    runner.start()
    try:
        for _ in range(20):
            runner.tick()
            if engine.pipeline.life_cycle_state.is_terminal:
                break
        assert engine.pipeline.life_cycle_state == LifeCycleValue.SUCCEEDED
        acquisition, crop = runner.visualization.snapshots[0].visualizations
        expected_cloud = legacy.cas.get(view_name=CASViews.CLOUD)
        (cropped_cloud,) = crop.geometries
        np.testing.assert_array_equal(
            acquisition.image, frame.get(view_name=CASViews.COLOR_IMAGE)
        )
        np.testing.assert_allclose(
            np.asarray(cropped_cloud.points), np.asarray(expected_cloud.points)
        )
        np.testing.assert_allclose(
            np.asarray(cropped_cloud.colors), np.asarray(expected_cloud.colors)
        )
        np.testing.assert_array_equal(
            crop.image, legacy.children[-1].get_annotator_output_struct().image
        )
    finally:
        runner.close()
