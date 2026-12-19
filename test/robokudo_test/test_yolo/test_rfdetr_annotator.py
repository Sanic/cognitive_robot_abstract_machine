"""
RF-DETR predictions enter the same CAS in both execution modes.
"""

from __future__ import annotations

# %% Imports
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from py_trees.common import Status
from robokudo.annotators.outputs import AnnotatorOutputStruct
from robokudo.annotators.rfdetr_annotator import RFDETRAnnotator
from robokudo.annotators.statechart.rfdetr_annotator import (
    RFDETRAnnotator as NativeDetector,
)
from robokudo.cas import CASViews
from robokudo.types.scene import HumanHypothesis, ObjectHypothesis

from robokudo.descriptors.camera_configs.config_filereader_playback import (
    FileReaderCameraConfig,
)
from robokudo.io.file_reader_interface import RGBDFileReaderInterface
from robokudo.statechart.nodes import CameraReaderNode
from robokudo.statechart.perception_context import PerceptionVisualizationContext

from ..test_statechart._annotator_mimics import (
    camera_context,
    compile_perception_executor,
    pipeline_reading_the_camera_of_the_test,
    tick_until,
)
from ._black_wall_scene import BlackWallScene


# %% Camera and predictions
@pytest.fixture
def detector(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RFDETRAnnotator:
    """
    Supply a sparse COCO category and a partially visible object at half resolution.
    """
    library = Mock()
    monkeypatch.setitem(sys.modules, "rfdetr", library)
    prediction = library.RFDETRNano.return_value.predict.return_value
    prediction.xyxy = np.array([[-1, 2, 8, 6]], dtype=float)
    prediction.confidence = np.array([0.85])
    prediction.class_id = np.array([18])
    prediction.data = {"class_name": np.array(["dog"])}
    prediction.mask = None
    annotator = RFDETRAnnotator()
    BlackWallScene(models_directory=tmp_path).place_in_pipeline(
        annotator=annotator, color_to_depth_ratio=0.5
    )
    return annotator


# %% Behavior tree
def test_box_in_color_pixels_and_depth_points(detector: RFDETRAnnotator) -> None:
    """
    Clip the detection at the image edge and keep its original category id.
    """
    assert detector.compute() == Status.SUCCESS
    (hypothesis,) = detector.get_cas().annotations
    assert type(hypothesis) is ObjectHypothesis
    assert hypothesis.roi.roi.get_corner_points() == (0, 4, 16, 12)
    np.testing.assert_array_equal(
        hypothesis.roi.mask, np.full((8, 16), detector.mask_foreground)
    )
    assert len(hypothesis.points.points) == 32
    (classification,) = hypothesis.annotations
    assert classification.class_id == 18
    assert classification.classname == "dog"
    assert classification.confidence == pytest.approx(0.85)
    assert classification.source == RFDETRAnnotator.__name__


def test_rgb_threshold_and_ignored_classes(detector: RFDETRAnnotator) -> None:
    """
    RGB inference leaves the original BGR image intact and ignored objects out of the
    CAS.
    """
    parameters = detector.descriptor.parameters
    parameters.global_with_depth = False
    parameters.threshold = 0.41
    parameters.ignored_class_names = ["dog"]
    image = detector.get_cas().get(view_name=CASViews.COLOR_IMAGE)
    image[:] = [1, 2, 3]
    assert detector.compute() == Status.SUCCESS
    call = detector.model.predict.call_args
    np.testing.assert_array_equal(call.kwargs["images"][0, 0], [3, 2, 1])
    assert call.kwargs["threshold"] == parameters.threshold
    np.testing.assert_array_equal(image[0, 0], [1, 2, 3])
    assert detector.get_cas().annotations == []


def test_reclassify_existing_hypothesis(detector: RFDETRAnnotator) -> None:
    """
    A second overlapping detection adds a classification to the original hypothesis.
    """
    detector.compute()
    (original,) = detector.get_cas().annotations
    detector.descriptor.parameters.classify_existing_hypotheses = True
    detector.compute()
    assert detector.get_cas().annotations == [original]
    assert len(original.annotations) == 2


def test_checkpoint(tmp_path: Path, detector: RFDETRAnnotator) -> None:
    """
    The library restores the correct architecture from a local checkpoint.
    """
    checkpoint = tmp_path / "custom.pth"
    annotator = RFDETRAnnotator()
    annotator.descriptor.parameters.model = checkpoint
    annotator.setup()
    sys.modules["rfdetr"].RFDETR.from_checkpoint.assert_called_once_with(
        path=checkpoint
    )


# %% Statechart
def test_native_instance_mask_and_reuse(detector: RFDETRAnnotator) -> None:
    """
    Only segmented pixels produce points and multiple passes share one model.
    """
    factory = Mock(return_value=detector.model)
    node = NativeDetector()
    node.descriptor.parameters.model = factory
    node.descriptor.parameters.person_class_name = "dog"
    node.prepare_model()
    prediction = detector.model.predict.return_value
    prediction.mask = np.zeros((1, 20, 40), dtype=bool)
    prediction.mask[0, 2:4, :8] = True
    cas = detector.get_cas()
    for _ in range(2):
        cas.annotations.clear()
        output = AnnotatorOutputStruct()
        assert node.annotate(cas=cas, visualization_output=output)
        (hypothesis,) = cas.annotations
        assert type(hypothesis) is HumanHypothesis
        assert len(hypothesis.points.points) == 16
        expected = np.zeros((8, 16), dtype=np.uint8)
        expected[:4] = node.mask_foreground
        np.testing.assert_array_equal(hypothesis.roi.mask, expected)
        assert np.any(output.image)
    factory.assert_called_once_with()


def test_empty_predictions_publish_recorded_images(
    cup_on_counter_directory: Path,
) -> None:
    """
    A compiled pipeline publishes both frames even if the detector finds nothing.
    """
    camera = RGBDFileReaderInterface(
        camera_configuration=FileReaderCameraConfig(
            target_directory=str(cup_on_counter_directory)
        )
    )
    factory = Mock()
    factory.return_value.predict.return_value.xyxy = np.empty((0, 4))
    node = NativeDetector()
    node.descriptor.parameters.model = factory
    pipeline = pipeline_reading_the_camera_of_the_test(nodes=[CameraReaderNode(), node])
    visualization = PerceptionVisualizationContext()
    executor = compile_perception_executor(
        context=camera_context(camera=camera),
        pipeline=pipeline,
        visualization=visualization,
    )
    try:
        tick_until(
            statechart_executor=executor,
            condition=lambda: any(
                snapshot.run_number == 2 for snapshot in visualization.snapshots
            ),
        )
        (snapshot,) = visualization.snapshots
        (image,) = snapshot.visualizations
        np.testing.assert_array_equal(
            image.image, pipeline.cas.get(view_name=CASViews.COLOR_IMAGE)
        )
        assert (
            pipeline.cas.filter_annotations_by_type(type_to_include=ObjectHypothesis)
            == []
        )
        factory.assert_called_once_with()
        assert factory.return_value.predict.call_count == 2
    finally:
        executor.finish_run()
