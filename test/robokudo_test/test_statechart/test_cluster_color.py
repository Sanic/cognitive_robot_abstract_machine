"""
Color analysis on an RGB frame with no point cloud or viewer.
"""

from __future__ import annotations

# %% Imports
from contextlib import ExitStack
from datetime import timedelta
from dataclasses import dataclass, field
from threading import current_thread, Thread
from typing_extensions import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import pytest
from cramph.data_types import LifeCycleValue

from robokudo.annotators.exceptions import ClusterMaskShapeMismatch
from robokudo.annotators.cluster_color import ClusterColorAnalysis, Color
from robokudo.annotators.statechart.cluster_color import ClusterColorAnnotator
from robokudo.cas import CAS, CASViews
from robokudo.statechart.nodes import CameraReaderNode
from robokudo.statechart.perception_context import PerceptionVisualizationContext
from robokudo.types.cv import Rect
from robokudo.types.scene import ObjectHypothesis

from ..dataset.camera_mimics import CameraDeliveringFramesOfTheTest
from ._annotator_mimics import (
    tick_until,
    camera_context,
    compile_perception_executor,
    pipeline_reading_the_camera_of_the_test,
)


if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct


# %% Observe execution
@dataclass(eq=False, repr=False, kw_only=True)
class ColorRecordingItsThread(ClusterColorAnnotator):
    """
    Record the execution thread without replacing the color algorithm.
    """

    threads: list[Thread] = field(default_factory=list)
    """
    One thread for each invocation.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        """
        Observe the thread entering :meth:`ClusterColorAnnotator.annotate`.
        """
        self.threads.append(current_thread())
        return super().annotate(cas=cas, visualization_output=visualization_output)


# %% Headless execution
def test_headless_color_analysis_uses_worker_and_needs_no_cloud() -> None:
    """
    A masked RGB region produces its color on a worker without drawing anything.
    """
    camera = CameraDeliveringFramesOfTheTest()
    cas = CAS()
    image = np.full(
        (10, 10, 3),
        ClusterColorAnalysis.color_name_to_bgr_values[Color.BLUE],
        dtype=np.uint8,
    )
    cas.set(view_name=CASViews.COLOR_IMAGE, value=image)
    hypothesis = ObjectHypothesis()
    hypothesis.roi.roi = Rect(width=image.shape[1], height=image.shape[0])
    hypothesis.roi.mask = np.full(image.shape[:2], 255, dtype=np.uint8)
    cas.annotations.append(hypothesis)
    color = ColorRecordingItsThread()
    pipeline = pipeline_reading_the_camera_of_the_test(
        nodes=[CameraReaderNode(), color]
    )
    executor = compile_perception_executor(
        context=camera_context(camera=camera),
        pipeline=pipeline,
        visualization=PerceptionVisualizationContext(publishes_snapshots=False),
        once=True,
    )
    with (
        ExitStack() as cleanup,
        patch.object(camera, "read_new_frame", return_value=cas),
        patch.object(ClusterColorAnalysis, "draw_visualization") as draw,
    ):
        cleanup.callback(executor.finish_run)
        tick_until(
            statechart_executor=executor,
            condition=executor.statechart.is_ended,
            timeout=timedelta(seconds=30),
        )
        draw.assert_not_called()
    assert pipeline.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert len(color.threads) == 1
    assert color.threads[0] is not current_thread()
    (annotation,) = hypothesis.annotations
    assert annotation.color == Color.BLUE.name.lower()
    assert annotation.ratio == 1.0
    assert annotation.source == type(color).__name__


# %% Color image and mask agreement


def test_color_analysis_rejects_mismatched_mask() -> None:
    """
    A cropped mask must cover exactly the pixels passed to the counting kernel.
    """
    hypothesis = ObjectHypothesis()
    hypothesis.roi.roi = Rect(width=5, height=5)
    hypothesis.roi.mask = np.ones((4, 5), dtype=np.uint8)
    cas = CAS()
    cas.annotations.append(hypothesis)
    with pytest.raises(ClusterMaskShapeMismatch):
        ClusterColorAnalysis().create_color_annotations(
            cas=cas, color=np.zeros((5, 5, 3), dtype=np.uint8)
        )
