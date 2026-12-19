"""
Draw the world reference frame in camera coordinates.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.camera_viewpoint_visualizer import (
    visualize_camera_viewpoint,
)
from robokudo.statechart.nodes import AnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class CameraViewpointVisualizer(AnnotatorNode):
    """
    Draw the world reference frame in camera coordinates.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        return visualize_camera_viewpoint(
            cas=cas,
            output=visualization_output,
        )
