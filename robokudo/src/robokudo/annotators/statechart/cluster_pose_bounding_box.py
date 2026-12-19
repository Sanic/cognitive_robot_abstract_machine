"""
Fit world-aligned poses and bounding boxes to perceived clusters.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.cluster_pose_bounding_box import (
    ClusterBoundingBoxFit,
    ClusterPoseBoundingBoxParameters,
)
from robokudo.statechart.nodes import ThreadedAnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

# %% Bounding-box annotation


@dataclass(eq=False, repr=False, kw_only=True)
class ClusterPoseBoundingBoxAnnotator(ThreadedAnnotatorNode):
    """
    Record cluster poses and boxes and visualize them on the acquired cloud.
    """

    parameters: ClusterPoseBoundingBoxParameters = field(
        default_factory=ClusterPoseBoundingBoxParameters.from_defaults
    )
    """
    Axis alignment and box display settings.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        return ClusterBoundingBoxFit(parameters=self.parameters).annotate(
            cas=cas,
            output=visualization_output,
            annotation_source=type(self).__name__,
        )
