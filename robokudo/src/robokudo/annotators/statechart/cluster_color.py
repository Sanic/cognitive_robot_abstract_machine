"""
Record dominant colors and render the per-object color distribution.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.cluster_color import (
    ClusterColorAnalysis,
    ClusterColorDescriptor,
)
from robokudo.statechart.nodes import ThreadedAnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class ClusterColorAnnotator(ThreadedAnnotatorNode):
    """
    Record dominant colors and render the per-object color distribution.
    """

    descriptor: ClusterColorDescriptor = field(
        default_factory=ClusterColorDescriptor, repr=False
    )
    """
    Thresholds for masked color classification.
    """

    _render: bool = field(default=False, init=False)
    """
    Whether this pipeline has a consumer for its visualization snapshots.
    """

    def set_up(self) -> None:
        """
        Select rendering and prepare the counting kernel at
        :meth:`ThreadedAnnotatorNode.set_up`.
        """
        super().set_up()
        visualization = self.find_perception_pipeline().visualization_context
        self._render = visualization is not None and visualization.publishes_snapshots
        ClusterColorAnalysis(descriptor=self.descriptor).warm_up()

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        analysis = ClusterColorAnalysis(
            descriptor=self.descriptor, annotation_source=type(self).__name__
        )
        return analysis.annotate_cluster_colors(
            cas=cas,
            output=visualization_output
            if self._render and self.descriptor.parameters.global_with_visualization
            else None,
        )
