"""
Segment the RGB-D tabletop on demand through the RoboKudo query action.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.statechart.cluster_color import ClusterColorAnnotator
from robokudo.annotators.statechart.query import (
    AttachQuery,
    GenerateQueryResult,
    PerceptionQueries,
    QueryAnnotator,
    QueryFeedback,
)
from robokudo.annotators.statechart.world_updating import WorldUpdatingAnnotator
from robokudo.descriptors.analysis_engines.statechart_rgbd_demo import (
    AnalysisEngine as RGBDAnalysisEngine,
)
from robokudo.statechart.nodes import CameraReaderNode

if TYPE_CHECKING:
    from cramph.node import StatechartNode


# %% Query analysis engine


@dataclass(kw_only=True)
class AnalysisEngine(RGBDAnalysisEngine):
    """
    Answer a goal from the next tabletop frame on the configured camera.
    """

    def build_nodes(self) -> list[StatechartNode]:
        """
        Extend :meth:`RGBDAnalysisEngine.build_nodes` with query handling and color
        analysis before the world update.
        """
        queries = PerceptionQueries()
        query_result = GenerateQueryResult(queries=queries)
        query_result.descriptor.parameters.filter_by_query = True
        return [
            QueryAnnotator(queries=queries),
            CameraReaderNode(),
            AttachQuery(queries=queries),
            QueryFeedback(queries=queries, feedback_text="Frame acquired"),
            *self.build_tabletop_segmentation(),
            ClusterColorAnnotator(),
            WorldUpdatingAnnotator(),
            query_result,
        ]
