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
from robokudo.descriptors.analysis_engines.statechart_rgbd_demo import (
    AnalysisEngine as RGBDAnalysisEngine,
)

if TYPE_CHECKING:
    from cramph.context import StatechartContext

    from robokudo.statechart.nodes import PerceptionPipeline


# %% Query analysis engine


@dataclass(kw_only=True)
class AnalysisEngine(RGBDAnalysisEngine):
    """
    Answer a goal from the next tabletop frame on the configured camera.
    """

    def build(self, *, context: StatechartContext) -> PerceptionPipeline:
        """
        Add query processing to :meth:`RGBDAnalysisEngine.build`.
        """
        pipeline = super().build(context=context)
        queries = PerceptionQueries()
        camera_reader, *perception_nodes, world_update = pipeline.nodes
        query_result = GenerateQueryResult(queries=queries)
        query_result.descriptor.parameters.filter_by_query = True
        pipeline.nodes = [
            QueryAnnotator(queries=queries),
            camera_reader,
            AttachQuery(queries=queries),
            QueryFeedback(queries=queries, feedback_text="Frame acquired"),
            *perception_nodes,
            ClusterColorAnnotator(),
            world_update,
            query_result,
        ]
        return pipeline
