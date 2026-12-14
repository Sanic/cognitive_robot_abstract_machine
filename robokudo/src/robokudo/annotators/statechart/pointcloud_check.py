"""
Gate a perception pipeline on the number of points in its cloud.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from cramph.data_types import ObservationStateValue
from cramph.node import FailsOnObservingFalse, SucceedsOnObservingTrue
from py_trees.common import Status

from robokudo.annotators.pointcloud_check import (
    PointcloudCheckParameters,
    check_pointcloud,
)
from robokudo.statechart.nodes import PerceptionStatechartNode

# %% Cloud condition


@dataclass(eq=False, repr=False, kw_only=True)
class PointcloudCheckAnnotator(
    SucceedsOnObservingTrue, FailsOnObservingFalse, PerceptionStatechartNode
):
    """
    Report the configured outcome based on the CAS point cloud's size.
    """

    parameters: PointcloudCheckParameters = field(
        default_factory=PointcloudCheckParameters.from_defaults
    )
    """
    Point-count threshold and outcomes for either side.
    """

    def on_tick(self) -> ObservationStateValue:
        """
        Apply the configured threshold at :meth:`PerceptionStatechartNode.on_tick`.
        """
        outcome = check_pointcloud(cas=self.cas, parameters=self.parameters)
        if outcome is Status.SUCCESS:
            return ObservationStateValue.TRUE
        if outcome is Status.FAILURE:
            return ObservationStateValue.FALSE
        return ObservationStateValue.UNKNOWN
