"""Point cloud validation and threshold checking.

This module provides an annotator for:

* Validating point cloud size
* Configurable threshold checking
* Customizable status responses
* Optional error raising

The annotator supports:

* Configurable point count threshold
* Different status returns for above/below threshold
* Optional exception raising on failure
* Detailed logging of check results

.. note::
   Point cloud must be available in CAS under CASViews.CLOUD.
"""

# %% Imports
from __future__ import annotations

from dataclasses import dataclass, field
from timeit import default_timer

import open3d as o3d

from py_trees.common import Status

from robokudo.annotators.core import BaseAnnotator
from robokudo.annotators.exceptions import InvalidAnalysisData
from robokudo.cas import CAS, CASViews
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
from robokudo.datastructures.annotator_parameters import AnnotatorParameters
from robokudo.exceptions import PointCloudThresholdError, PointCloudThresholdRelation
from robokudo.utils.error_handling import catch_and_raise_to_blackboard

# %% PointcloudCheck parameters


@dataclass(kw_only=True)
class PointcloudCheckParameters(AnnotatorParameters):
    """Parameters for configuring point cloud validation."""

    point_threshold: int = 100
    """Decision boundary for: if CASViews.CLOUD has less than this amount of points"""

    status_below_threshold: Status = Status.FAILURE
    """Status when below threshold"""

    status_above_threshold: Status = Status.SUCCESS
    """Status when above threshold"""

    raise_on_failure: bool = True
    """Whether to raise exception on failure"""


# %% PointcloudCheck descriptor


@dataclass(kw_only=True)
class PointcloudCheckDescriptor(AnnotatorDescriptor[PointcloudCheckParameters]):
    """Declarative configuration of :class:`PointcloudCheckAnnotator`."""

    parameters: PointcloudCheckParameters = field(
        default_factory=PointcloudCheckParameters.from_defaults
    )
    """Effective settings initialized from application and annotator defaults."""


# %% PointcloudCheck annotator


@dataclass(kw_only=True, eq=False)
class PointcloudCheckAnnotator(BaseAnnotator[PointcloudCheckDescriptor]):
    """Check if the CASViews.Cloud contains more than X points.

    .. warning::
       Will raise exception if point cloud not found in CAS.
    """

    @catch_and_raise_to_blackboard
    def update(self) -> Status:
        """Return the configured outcome for the current cloud size."""
        start_timer = default_timer()
        outcome = check_pointcloud(
            cas=self.get_cas(), parameters=self.descriptor.parameters
        )
        self.feedback_message = (
            f"Processing took {(default_timer() - start_timer):.4f}s"
        )
        return outcome


# %% Threshold evaluation


def check_pointcloud(*, cas: CAS, parameters: PointcloudCheckParameters) -> Status:
    """Select the configured outcome and apply the optional error policy."""
    cloud = cas.get(view_name=CASViews.CLOUD)
    if not isinstance(cloud, o3d.geometry.PointCloud):
        raise InvalidAnalysisData(
            expected_type=o3d.geometry.PointCloud, actual_type=type(cloud)
        )
    point_count = len(cloud.points)
    below_threshold = point_count < parameters.point_threshold
    if below_threshold:
        status = parameters.status_below_threshold
        relation = PointCloudThresholdRelation.BELOW
    else:
        status = parameters.status_above_threshold
        relation = PointCloudThresholdRelation.ABOVE
    if status == Status.FAILURE and parameters.raise_on_failure:
        raise PointCloudThresholdError(
            point_count=point_count,
            threshold=parameters.point_threshold,
            relation=relation,
        )
    return status
