"""
3D position estimation for object hypotheses.

This module provides an annotator for:

* Calculating 3D positions for object hypotheses
* Supporting different analysis scopes
* Computing centroids from point clouds
* Generating visualization markers

The module uses:

* Point cloud centroid computation
* Covariance analysis
* Open3D visualization tools
* Flexible annotation types

.. note::
   Can analyze either ObjectHypothesis or CloudAnnotation data.
"""

# %% imports

# %% Imports
from __future__ import annotations

import logging

from dataclasses import dataclass, field
from timeit import default_timer

import open3d

from py_trees.common import Status

from robokudo.annotators.core import BaseAnnotator
from robokudo.cas import CAS, CASViews
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
from robokudo.datastructures.annotator_parameters import AnnotatorParameters
from robokudo.types import annotation, scene
from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct

logger = logging.getLogger(__name__)

# %% ClusterPosition parameters


@dataclass(kw_only=True)
class ClusterPositionParameters(AnnotatorParameters):
    """Parameters for configuring position estimation."""

    analysis_scope: type = scene.ObjectHypothesis
    """Type of data to perform position estimation on(e.g. ObjectHypothesis or CloudAnnotation)"""

    visualizer_point_radius: float = 0.04
    """Radius of centroid sphere markers in meters."""


# %% ClusterPosition descriptor


@dataclass(kw_only=True)
class ClusterPositionDescriptor(AnnotatorDescriptor[ClusterPositionParameters]):
    """Declarative configuration of :class:`ClusterPositionAnnotator`."""

    parameters: ClusterPositionParameters = field(
        default_factory=ClusterPositionParameters.from_defaults
    )
    """Effective settings initialized from application and annotator defaults."""


# %% ClusterPosition annotator


@dataclass(kw_only=True, eq=False)
class ClusterCentroidEstimation:
    """Find and visualize the centroids of the CAS hypotheses."""

    descriptor: ClusterPositionDescriptor = field(
        default_factory=ClusterPositionDescriptor, repr=False
    )
    """Effective configuration shared by the two execution backends."""

    def estimate_centroids(self, *, output: AnnotatorOutputStruct, cas: CAS) -> bool:
        """Find and visualize the centroids of the CAS hypotheses."""

        cloud = cas.get(view_name=CASViews.CLOUD)
        centroids_to_visualize: list[open3d.geometry.TriangleMesh] = []

        object_hypotheses = cas.filter_annotations_by_type(
            type_to_include=scene.ObjectHypothesis
        )

        for object_hypothesis in object_hypotheses:
            if object_hypothesis.points is None:
                continue

            if self.descriptor.parameters.analysis_scope == annotation.CloudAnnotation:
                cloud_annotations: list[annotation.CloudAnnotation] = (
                    CAS.filter_by_type(
                        type_to_include=annotation.CloudAnnotation,
                        input_list=object_hypothesis.annotations,
                    )
                )
                if len(cloud_annotations) == 0:
                    logger.warning(
                        "CloudAnnotation mode, but no CloudAnnotation found on object"
                    )
                    continue

                cluster_cloud = cloud_annotations[0].points
            else:
                cluster_cloud = object_hypothesis.points
            if not cluster_cloud.has_points():
                continue

            centroid = cluster_cloud.get_center()

            position = self.position_annotation_from_centroid(centroid=centroid)
            object_hypothesis.annotations.append(position)

            self.add_centroid_to_visualization(
                centroid=centroid, centroids_to_visualize=centroids_to_visualize
            )

        # Visualization
        visualization_geometries = [
            {"name": "Cloud", "geometry": cloud},
        ]
        visualization_geometries.extend(centroids_to_visualize)

        output.set_geometries(geometries=visualization_geometries)

        return True

    def position_annotation_from_centroid(
        self, *, centroid: list[float]
    ) -> annotation.PositionAnnotation:
        """
        Create position annotation from centroid.

        :param centroid: 3D centroid coordinates
        :return: Position annotation with centroid as translation
        """
        position = annotation.PositionAnnotation()
        position.source = type(self).__name__
        position.translation = centroid
        return position

    def add_centroid_to_visualization(
        self,
        *,
        centroid: list[float],
        centroids_to_visualize: list[open3d.geometry.TriangleMesh],
    ) -> None:
        """
        Add centroid visualization marker.

        Creates a colored sphere at the centroid position.

        :param centroid: 3D centroid coordinates
        :param centroids_to_visualize: List to append visualization marker to
        """
        centroid_sphere = open3d.geometry.TriangleMesh.create_sphere(
            radius=self.descriptor.parameters.visualizer_point_radius
        )  # in meters
        centroid_sphere.paint_uniform_color([255, 0, 0])
        centroid_sphere.translate(centroid)
        centroids_to_visualize.append(centroid_sphere)


# %% Behavior-tree lifecycle


@dataclass(kw_only=True, eq=False)
class ClusterPositionAnnotator(
    ClusterCentroidEstimation, BaseAnnotator[ClusterPositionDescriptor]
):
    """Find and visualize the centroids of the CAS hypotheses."""

    def update(self) -> Status:
        """Record centroids for the CAS hypotheses."""
        start_timer = default_timer()
        succeeded = self.estimate_centroids(
            output=self.get_annotator_output_struct(), cas=self.get_cas()
        )
        self.feedback_message = (
            f"Processing took {(default_timer() - start_timer):.4f}s"
        )
        return Status.SUCCESS if succeeded else Status.FAILURE
