"""
3D pose estimation using principal component analysis.

This module provides an annotator for:

* Calculating 3D poses for object hypotheses
* Using PCA for orientation estimation
* Computing oriented bounding boxes
* Generating visualization markers

The module uses:

* Principal component analysis for axes
* Eigenvalue decomposition
* Coordinate frame alignment
* Open3D visualization tools

.. note::
   Requires at least 10 points per object hypothesis.
"""

# %% Imports
from __future__ import annotations

import copy
import logging

from dataclasses import dataclass
from timeit import default_timer

import numpy as np
import numpy.linalg
import open3d as o3d
from py_trees.common import Status

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.core import BaseAnnotator
from robokudo.cas import CASViews
from robokudo.types.annotation import PoseAnnotation
from robokudo.types.scene import ObjectHypothesis
from robokudo.utils.transform import (
    get_quaternion_from_rotation_matrix,
    get_transform_matrix,
)

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

logger = logging.getLogger(__name__)


@dataclass(kw_only=True, eq=False)
class ClusterPosePCAAnnotator(BaseAnnotator):
    """
    3D pose estimation using principal component analysis.

    This annotator:

    * Calculates 3D poses for object point clusters
    * Uses PCA for orientation estimation
    * Aligns coordinate frames with principal axes
    * Creates pose annotations
    * Generates visualization markers

    .. note::
       Requires minimum 10 points per object hypothesis.
    """

    def update(self) -> Status:
        """
        Estimate each cluster pose from its principal axes.
        """
        start_timer = default_timer()
        succeeded = annotate_principal_axes(
            cas=self.get_cas(),
            output=self.get_annotator_output_struct(),
            annotation_source=self.get_class_name(),
        )
        self.feedback_message = (
            f"Processing took {(default_timer() - start_timer):.4f}s"
        )
        return Status.SUCCESS if succeeded else Status.FAILURE


# %% Frame processing


def annotate_principal_axes(
    *, cas: CAS, output: AnnotatorOutputStruct, annotation_source: str
) -> bool:
    """
    Estimate each cluster pose from its principal axes.
    """
    cloud = cas.get(view_name=CASViews.CLOUD)
    annotations = cas.annotations
    geometries_to_visualize = []

    # Iterate over everything that is a Object hypothesis and calculate the centroid
    for annotation in annotations:
        if not isinstance(annotation, ObjectHypothesis):
            continue
        # Each hypothesis must have valid points before we can proceed
        if annotation.points is None:
            continue
        if not isinstance(annotation.points, o3d.geometry.PointCloud):
            continue
        if len(annotation.points.points) <= 10:
            continue

        object_hypothesis = annotation

        cluster_cloud = object_hypothesis.points
        centroid, covariance = cluster_cloud.compute_mean_and_covariance()
        eigenvalues, eigenvectors = numpy.linalg.eig(covariance)

        eigenvalues_copy = copy.deepcopy(eigenvalues)
        first_eigen_vec_idx = eigenvalues_copy.argmax()  # z
        z = eigenvectors[:, first_eigen_vec_idx]
        eigenvalues_copy[first_eigen_vec_idx] = -1

        second_eigen_vec_idx = eigenvalues_copy.argmax()  # x
        x = eigenvectors[:, second_eigen_vec_idx]
        eigenvalues_copy[second_eigen_vec_idx] = -1

        y = -np.cross(x, z)

        new_rotation = numpy.zeros_like(eigenvectors)
        new_rotation[:, 0] = x
        new_rotation[:, 1] = y
        new_rotation[:, 2] = z

        cluster_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)

        t = get_transform_matrix(new_rotation, centroid)
        cluster_frame.transform(t)

        pose_annotation = PoseAnnotation()
        pose_annotation.translation = list(centroid)
        pose_annotation.rotation = list(
            get_quaternion_from_rotation_matrix(new_rotation)
        )
        pose_annotation.source = annotation_source
        object_hypothesis.annotations.append(pose_annotation)

        cluster_obb = cluster_cloud.get_oriented_bounding_box()
        geometries_to_visualize.append(cluster_obb)

        geometries_to_visualize.append(cluster_frame)

    # Visualization
    vis_geometries = [
        {"name": "Cloud", "geometry": cloud},
    ]
    vis_geometries.extend(geometries_to_visualize)

    output.set_geometries(geometries=vis_geometries)

    return True
