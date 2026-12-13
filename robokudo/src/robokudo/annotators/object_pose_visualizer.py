"""
Object pose visualization for RoboKudo.

This module provides an annotator for visualizing the poses of detected objects in both
2D (image overlays) and 3D (coordinate frames) representations.
"""

# %% Imports
from __future__ import annotations

import logging

from dataclasses import dataclass
from timeit import default_timer

import numpy as np
import open3d as o3d
from py_trees.common import Status

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.core import BaseAnnotator
from robokudo.cas import CASViews
from robokudo.types.annotation import PoseAnnotation
from robokudo.types.scene import ObjectHypothesis
from robokudo.utils.error_handling import catch_and_raise_to_blackboard
from robokudo.utils.transform import get_transform_matrix_from_q

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

logger = logging.getLogger(__name__)


@dataclass(kw_only=True, eq=False)
class ObjectPoseVisualizer(BaseAnnotator):
    """
    Annotator for visualizing object poses in the CAS.

    This annotator creates visualizations of object poses by:

    * Drawing pose information on the color image
    * Creating 3D coordinate frames at each object's pose
    * Displaying the coordinate frames alongside the point cloud
    """

    @catch_and_raise_to_blackboard
    def update(self) -> Status:
        """
        Draw poses already annotated on the frame's hypotheses.
        """
        start_timer = default_timer()
        succeeded = visualize_object_poses(
            cas=self.get_cas(),
            output=self.get_annotator_output_struct(),
        )
        self.feedback_message = (
            f"Processing took {(default_timer() - start_timer):.4f}s"
        )
        return Status.SUCCESS if succeeded else Status.FAILURE


# %% Frame processing


def visualize_object_poses(*, cas: CAS, output: AnnotatorOutputStruct) -> bool:
    """
    Draw poses already annotated on the frame's hypotheses.
    """
    visualization_img = cas.get_copy(view_name=CASViews.COLOR_IMAGE)
    cloud = cas.get(view_name=CASViews.CLOUD)

    object_hypotheses = cas.filter_annotations_by_type(type_to_include=ObjectHypothesis)

    geometries_to_visualize = []
    object_id = 0
    for oh in object_hypotheses:
        for oh_anno in oh.annotations:
            if isinstance(oh_anno, PoseAnnotation):
                cluster_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
                    size=0.2
                )
                pose_transform = get_transform_matrix_from_q(
                    np.asarray(oh_anno.rotation),
                    np.asarray(oh_anno.translation),
                )
                cluster_frame.transform(pose_transform)

                geometries_to_visualize.append(
                    {
                        "name": f"Pose3Dimensional-Obj-{object_id}",
                        "geometry": cluster_frame,
                    }
                )

        object_id += 1

    output.set_image(img=visualization_img)

    vis_geometries = [
        {"name": "Cloud", "geometry": cloud},
    ]
    vis_geometries.extend(geometries_to_visualize)
    output.set_geometries(geometries=vis_geometries)

    return True
