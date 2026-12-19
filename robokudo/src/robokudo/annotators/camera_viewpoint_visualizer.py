"""
Camera viewpoint visualization for RoboKudo.

This module provides an annotator for visualizing camera viewpoints and reference frames
in 3D space using Open3D.
"""

# %% Imports
from __future__ import annotations

import logging

from dataclasses import dataclass

import open3d as o3d
from py_trees.common import Status

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.core import BaseAnnotator
from robokudo.cas import CASViews

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

logger = logging.getLogger(__name__)


@dataclass(kw_only=True, eq=False)
class CameraViewpointVisualizer(BaseAnnotator):
    """
    Annotator for visualizing camera viewpoints and reference frames.

    This annotator displays the reference frame set in the viewpoint (e.g., /map frame)
    along with the point cloud data. It creates a 3D visualization showing the
    coordinate frame and the point cloud in the same space.

    The annotator will fail if the required viewpoint transform cannot be found in the
    CAS.
    """

    def update(self) -> Status:
        """
        Draw the world reference frame in camera coordinates.
        """
        succeeded = visualize_camera_viewpoint(
            cas=self.get_cas(),
            output=self.get_annotator_output_struct(),
        )
        return Status.SUCCESS if succeeded else Status.FAILURE


# %% Frame processing


def visualize_camera_viewpoint(*, cas: CAS, output: AnnotatorOutputStruct) -> bool:
    """
    Draw the world reference frame in camera coordinates.
    """
    observation = cas.camera_observation
    if observation is None or observation.world_T_camera is None:
        logger.warning("Cannot visualize the viewpoint without a camera pose.")
        return False
    world_to_camera_transform = observation.camera_T_world.to_np()

    cloud = cas.get(view_name=CASViews.CLOUD)
    world_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)
    world_frame.transform(world_to_camera_transform)

    geometries = [
        {"name": "World frame", "geometry": world_frame},
        {"name": "Cloud", "geometry": cloud},
    ]
    output.set_geometries(geometries=geometries)

    return True
