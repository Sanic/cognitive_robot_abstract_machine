"""Point cloud filtering based on semantic regions.

This module provides an annotator for:

* Filtering point clouds using regions from world descriptors
* Creating region hypotheses with poses
* Visualizing filtered regions and clouds

.. note::
   Regions are defined in a shared semantic_digital_twin World.
"""

# %% Imports
from __future__ import annotations

import logging

from dataclasses import dataclass, field
from timeit import default_timer

import open3d as o3d

from py_trees.common import Status
from semantic_digital_twin.world_description.world_entity import Region

from robokudo.annotators.core import ThreadedAnnotator
from robokudo.annotators.exceptions import RequestedRegionMissing
from typing_extensions import TYPE_CHECKING

from robokudo.cas import CASViews
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
from robokudo.datastructures.annotator_parameters import AnnotatorParameters
from robokudo.types.scene import RegionHypothesis
from robokudo.utils.error_handling import catch_and_raise_to_blackboard
from robokudo.utils.region import (
    region_obb_in_camera_coordinates,
    region_pose_annotation,
)

if TYPE_CHECKING:
    from semantic_digital_twin.world import World
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

logger = logging.getLogger(__name__)

# %% RegionFilter parameters


@dataclass(kw_only=True)
class RegionFilterParameters(AnnotatorParameters):
    """Parameters for configuring region filtering."""

    world_frame_name: str = "map"
    """Name of the world coordinate frame"""

    active_region: str = ""
    """Name of active region to filter. Does not define a specific region but can be used to check the active regions."""


# %% RegionFilter descriptor


@dataclass(kw_only=True)
class RegionFilterDescriptor(AnnotatorDescriptor[RegionFilterParameters]):
    """Declarative configuration of :class:`RegionFilter`."""

    parameters: RegionFilterParameters = field(
        default_factory=RegionFilterParameters.from_defaults
    )
    """Effective settings initialized from application and annotator defaults."""


# %% RegionFilter annotator


@dataclass(kw_only=True, eq=False)
class RegionFilter(ThreadedAnnotator[RegionFilterDescriptor]):
    """Point cloud filtering using world regions.

    The RegionFilter can be used to filter point clouds based on an environment model
    that provides semantic_digital_twin Regions via a shared World.
    """

    @catch_and_raise_to_blackboard
    def compute(self) -> Status:
        """Complete the current frame at :meth:`ThreadedAnnotator.compute`."""
        start_timer = default_timer()
        succeeded = RegionCloudFilter(
            parameters=self.descriptor.parameters, world=self.world
        ).annotate(
            cas=self.get_cas(),
            output=self.get_annotator_output_struct(),
        )
        self.feedback_message = (
            f"Processing took {(default_timer() - start_timer):.4f}s"
        )
        return Status.SUCCESS if succeeded else Status.FAILURE


# %% Frame processing


@dataclass(kw_only=True)
class RegionCloudFilter:
    """Restrict the frame cloud to regions selected from the world."""

    parameters: RegionFilterParameters
    """Settings for the frame being processed."""

    world: World
    """World whose regions or objects are sampled."""

    def annotate(self, *, cas: CAS, output: AnnotatorOutputStruct) -> bool:
        """Restrict the frame cloud to regions selected from the world."""
        cloud = cas.get(view_name=CASViews.CLOUD)

        query = None
        if cas.contains(view_name=CASViews.QUERY):
            query = cas.get(view_name=CASViews.QUERY)

        regions = self.world.get_kinematic_structure_entity_by_type(entity_type=Region)
        all_regions = {str(region.name): region for region in regions}
        active_regions = all_regions

        # Overwrite active_regions, if location is explicitly mentioned
        if query is not None:
            queried_location = query.obj.location
            if (
                queried_location != ""
                and queried_location != self.parameters.active_region
            ):
                logger.info(
                    f"Setting region filter to check for location '{queried_location}'"
                )
                if queried_location not in all_regions:
                    raise RequestedRegionMissing(region_name=queried_location)
                active_regions = {queried_location: all_regions[queried_location]}

        visualized_geometries = []
        filtered_indices = set()

        logger.debug(f"Analyzing {len(active_regions.keys())}")

        observation = cas.camera_observation
        if observation is None or observation.world_T_camera is None:
            logger.warning("Cannot project world regions without a camera pose.")
            return False
        world_to_camera_transform = observation.camera_T_world.to_np()

        for region in active_regions.values():
            # Will be used for saving the indices of the cloud for this specific region
            filtered_indices_for_this_region = set()
            # RegionHypothetis for this specific region
            region_hypothesis = RegionHypothesis()

            obb = region_obb_in_camera_coordinates(
                self.world, region, world_to_camera_transform
            )
            region_hypothesis.annotations.append(region_pose_annotation(region))

            # To avoid copying the whole points per region into a new cloud, we'll only collect and save
            # the indices of matching points
            region_indices = obb.get_point_indices_within_bounding_box(cloud.points)
            filtered_indices.update(region_indices)

            # Update the indices which belong to the region and save the cloud and name of region in RegionHypothesis
            filtered_indices_for_this_region.update(region_indices)
            filtered_cloud_for_this_region = cloud.select_by_index(
                list(filtered_indices_for_this_region)
            )
            region_hypothesis.points = filtered_cloud_for_this_region
            region_hypothesis.name = str(region.name)
            cas.annotations.append(region_hypothesis)

            visualized_geometries.append({"name": str(region.name), "geometry": obb})

        # Place the filtered PointCloud into the CAS, overwriting the previous one
        filtered_cloud = cloud.select_by_index(list(filtered_indices))
        cas.set(view_name=CASViews.CLOUD, value=filtered_cloud)

        visualized_geometries.append(
            {"name": "filtered cloud", "geometry": filtered_cloud}
        )

        world_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)
        visualized_geometries.append(
            {
                "name": "world_frame",
                "geometry": world_frame.transform(world_to_camera_transform),
            }
        )
        output.set_geometries(geometries=visualized_geometries)

        return True
