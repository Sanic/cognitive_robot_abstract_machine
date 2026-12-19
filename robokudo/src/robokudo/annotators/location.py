"""
Location annotator for RoboKudo.

This module provides an annotator for determining object locations relative to world regions.
It supports:

* World descriptor integration
* Region-based location analysis
* Percentage-based containment checks
* World frame transformations
* Multi-region handling

The module is used for:

* Object localization
* Spatial reasoning
* Scene understanding
* Region-based filtering
"""

# %% Imports
from __future__ import annotations

from dataclasses import dataclass, field
from timeit import default_timer

from py_trees.common import Status
from semantic_digital_twin.world_description.world_entity import Region
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.core import ThreadedAnnotator
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
from robokudo.datastructures.annotator_parameters import AnnotatorParameters
from robokudo.types.annotation import LocationAnnotation
from robokudo.types.scene import ObjectHypothesis
from robokudo.utils.annotator_helper import get_world_to_camera_transform_matrix
from robokudo.utils.error_handling import catch_and_raise_to_blackboard
from robokudo.utils.region import region_obb_in_camera_coordinates

if TYPE_CHECKING:
    from semantic_digital_twin.world import World
    from robokudo.cas import CAS
    from collections.abc import Iterable

    import numpy.typing as npt


# %% Location parameters


@dataclass(kw_only=True)
class LocationParameters(AnnotatorParameters):
    """Parameter container for location configuration."""

    percentage: int = 50
    """Threshold percentage for an object to be considered in a region"""

    world_frame_name: str = "map"
    """Name of the world coordinate frame"""

    desired_regions: list[str] = field(default_factory=lambda: ["kitchen_island"])
    """List of region names to consider. Leave empty to include all regions."""


# %% Location descriptor


@dataclass(kw_only=True)
class LocationDescriptor(AnnotatorDescriptor[LocationParameters]):
    """Declarative configuration of :class:`LocationAnnotator`."""

    parameters: LocationParameters = field(
        default_factory=LocationParameters.from_defaults
    )
    """Effective settings initialized from application and annotator defaults."""


# %% Location annotator


@dataclass(kw_only=True, eq=False)
class LocationAnnotator(ThreadedAnnotator[LocationDescriptor]):
    """Determine object locations within semantic regions.

    The purpose of this location annotator is to receive a list of intriguing regions and incorporate the
    corresponding region names into the location annotations for objects that reside within those specific regions.

    The annotator:

    * Loads and manages world descriptor data
    * Transforms regions between world and camera frames
    * Checks object containment in regions
    * Creates location annotations for contained objects
    * Supports filtering by desired regions
    * Handles coordinate frame transformations
    """

    def add_location_in_object_hypotheses(
        self,
        *,
        region: Region,
        world_to_camera_transform_matrix: npt.NDArray,
        object_hypotheses: Iterable[ObjectHypothesis],
    ) -> None:
        """Add location annotations to objects within a region.

        For each object hypothesis:

        * Transforms region to camera frame
        * Checks point containment in region
        * Calculates containment percentage
        * Creates location annotation if above threshold

        :param region: Semantic map region entry
        :param world_to_camera_transform_matrix: Transform from world to camera frame
        :param object_hypotheses: List of object hypotheses to check
        """
        RegionLocationEstimation(
            parameters=self.descriptor.parameters, world=self.world
        ).add_location_in_object_hypotheses(
            region=region,
            world_to_camera_transform_matrix=world_to_camera_transform_matrix,
            object_hypotheses=object_hypotheses,
        )

    @catch_and_raise_to_blackboard
    def compute(self) -> Status:
        """Record locations in the CAS at :meth:`ThreadedAnnotator.compute`."""
        start_timer = default_timer()
        succeeded = RegionLocationEstimation(
            parameters=self.descriptor.parameters, world=self.world
        ).annotate(
            cas=self.get_cas(),
        )
        self.feedback_message = (
            f"Processing took {(default_timer() - start_timer):.4f}s"
        )
        return Status.SUCCESS if succeeded else Status.FAILURE


# %% Frame processing


@dataclass(kw_only=True)
class RegionLocationEstimation:
    """Determine which world regions contain the perceived objects."""

    parameters: LocationParameters
    """Settings for the frame being processed."""

    world: World
    """World whose regions or objects are sampled."""

    def annotate(self, *, cas: CAS) -> bool:
        """Determine which world regions contain the perceived objects."""
        regions = self.world.get_kinematic_structure_entity_by_type(entity_type=Region)
        active_regions = {str(region.name): region for region in regions}
        # TODO Filter active regions by FRUSTUM CULLING

        world_to_camera_transform_matrix = get_world_to_camera_transform_matrix(cas)
        object_hypotheses = cas.filter_annotations_by_type(
            type_to_include=ObjectHypothesis
        )

        for region_name, region in active_regions.items():
            if len(self.parameters.desired_regions) == 0:
                self.add_location_in_object_hypotheses(
                    region=region,
                    world_to_camera_transform_matrix=world_to_camera_transform_matrix,
                    object_hypotheses=object_hypotheses,
                )

            elif region_name in self.parameters.desired_regions:
                self.add_location_in_object_hypotheses(
                    region=region,
                    world_to_camera_transform_matrix=world_to_camera_transform_matrix,
                    object_hypotheses=object_hypotheses,
                )

        return True

    def add_location_in_object_hypotheses(
        self,
        *,
        region: Region,
        world_to_camera_transform_matrix: npt.NDArray,
        object_hypotheses: Iterable[ObjectHypothesis],
    ) -> None:
        """Label hypotheses whose points meet the region's containment threshold.

        :param region: Semantic map region entry
        :param world_to_camera_transform_matrix: Transform from world to camera frame
        :param object_hypotheses: List of object hypotheses to check
        """
        obb = region_obb_in_camera_coordinates(
            self.world, region, world_to_camera_transform_matrix
        )
        for object_hypothesis in object_hypotheses:
            # Extract the indices of an object that lies inside the region
            object_indices = obb.get_point_indices_within_bounding_box(
                object_hypothesis.points.points
            )
            # Total number of object indices
            total_indices = len(object_hypothesis.points.points)
            if total_indices == 0:
                continue
            # Calculate the percentage
            percentage_indices_inside = (len(object_indices) / total_indices) * 100
            if percentage_indices_inside >= self.parameters.percentage:
                # Create a location annotation object
                location_annotation = LocationAnnotation()
                location_annotation.region = region
                location_annotation.name = str(region.name)
                object_hypothesis.annotations.append(location_annotation)
