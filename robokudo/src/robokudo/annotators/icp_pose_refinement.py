"""Pose refinement using iterative closest point (ICP).

This module provides an annotator for:

* Refining object pose estimates using ICP
* Matching against reference point cloud models
* Supporting multiple initial pose variants
* Evaluating registration quality

The module uses:

* Open3D ICP implementation
* Point-to-point registration
* Multiple pose hypotheses
* PLY model loading
* Visualization tools

.. warning::
   Currently limited to refining against a single pre-loaded model.
"""

# %% Imports
from __future__ import annotations

import copy
import math
import logging

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import open3d as o3d

from py_trees.common import Status

from robokudo.annotators.core import ThreadedAnnotator
from robokudo.cas import CAS, CASViews
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
from robokudo.datastructures.annotator_parameters import AnnotatorParameters
from robokudo.types.annotation import PoseAnnotation
from robokudo.types.scene import ObjectHypothesis
from robokudo.utils.file_loader import FileLoader
from robokudo.utils.transform import (
    get_quaternion_from_transform_matrix,
    get_transform_matrix_for_rotation_around_axis,
    get_transform_matrix_from_q,
    get_translation_from_transform_matrix,
)
from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct

# %% ICPPoseRefinement parameters


@dataclass(kw_only=True)
class ICPPoseRefinementParameters(AnnotatorParameters):
    """Parameters for configuring model loading."""

    ros_package_name: str | None = None
    """If set, use use data_path as a relative path to self.ros_package_name"""

    data_path: str | None = None
    """Relative Path to the folder containing the models"""


# %% ICPPoseRefinement descriptor


@dataclass(kw_only=True)
class ICPPoseRefinementDescriptor(AnnotatorDescriptor[ICPPoseRefinementParameters]):
    """Declarative configuration of :class:`ICPPoseRefinementAnnotator`."""

    parameters: ICPPoseRefinementParameters = field(
        default_factory=ICPPoseRefinementParameters.from_defaults
    )
    """Effective settings initialized from application and annotator defaults."""


# %% ICPPoseRefinement annotator


logger = logging.getLogger(__name__)


@dataclass(kw_only=True, eq=False)
class ICPPoseRefinement:
    """Refine object poses by aligning model points to the observation."""

    descriptor: ICPPoseRefinementDescriptor = field(
        default_factory=ICPPoseRefinementDescriptor, repr=False
    )
    """Shared pose-estimation settings."""

    class_name_to_ply_model: dict[str, o3d.geometry.PointCloud] = field(
        init=False, repr=False
    )
    """Reference point cloud loaded for each configured object class."""

    annotator_deactivated: bool = field(init=False, repr=False)
    """Whether unavailable model data prevents pose refinement."""

    def prepare_model(self) -> None:
        """Load the class resources used for pose estimation."""
        logger.debug("%s.__init__()" % self.__class__.__name__)

        # Data structure for available classes -> PLY files
        self.class_name_to_ply_model = dict()

        # Load PLY PointClouds (not Meshes!) for all objects
        ply_path = self.get_model_path(class_name="JeroenCup")
        if ply_path is None or not ply_path.exists():
            logger.error("Couldn't lookup model path. Deactivating Annotator.")
            self.annotator_deactivated = True
        else:
            self.annotator_deactivated = False
            ply_model = o3d.io.read_point_cloud(str(ply_path))
            self.class_name_to_ply_model["JeroenCup"] = ply_model

    # TODO Rewrite this so that we can load multiple files from the directory at once
    def get_model_path(self, *, class_name: str = "") -> Path | None:
        """Get path to PLY model file.

        Resolves model path using:

        * ROS package path if provided
        * Direct data path otherwise

        :param class_name: Name of object class to load model for
        :return: Path to PLY file or None if not found
        """
        if self.descriptor.parameters.ros_package_name is not None:
            # if using ros_package_name, data_path has to be set as well!
            assert self.descriptor.parameters.data_path is not None

            data_folder_path = FileLoader.get_path_to_file_in_ros_package(
                ros_package_name=self.descriptor.parameters.ros_package_name,
                relative_path=self.descriptor.parameters.data_path,
            )
        elif self.descriptor.parameters.data_path is not None:
            data_folder_path = Path(self.descriptor.parameters.data_path)

            if not data_folder_path.exists():
                logger.error(f"'{data_folder_path}' is not existing.")
                return None

            if not data_folder_path.is_dir():
                logger.error(f"No directory found at '{data_folder_path}.'")
                return None

        else:
            logger.error(
                "Can't look up necessary input data. Please check Parameters of this Annotator.'"
            )
            return None

        ply_path = data_folder_path.joinpath(f"{class_name}.ply")
        if not ply_path.exists():
            logger.error(f"No ply model found at '{ply_path}'")
        return ply_path

    def refine_object_poses(self, *, output: AnnotatorOutputStruct, cas: CAS) -> bool:
        """Refine object poses by aligning model points to the observation."""

        if self.annotator_deactivated:
            error_message = (
                f"{type(self).__name__} couldn't find model files and is deactivated."
            )
            logger.warning(error_message)
            return True  # Don't fail the whole pipeline

        cloud = cas.get(view_name=CASViews.CLOUD)
        annotations = cas.annotations
        geometries_to_visualize = []

        # ICP Parameters
        thresh = 0.02
        icp_transform_init = np.eye(4)

        # Iterate over everything that is a Object hypothesis and calculate the centroid
        for annotation in annotations:
            if not isinstance(annotation, ObjectHypothesis):
                continue
            # Each hypothesis must have valid points before we can proceed
            if annotation.points is None:
                continue
            if not isinstance(annotation.points, o3d.geometry.PointCloud):
                continue
            if len(annotation.points.points) == 0:
                continue

            object_hypothesis = annotation

            cluster_cloud = object_hypothesis.points

            # Check if this Object has a Pose Annotation that we can refine
            # Fetch the pose annotations first, because we can't alter the object_hypothesis.annotations list
            # while iterating!
            pose_annotations = [
                x
                for x in object_hypothesis.annotations
                if isinstance(x, PoseAnnotation)
            ]

            for pose_annotation in pose_annotations:
                # Transform PLY Model based on the PoseAnnotation for that object
                pose_t = get_transform_matrix_from_q(
                    np.asarray(pose_annotation.rotation),
                    np.asarray(pose_annotation.translation),
                )

                # Pose variants are a tuple with the actual pose to evaluate and a textual description for easier readability
                initial_pose_variants = [(pose_t, "Initial Pose")]

                # Turn model upside-down and add this as a pose variant. The z-axis might be turned upside-down
                upside_down_transform = get_transform_matrix_for_rotation_around_axis(
                    math.pi, (1, 0, 0)
                )
                initial_pose_variants.append(
                    (pose_t @ upside_down_transform, "Upside down")
                )

                # Add Initial Ply model for visualization
                ply_model = copy.deepcopy(self.class_name_to_ply_model["JeroenCup"])
                ply_model.paint_uniform_color([1, 0, 0])
                ply_model.transform(pose_t)
                geometries_to_visualize.append(
                    {"name": "Initial Pose Estimate", "geometry": ply_model}
                )

                # We'll now go through our pose variants, register them after each other and then check which has the
                # highest fitness
                pose_variant_registration_results = []
                for pose_variant, description in initial_pose_variants:
                    ply_model = copy.deepcopy(self.class_name_to_ply_model["JeroenCup"])
                    ply_model.transform(pose_variant)
                    reg_p2p = o3d.pipelines.registration.registration_icp(
                        ply_model,
                        cluster_cloud,
                        thresh,
                        icp_transform_init,
                        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                        # PointToPlane has sometimes good results, but some of them are really off
                        # o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                        o3d.pipelines.registration.ICPConvergenceCriteria(
                            max_iteration=100,
                        ),
                        # relative_fitness=1.000000e-06, relative_rmse=1.000000e-08 )
                    )
                    pose_variant_registration_results.append(
                        (reg_p2p, pose_variant, description)
                    )

                best_registration_result = None
                best_registration_result_idx = 0
                i = 0
                for (
                    registration_result,
                    pose_variant,
                    description,
                ) in pose_variant_registration_results:
                    # Check if the registration result of this iteration is atleast 10% better than the previous best
                    # Or set it to the first one that we encounter
                    if (
                        best_registration_result is None
                        or registration_result.inlier_rmse * 1.1
                        < best_registration_result[0].inlier_rmse
                    ):
                        best_registration_result = (registration_result, pose_variant)
                        best_registration_result_idx = i
                    i += 1

                if best_registration_result is None:
                    continue  # Abort here if we didn't find a good fit

                logger.info(
                    f"Selected pose {best_registration_result_idx} as the best one"
                )
                # Visualize ICP Result
                refined_ply_model = copy.deepcopy(
                    self.class_name_to_ply_model["JeroenCup"]
                )
                refined_ply_model.paint_uniform_color([0, 1, 0])
                # Transform PLY Model based on the Pose Annotation AND the ICP result
                refined_transformation = (
                    best_registration_result[0].transformation
                    @ best_registration_result[1]
                )
                refined_ply_model.transform(refined_transformation)

                geometries_to_visualize.append(
                    {"name": "Refined Pose Estimate", "geometry": refined_ply_model}
                )

                refined_pose_annotation = PoseAnnotation()
                refined_pose_annotation.translation = list(
                    get_translation_from_transform_matrix(refined_transformation)
                )
                refined_pose_annotation.rotation = list(
                    get_quaternion_from_transform_matrix(refined_transformation)
                )
                refined_pose_annotation.source = type(self).__name__

                object_hypothesis.annotations.append(refined_pose_annotation)

        # Visualization
        vis_geometries = [
            {"name": "Cloud", "geometry": cloud},
        ]
        vis_geometries.extend(geometries_to_visualize)

        output.set_geometries(geometries=vis_geometries)

        return True


# %% Behavior-tree lifecycle


@dataclass(kw_only=True, eq=False)
class ICPPoseRefinementAnnotator(
    ICPPoseRefinement, ThreadedAnnotator[ICPPoseRefinementDescriptor]
):
    """Refine object poses by aligning model points to the observation."""

    def __post_init__(self) -> None:
        """Prepare the configured meshes after :meth:`ThreadedAnnotator.__post_init__`."""
        super().__post_init__()
        self.prepare_model()

    def compute(self) -> Status:
        """Apply pose estimation at :meth:`ThreadedAnnotator.compute`."""
        return (
            Status.SUCCESS
            if self.refine_object_poses(
                output=self.get_annotator_output_struct(), cas=self.get_cas()
            )
            else Status.FAILURE
        )
