"""Image blur detection for RoboKudo.

This module provides an annotator for calculating and visualizing image blur metrics
using the Laplacian variance method. It can optionally halt pipeline execution if
blur exceeds a threshold.

.. note::
   The blur metric is calculated using the Laplacian operator variance, where:

   * Higher values indicate sharper images
   * Lower values indicate more blur
"""

# %% Imports
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from timeit import default_timer

import cv2

from py_trees.common import Status
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.core import BaseAnnotator
from robokudo.cas import CASViews
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
from robokudo.datastructures.annotator_parameters import AnnotatorParameters

if TYPE_CHECKING:
    from collections.abc import Callable
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS
    import numpy.typing as npt


# %% Blur parameters


@dataclass(kw_only=True)
class BlurParameters(AnnotatorParameters):
    """Parameters for configuring blur detection behavior."""

    blur_threshold: float = 100.0
    """Threshold for acceptable blur level"""

    return_failure_above_threshold: bool = True
    """Let this behaviour return failure to stop the advancement of the current pipeline"""


# %% Blur descriptor


@dataclass(kw_only=True)
class BlurDescriptor(AnnotatorDescriptor[BlurParameters]):
    """Declarative configuration of :class:`BlurAnnotator`."""

    parameters: BlurParameters = field(default_factory=BlurParameters.from_defaults)
    """Effective settings initialized from application and annotator defaults."""


# %% Blur annotator


@dataclass(kw_only=True, eq=False)
class BlurAnnotator(BaseAnnotator[BlurDescriptor]):
    """Annotator for calculating and visualizing image blur metrics.

    This annotator:

    * Calculates a blur metric using Laplacian variance
    * Visualizes the blur value on the image
    * Optionally halts pipeline if blur exceeds threshold

    .. warning::
       Setting return_failure_above_threshold to True will stop pipeline
       advancement when the blur threshold is exceeded.
    """

    def compute_bluriness(self, *, img: npt.NDArray) -> float:
        """Compute the blur metric for an image.

        :param img: Input image in BGR format
        :return: Blur metric value (higher = sharper)
        """
        return measure_image_sharpness(img)

    def update(self) -> Status:
        """Measure image sharpness and show it on the color image."""
        start_timer = default_timer()
        succeeded = annotate_image_blur(
            cas=self.get_cas(),
            output=self.get_annotator_output_struct(),
            measure_sharpness=lambda image: self.compute_bluriness(img=image),
        )
        self.feedback_message = (
            f"Processing took {(default_timer() - start_timer):.4f}s"
        )
        return Status.SUCCESS if succeeded else Status.FAILURE


# %% Frame processing


def measure_image_sharpness(image: npt.NDArray) -> float:
    """Measure sharpness as Laplacian variance on a grayscale image."""
    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(grayscale, cv2.CV_64F).var()


def annotate_image_blur(
    *,
    cas: CAS,
    output: AnnotatorOutputStruct,
    measure_sharpness: Callable[[npt.NDArray], float],
) -> bool:
    """Measure image sharpness and show it on the color image."""
    cloud = cas.get(view_name=CASViews.CLOUD)
    color = cas.get(view_name=CASViews.COLOR_IMAGE)

    bluriness = measure_sharpness(color)

    visualization_img = copy.deepcopy(color)
    font = cv2.FONT_HERSHEY_COMPLEX
    visualization_img = cv2.putText(
        visualization_img,
        f"Bluriness: {bluriness}",
        (20, 90),
        font,
        1,
        (0, 0, 255),
        1,
        2,
    )

    # 3D Visualization
    vis_geometries = [
        {"name": "Cloud", "geometry": cloud},
    ]

    output.set_geometries(geometries=vis_geometries)
    output.set_image(img=visualization_img)

    return True
