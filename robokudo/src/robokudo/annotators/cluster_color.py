"""
Robokudo Color Analysis Module.

This module provides functionality for semantic color analysis of object hypotheses.
It analyzes RGB regions of interest (ROIs) and masks to determine dominant colors
using HSV color space segmentation.

.. warning::
   The non-numba version of color counting may contain bugs in color counting.
"""

# %% Imports
from __future__ import annotations

from functools import cached_property
from dataclasses import dataclass, field
from enum import Enum
from timeit import default_timer

import cv2
import numba
import numpy as np
from krrood.patterns.classproperty import classproperty
from krrood.patterns.field_metadata import JSONMetadata
from py_trees.common import Status
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.core import BaseAnnotator
from robokudo.annotators.exceptions import ClusterMaskShapeMismatch
from robokudo.annotators.pointcloud_cluster_extractor import ClusterGeometryLabel
from robokudo.cas import CASViews
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
from robokudo.datastructures.annotator_parameters import AnnotatorParameters
from robokudo.types.annotation import SemanticColor
from robokudo.types.cv import Rect
from robokudo.types.scene import AnalyzableAnnotation
from robokudo.utils.cv_helper import crop_image

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS
    import numpy.typing as npt


class Color(Enum):
    """
    Enumeration of semantic colors used for classification.

    * Primary colors: RED, GREEN, BLUE
    * Secondary colors: YELLOW, CYAN, MAGENTA
    * Grayscale: WHITE, BLACK, GREY
    """

    RED = (0,)
    YELLOW = (1,)
    GREEN = (2,)
    CYAN = (3,)
    BLUE = (4,)
    MAGENTA = (5,)
    WHITE = (6,)
    BLACK = (7,)
    GREY = (8,)


# %% ClusterColor parameters


@dataclass(kw_only=True)
class ClusterColorParameters(AnnotatorParameters):
    """Parameters for color analysis configuration."""

    number_of_colors: int = 6
    """Number of chromatic categories dividing the hue interval."""

    color_range: float = field(
        init=False, metadata=JSONMetadata(serialize=True).as_dict()
    )
    """Hue interval assigned to each chromatic category."""

    just_in_time_compile_on_initialization: bool = False
    """Whether to compile the pixel-counting kernel during construction."""

    minimum_value_color: int = 60
    """Value threshold a pixel must exceed to be classified as chromatic."""

    minimum_saturation_color: int = 60
    """Saturation threshold a pixel must exceed to be classified as chromatic."""

    maximum_value_black: int = 60
    """Largest pixel value classified as black."""

    minimum_value_white: int = 120
    """Value threshold an achromatic pixel must exceed to be classified as white."""

    ratio_annotation_threshold: float = 0.2
    """Minimum fraction of classified pixels required for a color annotation."""

    analysis_scope: type = AnalyzableAnnotation
    """Annotation type whose image regions are analyzed."""

    def __post_init__(self) -> None:
        """Initialize values derived from the configured processing settings."""
        self.color_range: float = 256 / self.number_of_colors


# %% ClusterColor descriptor


@dataclass(kw_only=True)
class ClusterColorDescriptor(AnnotatorDescriptor[ClusterColorParameters]):
    """Declarative configuration of :class:`ClusterColorAnnotator`."""

    parameters: ClusterColorParameters = field(
        default_factory=ClusterColorParameters.from_defaults
    )
    """Effective settings initialized from application and annotator defaults."""


# %% ClusterColor annotator


@dataclass(kw_only=True, eq=False)
class ClusterColorAnalysis:
    """Record dominant colors and render the per-object color distribution."""

    descriptor: ClusterColorDescriptor = field(
        default_factory=ClusterColorDescriptor, repr=False
    )
    """Effective configuration shared by the two execution backends."""

    annotation_source: str | None = field(default=None, repr=False)
    """Annotator name recorded on semantic colors when analysis runs separately."""

    cluster_color_statistics: list[list[tuple[Color, int, float]]] = field(
        default_factory=list, init=False, repr=False
    )
    """Color proportions calculated for the current object hypotheses."""

    cluster_image_regions: list[Rect] = field(
        default_factory=list, init=False, repr=False
    )
    """Image regions used for the current color calculation."""

    @classproperty
    def color_name_to_bgr_values(cls) -> dict[Color, tuple[int, ...]]:
        """Display colors in OpenCV channel order, independent of segmentation thresholds."""
        return {
            Color.RED: tuple(reversed((255, 0, 0))),
            Color.YELLOW: tuple(reversed((255, 255, 0))),
            Color.GREEN: tuple(reversed((0, 255, 0))),
            Color.CYAN: tuple(reversed((0, 255, 255))),
            Color.BLUE: tuple(reversed((0, 0, 255))),
            Color.MAGENTA: tuple(reversed((255, 0, 255))),
            Color.WHITE: tuple(reversed((255, 255, 255))),
            Color.BLACK: tuple(reversed((0, 0, 0))),
            Color.GREY: tuple(reversed((127, 127, 127))),
        }

    @cached_property
    def color_hue_positions(self) -> dict[Color, float]:
        """Hue boundaries for the configured chromatic categories."""
        hue_intervals = [
            i * self.descriptor.parameters.color_range
            + self.descriptor.parameters.color_range / 2
            + 0.5
            for i in range(0, self.descriptor.parameters.number_of_colors)
        ]

        return {
            Color.RED: hue_intervals[0],
            Color.YELLOW: hue_intervals[1],
            Color.GREEN: hue_intervals[2],
            Color.CYAN: hue_intervals[3],
            Color.BLUE: hue_intervals[4],
            Color.MAGENTA: hue_intervals[5],
        }

    def warm_up(self) -> None:
        """Compile the counting kernel for the byte images and masks used in perception."""
        if self.descriptor.parameters.just_in_time_compile_on_initialization:
            self.count_colors_numba(
                hsv_image=np.zeros((1, 1, 3), dtype=np.uint8),
                mask=np.zeros((1, 1), dtype=np.uint8),
            )

    def count_colors_numba(
        self, *, hsv_image: npt.NDArray, mask: npt.NDArray
    ) -> tuple[int, dict[Color, int]]:
        """
        Wrapper function for the numba version of the count colors method.

        The wrapper handles the pythonic/object style data and prepares everything for
        the requirements of the numba method.

        :param hsv_image: Image in HSV color space
        :param mask: Binary mask indicating pixels to analyze
        :return: A tuple with the number of analyzed pixels (given by the mask) as well
            as a dict with the counted colors. The key is a Color enum from this module.
        """
        counted_pixel_sum, color_count = self.count_colors_numba_impl(
            hsv_image=hsv_image,
            mask=mask,
            total_amount_of_colors=len(Color),
            minimum_saturation_color=self.descriptor.parameters.minimum_saturation_color,
            minimum_value_color=self.descriptor.parameters.minimum_value_color,
            maximum_value_black=self.descriptor.parameters.maximum_value_black,
            minimum_value_white=self.descriptor.parameters.minimum_value_white,
            number_of_colors=self.descriptor.parameters.number_of_colors,
            color_range=self.descriptor.parameters.color_range,
        )

        color_count_map = {}
        for c in Color:
            color_count_map[c] = color_count[c.value[0]]

        return counted_pixel_sum, color_count_map

    @staticmethod
    @numba.njit
    def count_colors_numba_impl(
        *,
        hsv_image: npt.NDArray,
        mask: npt.NDArray,
        total_amount_of_colors: int,
        minimum_saturation_color: int,
        minimum_value_color: int,
        maximum_value_black: int,
        minimum_value_white: int,
        number_of_colors: int,
        color_range: float,
    ) -> tuple[int, npt.NDArray]:
        """
        Iterate over the masked pixels on a given hsv image to count how many pixels can
        be assigned to the defined color ranges. Requires the numba library and passes
        the required parameters to avoid class access and object-mode from numba.

        :param hsv_image: Image in HSV color space.
        :param mask: Binary mask indicating pixels to analyze.
        :param total_amount_of_colors: Total number of color categories.
        :param minimum_saturation_color: Minimum saturation for chromatic colors.
        :param minimum_value_color: Minimum value for chromatic colors.
        :param maximum_value_black: Maximum value for black classification.
        :param minimum_value_white: Minimum value for white classification.
        :param number_of_colors: Number of hue divisions.
        :param color_range: Size of each hue division.
        :return: A tuple with the number of analyzed pixels (given by the mask) as well
            as a numpy array with the counted colors. The id refers the indices of the
            Color enum from this module.
        """
        width, height, channels = hsv_image.shape
        counted_pixel_sum = 0

        hue_intervals = [
            i * color_range + color_range / 2 + 0.5 for i in range(0, number_of_colors)
        ]

        # Amount of defined Colors (including black/white/grey)
        color_count = np.zeros(total_amount_of_colors, dtype=np.int32)

        for i in range(width):
            for j in range(height):
                if mask[i][j] != 255:
                    continue
                counted_pixel_sum += 1
                hue, sat, val = hsv_image[i, j]
                # Assume check is done in the right order to not mix up indices
                if sat > minimum_saturation_color and val > minimum_value_color:
                    if hue < hue_intervals[Color.RED.value[0]]:
                        color_count[Color.RED.value[0]] += 1
                    elif hue < hue_intervals[Color.YELLOW.value[0]]:
                        color_count[Color.YELLOW.value[0]] += 1
                    elif hue < hue_intervals[Color.GREEN.value[0]]:
                        color_count[Color.GREEN.value[0]] += 1
                    elif hue < hue_intervals[Color.CYAN.value[0]]:
                        color_count[Color.CYAN.value[0]] += 1
                    elif hue < hue_intervals[Color.BLUE.value[0]]:
                        color_count[Color.BLUE.value[0]] += 1
                    elif hue < hue_intervals[Color.MAGENTA.value[0]]:
                        color_count[Color.MAGENTA.value[0]] += 1
                    else:
                        color_count[Color.RED.value[0]] += 1
                elif val <= maximum_value_black:
                    color_count[Color.BLACK.value[0]] += 1
                elif val > minimum_value_white:
                    color_count[Color.WHITE.value[0]] += 1
                else:
                    color_count[Color.GREY.value[0]] += 1
        return counted_pixel_sum, color_count

    @staticmethod
    def _split_pixels(
        *, pixels: npt.NDArray, matches: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """Partition pixels by a threshold while retaining their channel order."""
        return pixels[matches], pixels[~matches]

    def count_colors(
        self, *, hsv_image: npt.NDArray, mask: npt.NDArray
    ) -> tuple[int, dict]:
        """
        Non-numba version of the count_colors_numba_impl method.

        Use only if you can't use numba.

        .. warning::
           Seems to contain a bug in color counting.

        :param hsv_image: Image in HSV color space
        :param mask: Binary mask indicating pixels to analyze
        :return: A tuple with the number of analyzed pixels and a dict with color counts
        """
        all_image_pixel_values_in_mask = hsv_image[mask == 255]

        im = all_image_pixel_values_in_mask

        # We'll now create multiple pixel lists (pl) in a divide and conquer fashion.
        # Effectively reducing the number of pixels we have to analyze
        # We try to visit pixels as few times as possible.
        pl_color, pl_bw_range = self._split_pixels(
            pixels=im,
            matches=np.logical_and(
                im[:, 1] > self.descriptor.parameters.minimum_saturation_color,
                im[:, 2] > self.descriptor.parameters.minimum_value_color,
            ),
        )

        pl_black, pl_grey_white = self._split_pixels(
            pixels=pl_bw_range,
            matches=pl_bw_range[:, 2] <= self.descriptor.parameters.maximum_value_black,
        )
        pl_white, pl_grey = self._split_pixels(
            pixels=pl_grey_white,
            matches=pl_grey_white[:, 2]
            > self.descriptor.parameters.minimum_value_white,
        )

        # Check on the HUE channel the color and reduce the list of pixels piece-by-piece
        pl_red, pl_rest = self._split_pixels(
            pixels=pl_color,
            matches=pl_color[:, 0] < self.color_hue_positions[Color.RED],
        )
        pl_yellow, pl_rest = self._split_pixels(
            pixels=pl_rest,
            matches=pl_rest[:, 0] < self.color_hue_positions[Color.YELLOW],
        )
        pl_green, pl_rest = self._split_pixels(
            pixels=pl_rest,
            matches=pl_rest[:, 0] < self.color_hue_positions[Color.GREEN],
        )
        pl_cyan, pl_rest = self._split_pixels(
            pixels=pl_rest, matches=pl_rest[:, 0] < self.color_hue_positions[Color.CYAN]
        )
        pl_blue, pl_rest = self._split_pixels(
            pixels=pl_rest, matches=pl_rest[:, 0] < self.color_hue_positions[Color.BLUE]
        )
        pl_magenta, pl_rest = self._split_pixels(
            pixels=pl_rest,
            matches=pl_rest[:, 0] < self.color_hue_positions[Color.MAGENTA],
        )
        pl_red = np.append(
            pl_red, pl_rest
        )  # the rest can be considered as red in the HUE scale

        color_count = {
            Color.RED: len(pl_red),
            Color.YELLOW: len(pl_yellow),
            Color.GREEN: len(pl_green),
            Color.CYAN: len(pl_cyan),
            Color.BLUE: len(pl_blue),
            Color.MAGENTA: len(pl_magenta),
            Color.WHITE: len(pl_white),
            Color.BLACK: len(pl_black),
            Color.GREY: len(pl_grey),
        }

        return len(all_image_pixel_values_in_mask), color_count

    def annotate_cluster_colors(
        self, *, output: AnnotatorOutputStruct | None, cas: CAS
    ) -> bool:
        """Annotate masked regions. Only a viewer needs the cloud and a drawable image copy."""
        color = cas.get(view_name=CASViews.COLOR_IMAGE)
        self.cluster_color_statistics.clear()
        self.cluster_image_regions.clear()
        self.create_color_annotations(
            cas=cas, color=color, collect_statistics=output is not None
        )
        if output is None:
            return True
        output.set_image(img=self.draw_visualization(visualization_img=color.copy()))
        if cas.contains(view_name=CASViews.CLOUD):
            output.set_geometries(
                geometries=[
                    dict(
                        name=ClusterGeometryLabel.SCENE_CLOUD,
                        geometry=cas.get(view_name=CASViews.CLOUD),
                    )
                ]
            )
        return True

    def create_color_annotations(
        self, *, cas: CAS, color: npt.NDArray, collect_statistics: bool = True
    ) -> None:
        """Add semantic colors exceeding the configured fraction of each masked region."""
        object_hypotheses = cas.filter_annotations_by_type(
            type_to_include=self.descriptor.parameters.analysis_scope
        )

        for object_hypothesis in object_hypotheses:
            if object_hypothesis.roi.mask is None:
                continue

            roi = object_hypothesis.roi.roi

            cluster_color_img = color[
                roi.pos.y : roi.pos.y + roi.height, roi.pos.x : roi.pos.x + roi.width
            ]

            cluster_mask = object_hypothesis.roi.mask

            if cluster_color_img.shape[:2] != cluster_mask.shape:
                raise ClusterMaskShapeMismatch(
                    region_shape=cluster_color_img.shape[:2],
                    mask_shape=cluster_mask.shape,
                )
            cluster_hsv_color_img = cv2.cvtColor(
                cluster_color_img, cv2.COLOR_BGR2HSV_FULL
            )

            total_pixel_count, color_count_dict = self.count_colors_numba(
                hsv_image=cluster_hsv_color_img, mask=cluster_mask
            )

            if not total_pixel_count:
                continue
            color_count_result_sorted_by_count = sorted(
                [
                    (
                        color_name,
                        color_pixel_count,
                        color_pixel_count / total_pixel_count,
                    )
                    for color_name, color_pixel_count in color_count_dict.items()
                ],
                key=lambda tup: tup[1],
                reverse=True,
            )

            # Add Color Annotation if ratio of color is large
            for (
                color_name,
                color_pixel_count,
                color_ratio,
            ) in color_count_result_sorted_by_count:
                if color_ratio > self.descriptor.parameters.ratio_annotation_threshold:
                    color_annotation = SemanticColor()
                    color_annotation.color = str(color_name.name.lower())
                    color_annotation.source = (
                        self.annotation_source or type(self).__name__
                    )
                    color_annotation.ratio = color_ratio
                    object_hypothesis.annotations.append(color_annotation)
                else:
                    break

            if collect_statistics:
                self.cluster_color_statistics.append(color_count_result_sorted_by_count)
                self.cluster_image_regions.append(roi)

    def draw_visualization(self, *, visualization_img: npt.NDArray) -> npt.NDArray:
        """Overlay the dominant color and proportional histogram for each recorded region."""
        for i, roi in enumerate(self.cluster_image_regions):
            cci = self.cluster_color_statistics[i]
            dominant_color = cci[0][0]
            dominant_color_value = self.color_name_to_bgr_values[dominant_color]

            upper_left = (roi.pos.x, roi.pos.y)
            upper_left_text = (roi.pos.x, roi.pos.y - 5)

            font = cv2.FONT_HERSHEY_COMPLEX
            visualization_img = cv2.putText(
                visualization_img,
                f"{i}: {dominant_color.name}",
                upper_left_text,
                font,
                0.5,
                dominant_color_value,
                1,
                2,
            )
            visualization_img = cv2.rectangle(
                visualization_img,
                upper_left,
                (roi.pos.x + roi.width, roi.pos.y + roi.height),
                dominant_color_value,
                2,
            )

            # Prepare Histogram
            histogram_size = roi.width, 10
            histogram_upper_left = (roi.pos.x, roi.pos.y + roi.height + 1)
            histogram_lower_right = (
                roi.pos.x + histogram_size[0],
                roi.pos.y + roi.height + 1 + histogram_size[1],
            )
            histogram_region = crop_image(
                visualization_img, histogram_upper_left, histogram_size
            )

            histogram_region[:] = (255, 255, 255)

            # Draw the border of the Histogram
            visualization_img = cv2.rectangle(
                visualization_img,
                histogram_upper_left,
                histogram_lower_right,
                (0, 0, 0),
                1,
            )

            # Draw the actual histogram
            # Get the ratios of the colors, calculate their width and draw them into the region of the image
            # where the histogram is located.
            start = 0
            for hist_color, _, ratio in cci:
                hist_color_width = histogram_size[0] * ratio
                hist_color_rect = (
                    int(start + 0.5),
                    0,
                    int(hist_color_width + 0.5),
                    histogram_size[1],
                )
                start += hist_color_width
                cv2.rectangle(
                    histogram_region,
                    hist_color_rect,
                    self.color_name_to_bgr_values[hist_color],
                    thickness=-1,
                )
        return visualization_img


# %% Behavior-tree lifecycle


@dataclass(kw_only=True, eq=False)
class ClusterColorAnnotator(
    ClusterColorAnalysis, BaseAnnotator[ClusterColorDescriptor]
):
    """Record dominant colors and render the per-object color distribution."""

    def __post_init__(self) -> None:
        """Warm up color counting after :meth:`BaseAnnotator.__post_init__`."""
        super().__post_init__()
        self.warm_up()

    def create_color_annotations(
        self,
        *,
        color: npt.NDArray,
        cas: CAS | None = None,
        collect_statistics: bool = True,
    ) -> None:
        """Default :meth:`ClusterColorAnalysis.create_color_annotations` to the behavior tree's current CAS."""
        super().create_color_annotations(
            cas=self.get_cas() if cas is None else cas,
            color=color,
            collect_statistics=collect_statistics,
        )

    def update(self) -> Status:
        """Record dominant colors for the CAS hypotheses."""
        start_timer = default_timer()
        succeeded = self.annotate_cluster_colors(
            output=self.get_annotator_output_struct(), cas=self.get_cas()
        )
        self.feedback_message = (
            f"Processing took {(default_timer() - start_timer):.4f}s"
        )
        return Status.SUCCESS if succeeded else Status.FAILURE
