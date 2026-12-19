"""Color histogram analysis for object hypotheses.

This module provides an annotator for:

* Calculating 2D color histograms for object hypotheses
* Analyzing hue and saturation distributions
* Supporting masked ROI analysis
* Optional visualization of histogram plots

The module uses:

* HSV color space for analysis
* 2D histograms for hue-saturation distributions
* Matplotlib for optional visualization

.. note::
   Histogram plotting is optional and can be disabled for performance.
"""

# %% Imports
from __future__ import annotations

import copy
import logging
import math
from dataclasses import dataclass, field
from timeit import default_timer

import cv2
import numpy as np

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from py_trees.common import Status
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.core import BaseAnnotator
from robokudo.cas import CASViews
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
from robokudo.datastructures.annotator_parameters import AnnotatorParameters
from robokudo.types.annotation import ColorHistogram
from robokudo.types.scene import ObjectHypothesis

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS
    import numpy.typing as npt

logger = logging.getLogger(__name__)


# %% ClusterColorHistogram parameters


@dataclass(kw_only=True)
class ClusterColorHistogramParameters(AnnotatorParameters):
    """Parameters for configuring histogram calculation."""

    histogram_columns: int = 16
    """Number of histogram columns (hue bins)"""

    histogram_rows: int = 16
    """Number of histogram rows (saturation bins)"""

    generate_plot_output: bool = False
    """Whether to generate histogram plots. Plotting takes a lot of time in matplotlib (200-500ms)"""


# %% ClusterColorHistogram descriptor


@dataclass(kw_only=True)
class ClusterColorHistogramDescriptor(
    AnnotatorDescriptor[ClusterColorHistogramParameters]
):
    """Declarative configuration of :class:`ClusterColorHistogramAnnotator`."""

    parameters: ClusterColorHistogramParameters = field(
        default_factory=ClusterColorHistogramParameters.from_defaults
    )
    """Effective settings initialized from application and annotator defaults."""


# %% ClusterColorHistogram annotator


@dataclass(kw_only=True, eq=False)
class ClusterColorHistograms:
    """Calculate hue and saturation histograms for object regions."""

    descriptor: ClusterColorHistogramDescriptor = field(
        default_factory=ClusterColorHistogramDescriptor, repr=False
    )
    """Effective configuration shared by the two execution backends."""

    def annotate_color_histograms(
        self, *, output: AnnotatorOutputStruct, cas: CAS
    ) -> bool:
        """Calculate hue and saturation histograms for object regions."""

        cloud = cas.get(view_name=CASViews.CLOUD)
        color = cas.get(view_name=CASViews.COLOR_IMAGE)

        visualization_img = self.create_color_histogram_annotations(
            cas=cas, color=color
        )

        if visualization_img is None:  # no plots have been generated?
            visualization_img = copy.deepcopy(color)

        # 3D Visualization
        vis_geometries = [
            {"name": "Cloud", "geometry": cloud},
        ]

        output.set_geometries(geometries=vis_geometries)
        output.set_image(img=visualization_img)

        return True

    def create_color_histogram_annotations(
        self, *, cas: CAS | None = None, color: npt.NDArray
    ) -> npt.NDArray | None:
        """Calculate 2D color histograms for object hypotheses.

        For each object hypothesis with a valid ROI mask:

        * Extracts color image region and mask
        * Converts to HSV color space
        * Calculates 2D histogram of hue and saturation
        * Normalizes histogram distribution
        * Creates histogram annotation
        * Optionally generates visualization plot

        :param color: Input color image
        :return: Combined histogram plot image if enabled, None otherwise
        """
        if cas is None:
            cas = self.get_cas()
        # Iterate over everything that is a Object hypothesis and calculate the colors
        cluster_index = 0

        object_hypotheses = cas.filter_annotations_by_type(
            type_to_include=ObjectHypothesis
        )
        if not object_hypotheses:
            return None

        canvas = None
        if self.descriptor.parameters.generate_plot_output:
            plot_columns = 3
            cluster_count = len(object_hypotheses)
            figure = Figure()
            canvas = FigureCanvasAgg(figure)
            axes = figure.subplots(
                nrows=math.ceil(cluster_count / plot_columns), ncols=plot_columns
            )
            figure.tight_layout()
            axes1d = axes.ravel()

        for object_hypothesis in object_hypotheses:
            if object_hypothesis.roi.mask is None:
                continue

            roi = object_hypothesis.roi.roi

            cluster_color_img = color[
                roi.pos.y : roi.pos.y + roi.height, roi.pos.x : roi.pos.x + roi.width
            ]

            cluster_mask = object_hypothesis.roi.mask

            color_height, color_width, color_dim = cluster_color_img.shape
            mask_height, mask_width = cluster_mask.shape

            assert color_height == mask_height
            assert color_width == mask_width

            # Convert to HSV_FULL. FULL is important, # because otherwise you just get H=0...180
            cluster_hsv_color_img = cv2.cvtColor(
                cluster_color_img, cv2.COLOR_BGR2HSV_FULL
            )

            # Generate the actual histogram
            hist_size = [
                self.descriptor.parameters.histogram_columns,
                self.descriptor.parameters.histogram_rows,
            ]
            histogram_2d = cv2.calcHist(
                [cluster_hsv_color_img],
                [0, 1],
                cluster_mask,
                histSize=hist_size,
                ranges=[0, 256, 0, 256],
            )
            normalized_histogram2d = histogram_2d / histogram_2d.sum()

            color_histogram_annotation = ColorHistogram()
            color_histogram_annotation.normalized = True
            color_histogram_annotation.hist = normalized_histogram2d
            object_hypothesis.annotations.append(color_histogram_annotation)

            # Add the histogram to the plot if desired
            if canvas is not None:
                axes1d[cluster_index].imshow(
                    normalized_histogram2d, interpolation="nearest"
                )
                axes1d[cluster_index].set_title(
                    f"HS(V) hist cluster={cluster_index}", fontdict={"fontsize": 8}
                )
                axes1d[cluster_index].set_ylabel("sat")
                axes1d[cluster_index].set_xlabel("hue")

            cluster_index += 1

        # Draw the final result containing all plots if desired
        if canvas is not None:
            canvas.draw()
            return cv2.cvtColor(np.asarray(canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)

        return None


# %% Behavior-tree lifecycle


@dataclass(kw_only=True, eq=False)
class ClusterColorHistogramAnnotator(
    ClusterColorHistograms, BaseAnnotator[ClusterColorHistogramDescriptor]
):
    """Calculate hue and saturation histograms for object regions."""

    def update(self) -> Status:
        """Record color histograms for the CAS hypotheses."""
        start_timer = default_timer()
        succeeded = self.annotate_color_histograms(
            output=self.get_annotator_output_struct(), cas=self.get_cas()
        )
        self.feedback_message = (
            f"Processing took {(default_timer() - start_timer):.4f}s"
        )
        return Status.SUCCESS if succeeded else Status.FAILURE
