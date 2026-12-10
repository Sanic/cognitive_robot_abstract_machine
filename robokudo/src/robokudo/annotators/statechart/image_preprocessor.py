"""
Reconstruct a colored point cloud from a calibrated depth acquisition.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.image_preprocessor import (
    ImagePreprocessorParameters,
    RGBDPointCloudBuilder,
)
from robokudo.statechart.nodes import AnnotatorNode

if TYPE_CHECKING:
    from robokudo.cas import CAS

# %% Image preprocessor


@dataclass(eq=False, repr=False, kw_only=True)
class ImagePreprocessorAnnotator(AnnotatorNode):
    """
    Show the color image and reconstruct its geometry from depth.
    """

    parameters: ImagePreprocessorParameters = field(
        default_factory=ImagePreprocessorParameters.from_defaults
    )
    """
    Settings for constructing the cloud in camera coordinates.
    """

    def annotate(self, *, cas: CAS) -> bool:
        frame = RGBDPointCloudBuilder(
            depth_truncation=self.parameters.depth_truncation
        ).populate_cas(cas=cas)
        output = self.get_annotator_output_struct()
        output.set_image(img=frame.color)
        output.set_geometries(geometries=frame.cloud)
        return True
