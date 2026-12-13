"""
Reconstruct object surfaces by integrating accepted camera frames.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.tsdf_annotator import TSDFReconstruction
from robokudo.statechart.nodes import ThreadedAnnotatorNode

if TYPE_CHECKING:
    from robokudo.cas import CAS

# %% Volume integration


@dataclass(eq=False, repr=False, kw_only=True)
class TSDFAnnotator(TSDFReconstruction, ThreadedAnnotatorNode):
    """
    Prepare masked observations and integrate them in the frame worker.
    """

    def annotate(self, *, cas: CAS) -> bool:
        return self.reconstruct_frame(
            cas=cas,
            output=self.get_annotator_output_struct(),
            annotation_source=type(self).__name__,
        )
