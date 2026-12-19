"""
Detect and classify objects in a camera frame using the configured RF-DETR model.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.rfdetr_annotator import RFDETRDetectionModel
from robokudo.statechart.nodes import ThreadedAnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

# %% Native model annotator


@dataclass(eq=False, repr=False, kw_only=True)
class RFDETRAnnotator(RFDETRDetectionModel, ThreadedAnnotatorNode):
    """
    Detect and classify objects in a camera frame using the configured RF-DETR model.
    """

    def set_up(self) -> None:
        """
        Prepare the model at :meth:`ThreadedAnnotatorNode.set_up`.
        """
        super().set_up()
        self.prepare_model()

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        return self.annotate_detections(cas=cas, output=visualization_output)
