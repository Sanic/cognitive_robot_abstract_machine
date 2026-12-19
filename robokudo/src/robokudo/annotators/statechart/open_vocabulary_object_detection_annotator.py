"""
Detect text-specified classes and refine their image regions.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.open_vocabulary_object_detection_annotator import (
    OpenVocabularyDetectionModel,
)
from robokudo.statechart.nodes import ThreadedAnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

# %% Native model annotator


@dataclass(eq=False, repr=False, kw_only=True)
class OpenVocabularyObjectDetectionAnnotator(
    OpenVocabularyDetectionModel, ThreadedAnnotatorNode
):
    """
    Detect text-specified classes and refine their image regions.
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
        return self.annotate_text_detections(cas=cas, output=visualization_output)
