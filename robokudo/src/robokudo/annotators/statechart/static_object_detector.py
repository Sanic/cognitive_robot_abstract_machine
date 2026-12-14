"""
Detect instances of objects whose geometry and placement are known.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.static_object_detector import StaticObjectDetection
from robokudo.statechart.nodes import ThreadedAnnotatorNode

if TYPE_CHECKING:
    from semantic_digital_twin.world import World

    from robokudo.cas import CAS

# %% Native annotator


@dataclass(eq=False, repr=False, kw_only=True)
class StaticObjectDetectorAnnotator(StaticObjectDetection, ThreadedAnnotatorNode):
    """
    Detect instances of objects whose geometry and placement are known.
    """

    @property
    def world(self) -> World:
        """
        World containing the known objects this detector looks for.
        """
        return self.context.world

    def annotate(self, *, cas: CAS) -> bool:
        return self.detect_known_objects(cas=cas)
