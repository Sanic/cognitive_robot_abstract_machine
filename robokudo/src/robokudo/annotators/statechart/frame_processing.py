"""
Run shared frame operations using the native annotator lifecycle.
"""

from __future__ import annotations

# %% Imports

from abc import ABC, abstractmethod
from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from robokudo.statechart.nodes import AnnotatorNode, ThreadedAnnotatorNode

if TYPE_CHECKING:
    from semantic_digital_twin.world import World

    from robokudo.cas import CAS


# %% Frame access


@dataclass(eq=False, repr=False, kw_only=True)
class FrameProcessingNode(AnnotatorNode, ABC):
    """
    Provide frame and world access to a shared synchronous operation.
    """

    @property
    def world(self) -> World:
        """
        World into which the current pipeline perceives.
        """
        return self.context.world

    @abstractmethod
    def process_frame(self, *, cas: CAS) -> bool:
        """
        Update the frame and report whether it can proceed.
        """

    def annotate(self, *, cas: CAS) -> bool:
        return self.process_frame(cas=cas)


@dataclass(eq=False, repr=False, kw_only=True)
class ThreadedFrameProcessingNode(ThreadedAnnotatorNode, ABC):
    """
    Run a shared operation on the CAS captured for this invocation.
    """

    @property
    def world(self) -> World:
        """
        World into which the current pipeline perceives.
        """
        return self.context.world

    @abstractmethod
    def process_frame(self, *, cas: CAS) -> bool:
        """
        Update the worker's frame and report whether it can proceed.
        """

    def annotate(self, *, cas: CAS) -> bool:
        return self.process_frame(cas=cas)
