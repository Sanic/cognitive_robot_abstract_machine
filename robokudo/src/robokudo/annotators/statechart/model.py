"""
Shared lifecycle for annotators that reuse a model across perception passes.
"""

from __future__ import annotations

# %% Imports

from abc import ABC, abstractmethod
from dataclasses import dataclass

from robokudo.annotators.statechart.frame_processing import ThreadedFrameProcessingNode

# %% Model lifetime


@dataclass(eq=False, repr=False, kw_only=True)
class ModelAnnotatorNode(ThreadedFrameProcessingNode, ABC):
    """
    Reuse a loaded model across perception passes.
    """

    def set_up(self) -> None:
        """
        Load the model at :meth:`ThreadedAnnotatorNode.set_up`.
        """
        super().set_up()
        self.prepare_model()

    @abstractmethod
    def prepare_model(self) -> None:
        """
        Load resources before the node starts accepting frames.
        """
