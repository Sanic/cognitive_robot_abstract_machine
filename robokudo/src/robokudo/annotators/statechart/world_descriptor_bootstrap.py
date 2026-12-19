"""
Merge an analysis engine's world descriptor into its live perception world.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from cramph.data_types import ObservationStateValue
from cramph.node import FailsOnObservingFalse, SucceedsOnObservingTrue
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.world_descriptor_bootstrap import WorldDescriptorAugmentation
from robokudo.statechart.nodes import PerceptionStatechartNode

if TYPE_CHECKING:
    from semantic_digital_twin.world import World

# %% World augmentation


@dataclass(eq=False, repr=False, kw_only=True)
class WorldDescriptorBootstrapAnnotator(
    WorldDescriptorAugmentation,
    SucceedsOnObservingTrue,
    FailsOnObservingFalse,
    PerceptionStatechartNode,
):
    """
    Install world resources before the pipeline acquires its first frame.
    """

    @property
    def world(self) -> World:
        """
        The live instance to which the descriptor is added.
        """
        return self.context.world

    def on_tick(self) -> ObservationStateValue:
        """
        Install the descriptor at :meth:`PerceptionStatechartNode.on_tick`.
        """
        self.process_world()
        return ObservationStateValue.TRUE
