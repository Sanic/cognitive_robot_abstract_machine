"""
Pause a pipeline sequence until its host signals that it may continue.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field
from threading import Event

from cramph.data_types import ObservationStateValue
from cramph.node import SucceedsOnObservingTrue

from robokudo.statechart.nodes import PerceptionStatechartNode

# %% Run gate


@dataclass(eq=False, repr=False, kw_only=True)
class PipelineTrigger(SucceedsOnObservingTrue, PerceptionStatechartNode):
    """
    Consume one explicit trigger before the pipeline moves past this node.
    """

    _trigger: Event = field(default_factory=Event, init=False, repr=False)
    """
    Request from an external action or application callback.
    """

    def trigger(self) -> None:
        """
        Allow the pending pass to continue on its next tick.
        """
        self._trigger.set()

    def on_tick(self) -> ObservationStateValue:
        """
        Consume the trigger at :meth:`PerceptionStatechartNode.on_tick`.
        """
        if not self._trigger.is_set():
            return ObservationStateValue.UNKNOWN
        self._trigger.clear()
        return ObservationStateValue.TRUE
