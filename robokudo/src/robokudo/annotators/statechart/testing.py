"""
Provide controllable test stages for native perception pipelines.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field
from time import sleep, time

from cramph.data_types import ObservationStateValue
from cramph.node import SucceedsOnObservingTrue

from robokudo.annotators.testing import ScopedParameters, mark_test_frame
from robokudo.cas import CAS, CASViews
from robokudo.statechart.nodes import (
    AnnotatorNode,
    PerceptionStatechartNode,
    ThreadedAnnotatorNode,
)
from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct

# %% Simulated stages


@dataclass(eq=False, repr=False, kw_only=True)
class SlowAnnotator(ThreadedAnnotatorNode):
    """
    Mark the camera image and simulate a delayed annotation.
    """

    sleep_duration_seconds: float = 1.0
    """
    Duration of the simulated calculation in the worker.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        visualization_output.set_image(
            img=mark_test_frame(color=cas.get(view_name=CASViews.COLOR_IMAGE))
        )
        sleep(self.sleep_duration_seconds)
        return True


@dataclass(eq=False, repr=False, kw_only=True)
class EmptyAnnotator(AnnotatorNode):
    """
    Publish the default blank image.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        visualization_output.set_image(img=visualization_output.image)
        return True


@dataclass(eq=False, repr=False, kw_only=True)
class FailingAnnotator(ThreadedAnnotatorNode):
    """
    Alternate between success and failure after a simulated delay.
    """

    sleep_duration_seconds: float = 0.5
    """
    Duration of the simulated calculation.
    """

    _passes_started: int = field(default=0, init=False)
    """
    Number of passes whose simulated work was started.
    """

    def on_start(self) -> None:
        """
        Choose the outcome for this start at :meth:`ThreadedAnnotatorNode.on_start`.
        """
        self._passes_started += 1
        super().on_start()

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        succeeded = self._passes_started % 2 == 1
        sleep(self.sleep_duration_seconds)
        return succeeded


@dataclass(eq=False, repr=False, kw_only=True)
class FakeCollectionReaderAnnotator(SucceedsOnObservingTrue, PerceptionStatechartNode):
    """
    Install a synthetic observation after a configurable number of ticks.
    """

    waiting_ticks: int = 3
    """
    Number of observations before synthetic acquisition succeeds.
    """

    _ticks_elapsed: int = field(default=0, init=False)
    """
    Number of observations in this pass.
    """

    def on_start(self) -> None:
        """
        Restart the tally at :meth:`PerceptionStatechartNode.on_start`.
        """
        super().on_start()
        self._ticks_elapsed = 0

    def on_tick(self) -> ObservationStateValue:
        """
        Install a synthetic CAS at :meth:`PerceptionStatechartNode.on_tick`.
        """
        self._ticks_elapsed += 1
        if self._ticks_elapsed < self.waiting_ticks:
            return ObservationStateValue.UNKNOWN
        cas = CAS()
        cas.percepts = [time()]
        self.find_perception_pipeline().replace_cas(cas=cas)
        return ObservationStateValue.TRUE


@dataclass(eq=False, repr=False, kw_only=True)
class ScopedAnnotator(AnnotatorNode):
    """
    Exercise selection of configured views and annotation types.
    """

    parameters: ScopedParameters = field(default_factory=ScopedParameters.from_defaults)
    """
    CAS views and annotation types to select.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        cas.select_analysis_data(analysis_scope=self.parameters.analysis_scope)
        return True
