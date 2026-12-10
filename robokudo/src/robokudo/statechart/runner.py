"""
Compile and step one native RoboKudo analysis engine.
"""

from __future__ import annotations

# %% Imports

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from cramph.context import StatechartContext
from cramph.data_types import LifeCycleValue
from cramph.executor import RealTimePacer, StatechartExecutor, TickingExecutorExtension
from cramph.statechart import Statechart
from typing_extensions import TYPE_CHECKING

from robokudo.statechart.nodes import AnnotatorNode, PerceptionPipeline
from robokudo.statechart.perception_context import PerceptionContext
from robokudo.statechart.visualization import PerceptionVisualizationContext

if TYPE_CHECKING:
    from cramph.executor import Executor
    from semantic_digital_twin.world import World

    from robokudo.io.camera_interface import CameraInterface

# %% Analysis engine contract


@dataclass(kw_only=True)
class StatechartEngine:
    """
    The entry pipeline and the cameras it and its nested pipelines may read.
    """

    pipeline: PerceptionPipeline
    """
    The root of one run, which may contain nested pipelines.
    """

    cameras: dict[str, CameraInterface]
    """
    Cameras exposed under the names used by pipelines.
    """


@dataclass(kw_only=True)
class StatechartAnalysisEngine(ABC):
    """
    An analysis engine loadable by the native RoboKudo command.
    """

    @abstractmethod
    def build(self, *, world: World) -> StatechartEngine:
        """
        Create fresh pipeline nodes and configure their camera interfaces.
        """


# %% Tick integration


@dataclass(kw_only=True)
class VisualizationExecutorExtension(TickingExecutorExtension):
    """
    Connects the viewers to a running perception chart.

    Registration at compile time lets windows open before the first frame arrives. The
    extension delivers input before each tick and publishes requested redraws after it
    settles.
    """

    visualization: PerceptionVisualizationContext
    """
    The context shared by the runner, stages and viewers.
    """

    def after_compile(self, *, executor: Executor) -> None:
        """
        Register compiled output targets after
        :meth:`~cramph.executor.ExecutorExtension.after_compile`.
        """
        self.visualization.sync_pipelines(
            pipelines=executor.statechart.get_nodes_by_type(
                node_type=PerceptionPipeline
            ),
            annotators=executor.statechart.get_nodes_by_type(node_type=AnnotatorNode),
        )

    def before_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Deliver queued input at
        :meth:`~cramph.executor.TickingExecutorExtension.before_tick`.
        """
        self.visualization.deliver_inputs()

    def after_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Publish pending redraws at
        :meth:`~cramph.executor.TickingExecutorExtension.after_tick`.
        """
        self.visualization.publish_pending()


@dataclass(kw_only=True)
class StatechartRunner:
    """
    Compile and tick one native analysis engine.

    It starts another pipeline run automatically in continuous mode or after a trigger
    in manual mode.
    """

    world: World
    """
    The world which camera and perception stages use.
    """

    engine: StatechartEngine
    """
    Entry pipeline and available cameras.
    """

    visualization: PerceptionVisualizationContext = field(
        default_factory=PerceptionVisualizationContext
    )
    """
    Visualization handoff for this runner.
    """

    tick_rate: float = 5.0
    """
    Number of statechart ticks per second when paced.
    """

    continuous: bool = True
    """
    Whether terminal entry pipelines run again without a trigger.
    """

    statechart: Statechart = field(init=False)
    """
    The chart containing the engine's entry pipeline.
    """

    executor: StatechartExecutor = field(init=False)
    """
    The executor driving state and extension callbacks.
    """

    _restart_requested: bool = field(default=False, init=False)
    """
    A trigger waiting for the current entry run to finish.
    """

    _started: bool = field(default=False, init=False)
    """
    Whether compilation completed and cleanup is owed.
    """

    def start(self) -> None:
        """
        Compile the engine and include the output of the implicit first tick.
        """
        context = StatechartContext(world=self.world, tick_duration=1 / self.tick_rate)
        context.add_extension(
            extension=PerceptionContext(camera_interfaces=self.engine.cameras)
        )
        context.add_extension(extension=self.visualization)
        self.statechart = Statechart(context=context)
        self.statechart.add_node(node=self.engine.pipeline)
        self.executor = StatechartExecutor(
            context=context,
            extensions=[
                VisualizationExecutorExtension(visualization=self.visualization)
            ],
            pacer=RealTimePacer(),
        )
        self.executor.compile(statechart=self.statechart)
        self._started = True
        self.visualization.publish_pending()

    def tick(self) -> None:
        """
        Advance the chart, restarting the entry when its policy permits.
        """
        pipeline = self.engine.pipeline
        self._restart_requested |= bool(self.visualization.take_triggers())
        if self.statechart.is_ended():
            return
        if pipeline.life_cycle_state in LifeCycleValue.terminal_states() and (
            self._restart_requested or self.continuous
        ):
            self.statechart.request_reset(node=pipeline)
            self._restart_requested = False
        self.executor.tick()

    def close(self) -> None:
        """
        Release compiled chart resources at most once.
        """
        if self._started:
            self._started = False
            self.executor.finish_run()
