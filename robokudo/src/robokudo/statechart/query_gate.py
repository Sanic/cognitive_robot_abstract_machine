"""
Discover query gates and interrupt cancelled passes without loading ROS action types.
"""

from __future__ import annotations

# %% Imports
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from cramph.data_types import LifeCycleValue, ObservationStateValue
from cramph.executor import TickingExecutorExtension
from cramph.node import EndedByOwner, StatechartNode, SucceedsOnObservingTrue
from krrood.symbolic_math.symbolic_math import logic_or
from typing_extensions import TYPE_CHECKING

from robokudo.statechart.nodes import (
    AnnotatorNode,
    PerceptionStatechartNode,
    ThreadedAnnotatorNode,
)
from robokudo.statechart.exceptions import MultipleStatechartQueryQueues

if TYPE_CHECKING:
    from cramph.executor import Executor, StatechartExecutor
    from cramph.statechart import Statechart
    from rclpy.node import Node

    from robokudo.annotators.statechart.query import PerceptionQueries
    from robokudo.statechart.nodes import PerceptionPipeline
    from robokudo.statechart.query_action_server import StatechartQueryActionServer

# %% Request lifecycle


@dataclass(eq=False, repr=False, kw_only=True)
class QueryGate(SucceedsOnObservingTrue, PerceptionStatechartNode, ABC):
    """
    Wait for a query before acquiring its frame.
    """

    queries: PerceptionQueries
    """
    Request state shared with the host and the remaining query nodes.
    """

    @abstractmethod
    def open_action_server(self, *, node: Node) -> StatechartQueryActionServer:
        """
        Serve the shared queue on the standalone process's ROS node.
        """

    def register_cancellation(
        self, *, statechart: Statechart
    ) -> QueryCancellationMonitor:
        """
        Interrupt the enclosing pipeline when its caller cancels an active request.

        Keep any interruption conditions set by the analysis engine.
        """
        pipeline = self.find_perception_pipeline()
        cancellation = QueryCancellationMonitor(queries=self.queries, pipeline=pipeline)
        statechart.add_node(node=cancellation)
        pipeline.interrupt_condition = logic_or(
            pipeline.interrupt_condition, cancellation.observes_true
        )
        return cancellation

    def on_tick(self) -> ObservationStateValue:
        """
        Claim a goal at :meth:`PerceptionStatechartNode.on_tick`.
        """
        if self.queries.claim():
            return ObservationStateValue.TRUE
        return ObservationStateValue.UNKNOWN

    def on_reset(self) -> None:
        """
        Retire the old goal at :meth:`PerceptionStatechartNode.on_reset`.
        """
        self.queries.retire_request()
        super().on_reset()

    def cleanup(self) -> None:
        """
        Resolve active and queued goals at :meth:`PerceptionStatechartNode.cleanup`.
        """
        self.queries.shutdown()
        super().cleanup()


@dataclass(kw_only=True, eq=False, repr=False)
class QueryCancellationMonitor(EndedByOwner, StatechartNode):
    """
    Interrupt a query's pipeline once its running workers have returned.
    """

    queries: PerceptionQueries
    """
    Active request and its cancellation signal.
    """

    pipeline: PerceptionPipeline
    """
    Pipeline that must stop before a new request can use its resources.
    """

    @property
    def cancellation_requested(self) -> bool:
        """
        Whether the caller of the current pass has requested cancellation.
        """
        request = self.queries.active_request
        return request is not None and request.cancellation.is_set()

    def on_tick(self) -> ObservationStateValue:
        """
        Acknowledge cancellation at :meth:`StatechartNode.on_tick` once the workers
        finish.
        """
        if not self.cancellation_requested:
            return ObservationStateValue.FALSE
        if any(
            isinstance(node, ThreadedAnnotatorNode)
            and node.life_cycle_state in (LifeCycleValue.RUNNING, LifeCycleValue.PAUSED)
            and not node.has_finished
            for node in self.pipeline.descendants
        ):
            return ObservationStateValue.FALSE
        self.queries.acknowledge_cancellation()
        return ObservationStateValue.TRUE


# %% Perception queries


@dataclass(kw_only=True)
class QueryExecutorExtension(TickingExecutorExtension):
    """
    Connect the expanded chart's query annotators to a single request queue.

    Each enclosing pipeline can be interrupted when its active request is cancelled.
    """

    gate: QueryGate | None = field(default=None, init=False)
    """
    Entry that opens the shared action server when the host requests it.
    """

    monitors: list[QueryCancellationMonitor] = field(default_factory=list, init=False)
    """
    Cancellation observations needed before each chart tick.
    """

    def before_compile(self, *, executor: Executor) -> None:
        """
        Register cancellation monitors at :meth:`ExecutorExtension.before_compile`.

        :raises MultipleStatechartQueryQueues: Query annotators use different queues.
        """
        self.gate = None
        self.monitors.clear()
        statechart = executor.statechart
        annotators = statechart.get_nodes_by_type(node_type=QueryGate)
        if not annotators:
            return
        queries = annotators[0].queries
        if any(annotator.queries is not queries for annotator in annotators):
            raise MultipleStatechartQueryQueues()
        for annotator in annotators:
            self.monitors.append(annotator.register_cancellation(statechart=statechart))
        self.gate = annotators[0]

    def before_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Expose pending cancellation in :meth:`TickingExecutorExtension.before_tick`
        before synchronous work runs.
        """
        for monitor in self.monitors:
            if not monitor.cancellation_requested:
                continue
            # Running nodes receive on_tick before interruption conditions settle.
            # Reset pending synchronous work but let in-flight workers finish normally.
            for node in monitor.pipeline.descendants:
                if (
                    isinstance(node, AnnotatorNode)
                    and not isinstance(node, ThreadedAnnotatorNode)
                    and node.life_cycle_state == LifeCycleValue.RUNNING
                ):
                    executor.statechart.request_reset(node=node)
