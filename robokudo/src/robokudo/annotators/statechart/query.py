"""
Exchange perception goals and results with the host without a blackboard.
"""

from __future__ import annotations

# %% Imports

from _thread import RLock
from dataclasses import dataclass, field
from queue import Queue
from threading import Event

from cramph.data_types import LifeCycleValue, ObservationStateValue
from cramph.node import (
    EndedByOwner,
    FailsOnObservingFalse,
    StatechartNode,
    SucceedsOnObservingTrue,
)
from krrood.symbolic_math.symbolic_math import logic_or
from py_trees.common import Status
from robokudo_msgs.action import Query
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.query import QueryResultConversion, build_example_reply
from robokudo.statechart.nodes import (
    AnnotatorNode,
    PerceptionStatechartNode,
    ThreadedAnnotatorNode,
)

if TYPE_CHECKING:
    from cramph.statechart import Statechart
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS
    from robokudo.statechart.nodes import PerceptionPipeline

# %% Per-goal state


@dataclass(kw_only=True)
class QueryRequest:
    """
    One goal with its own cancellation, feedback, and response channels.
    """

    goal: Query.Goal
    """
    Requested object and filters.
    """

    cancellation: Event = field(default_factory=Event)
    """
    Cancellation requested by the client.
    """

    cancelled: Event = field(default_factory=Event)
    """
    Cancellation acknowledged by the statechart.
    """

    failed: Event = field(default_factory=Event)
    """
    The request was retired without a result or cancellation.
    """

    feedback: Queue[Query.Feedback] = field(default_factory=Queue)
    """
    Feedback published while this request is active.
    """

    results: Queue[Query.Result] = field(default_factory=Queue)
    """
    Result generated for this request.
    """

    def retire(self) -> None:
        """
        Acknowledge a pending cancellation or signal that the request failed.
        """
        if self.cancellation.is_set():
            self.cancelled.set()
            return
        self.failed.set()


@dataclass(kw_only=True)
class PerceptionQueries:
    """
    Receive requests from a host and manage one active request on the tick thread.
    """

    requests: Queue[QueryRequest] = field(default_factory=Queue)
    """
    Requests waiting for an entry pass.
    """

    active_request: QueryRequest | None = field(default=None, init=False)
    """
    The request claimed for the current pass.
    """

    _lock: RLock = field(default_factory=RLock, init=False, repr=False)
    """
    Synchronize ROS submissions and cancellations with goal transitions.
    """

    _closed: Event = field(default_factory=Event, init=False, repr=False)
    """
    Set once the chart has stopped accepting requests.
    """

    @property
    def accepting_requests(self) -> bool:
        """
        Whether the chart can still accept a goal from the host.
        """
        return not self._closed.is_set()

    def submit(self, *, request: QueryRequest) -> None:
        """
        Enqueue a host request or resolve it if the chart has closed.
        """
        with self._lock:
            if self.accepting_requests:
                self.requests.put(request)
                return
            request.retire()

    def cancel(self, *, request: QueryRequest) -> bool:
        """
        Cancel a waiting goal immediately or ask the active pass to stop.
        """
        with self._lock:
            if request.failed.is_set() or not request.results.empty():
                return False
            request.cancellation.set()
            if self.active_request is not request:
                request.cancelled.set()
            return True

    def claim(self) -> bool:
        """
        Expose a pending request to the chart, skipping a cancelled request.
        """
        with self._lock:
            if self.active_request is not None:
                return not self.acknowledge_cancellation()
            if self.requests.empty():
                return False
            request = self.requests.get_nowait()
            if request.cancellation.is_set():
                request.cancelled.set()
                return False
            self.active_request = request
            return True

    def send_feedback(self, *, text: str) -> bool:
        """
        Publish progress while the request is current.
        """
        request = self.active_request
        if request is None:
            return False
        if self.acknowledge_cancellation():
            return False
        feedback = Query.Feedback()
        feedback.feedback = text
        request.feedback.put(feedback)
        return True

    def acknowledge_cancellation(self) -> bool:
        """
        Release a cancelled request and wake its transport waiter.
        """
        with self._lock:
            request = self.active_request
            if request is None or not request.cancellation.is_set():
                return False
            self.active_request = None
            request.cancelled.set()
            return True

    def send_result(self, *, result: Query.Result) -> bool:
        """
        Deliver a result solely to the request that is still active.
        """
        with self._lock:
            request = self.active_request
            if request is None or self.acknowledge_cancellation():
                return False
            self.active_request = None
            request.results.put(result)
            return True

    def retire_request(self) -> None:
        """
        Complete the active goal before the chart discards its pass.
        """
        with self._lock:
            request = self.active_request
            if request is not None:
                self.active_request = None
                request.retire()

    def shutdown(self) -> None:
        """
        Complete all requests still outstanding when the chart closes.
        """
        with self._lock:
            self._closed.set()
            self.retire_request()
            while not self.requests.empty():
                self.requests.get_nowait().retire()


# %% Query statechart nodes


@dataclass(eq=False, repr=False, kw_only=True)
class QueryAnnotator(SucceedsOnObservingTrue, PerceptionStatechartNode):
    """
    Wait for a query before acquiring its frame.
    """

    queries: PerceptionQueries
    """
    Request state shared with the host and the remaining query nodes.
    """

    def register_cancellation(self, *, statechart: Statechart) -> None:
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

    def on_tick(self) -> ObservationStateValue:
        """
        Observe cancellation at a safe boundary in :meth:`StatechartNode.on_tick`.
        """
        request = self.queries.active_request
        if request is None or not request.cancellation.is_set():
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


@dataclass(eq=False, repr=False, kw_only=True)
class AttachQuery(AnnotatorNode):
    """
    Attach the active request to a newly acquired CAS.
    """

    queries: PerceptionQueries
    """
    Request whose goal is attached to the current CAS.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        request = self.queries.active_request
        if request is None or self.queries.acknowledge_cancellation():
            return False
        cas.query = request.goal
        return True


@dataclass(eq=False, repr=False, kw_only=True)
class QueryFeedback(
    SucceedsOnObservingTrue, FailsOnObservingFalse, PerceptionStatechartNode
):
    """
    Send fixed text to the active request.
    """

    queries: PerceptionQueries
    """
    Request state shared with the host.
    """

    feedback_text: str = ""
    """
    Progress message for this stage.
    """

    def on_tick(self) -> ObservationStateValue:
        """
        Send feedback at :meth:`PerceptionStatechartNode.on_tick`.
        """
        return AnnotatorNode.outcome_observation(
            succeeded=self.queries.send_feedback(text=self.feedback_text)
        )


@dataclass(eq=False, repr=False, kw_only=True)
class QueryFeedbackAndCount(
    SucceedsOnObservingTrue, FailsOnObservingFalse, PerceptionStatechartNode
):
    """
    Send counter feedback on each tick until a test pass completes.
    """

    queries: PerceptionQueries
    """
    Request state shared with the host.
    """

    count_until: int = 20
    """
    Number of intermediate counts before success.
    """

    return_code: Status = Status.RUNNING
    """
    Configured observation while the counter is below its limit.
    """

    current_count: int = field(default=0, init=False)
    """
    Counter reported in the next feedback message.
    """

    def on_tick(self) -> ObservationStateValue:
        """
        Send a progress count at :meth:`PerceptionStatechartNode.on_tick`.
        """
        if not self.queries.send_feedback(text=f"Count: {self.current_count}"):
            return ObservationStateValue.FALSE
        self.current_count += 1
        if self.current_count > self.count_until:
            self.current_count = 0
            return ObservationStateValue.TRUE
        if self.return_code is Status.SUCCESS:
            return ObservationStateValue.TRUE
        if self.return_code is Status.FAILURE:
            return ObservationStateValue.FALSE
        return ObservationStateValue.UNKNOWN


@dataclass(eq=False, repr=False, kw_only=True)
class QueryReply(
    SucceedsOnObservingTrue, FailsOnObservingFalse, PerceptionStatechartNode
):
    """
    Send the example object pose to the active query client.
    """

    queries: PerceptionQueries
    """
    Request state shared with the host.
    """

    def on_tick(self) -> ObservationStateValue:
        """
        Send the example reply at :meth:`PerceptionStatechartNode.on_tick`.
        """
        return AnnotatorNode.outcome_observation(
            succeeded=self.queries.send_result(result=build_example_reply())
        )


@dataclass(eq=False, repr=False, kw_only=True)
class GenerateQueryResult(QueryResultConversion, AnnotatorNode):
    """
    Build a response to the claimed request from the CAS annotations.
    """

    queries: PerceptionQueries
    """
    Request state shared with the host.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        if self.queries.acknowledge_cancellation():
            return False
        return self.queries.send_result(result=self.build_result(cas=cas))
