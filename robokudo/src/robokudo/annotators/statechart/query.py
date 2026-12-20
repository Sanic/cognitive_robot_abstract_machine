"""
Exchange perception goals and results with the host without a blackboard.
"""

from __future__ import annotations

# %% Imports

from _thread import RLock
from dataclasses import dataclass, field
from queue import Queue
from collections import OrderedDict
from threading import Event

from cramph.data_types import ObservationStateValue
from cramph.node import (
    FailsOnObservingFalse,
    SucceedsOnObservingTrue,
)
from robokudo_msgs.action import Query
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.query import QueryResultConversion, build_example_reply
from robokudo.statechart.query_gate import QueryGate
from robokudo.statechart.query_action_server import StatechartQueryActionServer
from robokudo.statechart.nodes import (
    AnnotatorNode,
    PerceptionStatechartNode,
)

if TYPE_CHECKING:
    from rclpy.node import Node
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

# %% Per-goal state


@dataclass(kw_only=True, eq=False)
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

    requests: OrderedDict[QueryRequest, None] = field(default_factory=OrderedDict)
    """
    Waiting goals in arrival order, removable by request identity during cancellation.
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

    def submit_goal(self, *, goal: Query.Goal) -> QueryRequest:
        """
        Allocate a reply channel for a newly accepted ROS goal and enqueue it.
        """
        request = QueryRequest(goal=goal)
        self.submit(request=request)
        return request

    def submit(self, *, request: QueryRequest) -> None:
        """
        Enqueue a host request or resolve it if the chart has closed.
        """
        with self._lock:
            if self.accepting_requests:
                self.requests[request] = None
                return
            request.retire()

    def cancel(self, *, request: QueryRequest) -> bool:
        """
        Cancel a waiting goal immediately or ask the active pass to stop.
        """
        with self._lock:
            if self.active_request is not request and request not in self.requests:
                return False
            request.cancellation.set()
            if self.active_request is not request:
                self.requests.pop(request, None)
                request.cancelled.set()
            return True

    def claim(self) -> bool:
        """
        Expose a pending request to the chart, skipping a cancelled request.
        """
        with self._lock:
            if self.active_request is not None:
                return not self.acknowledge_cancellation()
            while self.requests:
                request, _ = self.requests.popitem(last=False)
                if request.cancellation.is_set():
                    request.cancelled.set()
                    continue
                self.active_request = request
                return True
            return False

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
            for request in self.requests:
                request.retire()
            self.requests.clear()


# %% Query statechart nodes


@dataclass(eq=False, repr=False, kw_only=True)
class QueryAnnotator(QueryGate):
    """
    Wait for a perception goal before acquiring its frame.
    """

    def open_action_server(self, *, node: Node) -> StatechartQueryActionServer:
        return StatechartQueryActionServer(node=node, queries=self.queries)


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

    return_code: ObservationStateValue = ObservationStateValue.UNKNOWN
    """
    Configured observation while the counter is below its limit.
    """

    current_count: int = field(default=0, init=False)
    """
    Counter reported in the next feedback message.
    """

    def on_start(self) -> None:
        """
        Start each request at zero in :meth:`PerceptionStatechartNode.on_start`.
        """
        super().on_start()
        self.current_count = 0

    def on_tick(self) -> ObservationStateValue:
        """
        Send a progress count at :meth:`PerceptionStatechartNode.on_tick`.
        """
        if not self.queries.send_feedback(text=f"Count: {self.current_count}"):
            return ObservationStateValue.FALSE
        self.current_count += 1
        if self.current_count > self.count_until:
            return ObservationStateValue.TRUE
        return self.return_code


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
