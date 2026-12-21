"""
Serve the RoboKudo ROS query action for a statechart.
"""

from __future__ import annotations

# %% Imports

from contextlib import ExitStack
from dataclasses import dataclass, field
from threading import Event, Lock

from krrood.patterns.called_positionally import called_positionally
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.clock import Clock, ClockType
from robokudo_msgs.action import Query
from robokudo.annotators.query import QueryTermination
from typing_extensions import TYPE_CHECKING


if TYPE_CHECKING:
    from _thread import LockType

    from rclpy.action.server import ServerGoalHandle
    from rclpy.node import Node
    from rclpy.timer import Timer

    from robokudo.annotators.statechart.query import PerceptionQueries, QueryRequest


# %% Goal delivery


@dataclass(kw_only=True)
class RosQueryGoal:
    """
    Forward a chart request's feedback and terminal outcome to its ROS goal handle.
    """

    handle: ServerGoalHandle
    """
    ROS goal whose result and feedback are published by this binding.
    """

    request: QueryRequest
    """
    Chart request created from the accepted goal.
    """

    def publish_updates(self) -> bool:
        """
        Publish available updates and report whether the goal has ended.
        """
        if not self.handle.is_cancel_requested:
            while not self.request.feedback.empty():
                self.handle.publish_feedback(self.request.feedback.get_nowait())
        if self.request.cancelled.is_set():
            self.handle.canceled(
                response=Query.Result(text_result=QueryTermination.CANCELLED)
            )
            return True
        if self.request.failed.is_set():
            self.handle.abort(
                response=Query.Result(text_result=QueryTermination.ABORTED)
            )
            return True
        if self.request.results.empty():
            return False
        self.handle.succeed(response=self.request.results.get_nowait())
        return True


# %% ROS action server


@dataclass(kw_only=True)
class StatechartQueryActionServer:
    """
    Accept ROS goals for a chart and deliver its replies on a spinning ROS node.
    """

    node: Node
    """
    Borrowed node that the process serves on its single-threaded ROS executor.
    """

    queries: PerceptionQueries
    """
    Request queue shared by the entry pipeline's query stages.
    """

    action_name: str = "/robokudo/query"
    """
    Action endpoint used by RoboKudo clients.
    """

    update_period_seconds: float = 1 / 50
    """
    Seconds between checks for ROS feedback and results.
    """

    _server: ActionServer = field(init=False, repr=False)
    """
    ROS interface owned by this adapter.
    """

    _updates: Timer = field(init=False, repr=False)
    """
    ROS timer that forwards responses even when the chart is waiting.
    """

    _goals: dict[bytes, RosQueryGoal] = field(default_factory=dict, init=False)
    """
    Goals that the ROS executor has accepted and has yet to complete.
    """

    _closing: Event = field(default_factory=Event, init=False, repr=False)
    """
    Request from the process to release the server after the final replies.
    """

    _closed: Event = field(default_factory=Event, init=False, repr=False)
    """
    Set once the ROS entities have been released.
    """

    _close_lock: LockType = field(default_factory=Lock, init=False, repr=False)
    """
    Keep resource release idempotent if the executor stops responding.
    """

    def __post_init__(self) -> None:
        """
        Open the action endpoint and start forwarding responses on the ROS node.
        """
        with ExitStack() as cleanup:
            self._server = ActionServer(
                self.node,
                Query,
                self.action_name,
                goal_callback=self._accept_request,
                handle_accepted_callback=self._start_goal,
                cancel_callback=self._cancel_goal,
            )
            cleanup.callback(self._server.destroy)
            self._updates = self.node.create_timer(
                self.update_period_seconds,
                self._publish_updates,
                clock=Clock(clock_type=ClockType.STEADY_TIME),
            )
            cleanup.pop_all()

    @called_positionally
    def _accept_request(self, goal: Query.Goal) -> GoalResponse:
        """
        Accept requests while the chart can still serve them.
        """
        if self.queries.accepting_requests:
            return GoalResponse.ACCEPT
        return GoalResponse.REJECT

    @called_positionally
    def _start_goal(self, handle: ServerGoalHandle) -> None:
        """
        Start the ROS goal and give the chart its request.
        """
        handle.executing()
        request = self.queries.submit_goal(goal=handle.request)
        self._goals[bytes(handle.goal_id.uuid)] = RosQueryGoal(
            handle=handle, request=request
        )

    @called_positionally
    def _cancel_goal(self, handle: ServerGoalHandle) -> CancelResponse:
        """
        Pass cancellation to the request associated with this goal.
        """
        goal = self._goals.get(bytes(handle.goal_id.uuid))
        if goal is not None and self.queries.cancel(request=goal.request):
            return CancelResponse.ACCEPT
        return CancelResponse.REJECT

    def _publish_updates(self) -> None:
        """
        Publish chart replies and release completed ROS goal bindings.
        """
        if self._closing.is_set() and not self._goals:
            self._destroy()
            return
        for goal_id, goal in tuple(self._goals.items()):
            if goal.publish_updates():
                del self._goals[goal_id]

    def close(self, *, timeout_seconds: float = 2.0) -> None:
        """
        Close intake and give the ROS executor time to deliver final replies.
        """
        self.queries.shutdown()
        self._closing.set()
        if self.node.context.ok():
            if self._closed.wait(timeout=timeout_seconds):
                return
            self.node.get_logger().warning("Timed out delivering final query replies.")
        self._destroy()

    def _destroy(self) -> None:
        """
        Release the timer and action server once.
        """
        with self._close_lock:
            if self._closed.is_set():
                return
            self.node.destroy_timer(self._updates)
            self._server.destroy()
            self._closed.set()
