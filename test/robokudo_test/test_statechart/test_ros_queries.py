"""
Exercise statechart queries over the same ROS action used by RoboKudo clients.
"""

from __future__ import annotations

# %% Imports

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import timedelta
from queue import Queue
from unittest.mock import Mock

import pytest
from action_msgs.msg import GoalStatus
from cramph.composites import Sequence
from cramph.data_types import LifeCycleValue
from rclpy.action import ActionClient
from robokudo_msgs.action import Query
from robokudo.annotators.query import QueryTermination
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.cluster_color import Color
from robokudo.annotators.statechart.cluster_color import ClusterColorAnnotator
from robokudo.annotators.statechart.world_updating import WorldUpdatingAnnotator
from robokudo.annotators.statechart.plane import PlaneAnnotator
from robokudo.annotators.statechart.pointcloud_crop import PointcloudCropAnnotator
from robokudo.annotators.statechart.query import (
    AttachQuery,
    GenerateQueryResult,
    PerceptionQueries,
    QueryAnnotator,
    QueryFeedback,
)
from robokudo.descriptors.analysis_engines import (
    statechart_rgbd_demo,
    statechart_query_demo,
)
from robokudo.descriptors.camera_configs.config_filereader_playback import (
    FileReaderCameraConfig,
)
from robokudo.io.file_reader_interface import RGBDFileReaderInterface
from robokudo.statechart.exceptions import MultipleStatechartQueryQueues
from robokudo.statechart.nodes import CameraReaderNode
from robokudo.statechart.process import StatechartRoboKudo
from robokudo.statechart.analysis_engine import StatechartAnalysisEngine
from robokudo.statechart.perception_context import PerceptionContext

from .._perception_world import wait_until
from ..dataset.camera_mimics import CameraDeliveringFramesOfTheTest, CameraName
from ._annotator_mimics import (
    AnnotationError,
    AnnotatorRaising,
    AnnotatorRecordingItsCAS,
    pipeline_reading_the_camera_of_the_test,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from cramph.node import StatechartNode
    from rclpy.node import Node
    from cramph.context import StatechartContext
    from robokudo.statechart.nodes import PerceptionPipeline


# %% Query pipeline and transport fixtures


@dataclass(kw_only=True)
class EngineAnsweringQueries(StatechartAnalysisEngine):
    """
    Wait for a camera frame, then run one configurable perception stage.
    """

    camera: CameraDeliveringFramesOfTheTest
    """
    Source of the frame used by the next goal.
    """

    annotator: StatechartNode
    """
    Perception stage the test wants to run before producing a result.
    """

    def build(self, *, context: StatechartContext) -> PerceptionPipeline:
        context.require_extension(extension_type=PerceptionContext).register_camera(
            camera_name=CameraName.CAMERA_OF_THE_TEST, camera=self.camera
        )
        queries = PerceptionQueries()
        return pipeline_reading_the_camera_of_the_test(
            nodes=[
                QueryAnnotator(queries=queries),
                QueryFeedback(queries=queries, feedback_text="Goal claimed"),
                CameraReaderNode(),
                AttachQuery(queries=queries),
                self.annotator,
                GenerateQueryResult(queries=queries),
            ]
        )


@pytest.fixture
def query_client(*, other_process_node: Node) -> Iterator[ActionClient]:
    """
    Connect from a ROS node that the perception process does not own.
    """
    client = ActionClient(other_process_node, Query, "/robokudo/query")
    yield client
    client.destroy()


# %% Query discovery


@dataclass(eq=False, repr=False, kw_only=True)
class SequenceAddingAQuery(Sequence):
    """
    The request gate only exists after the sequence joins the chart.
    """

    def expand(self) -> None:
        """
        Add a query gate during :meth:`Sequence.expand`.
        """
        self.add_node(node=QueryAnnotator(queries=PerceptionQueries()))


@dataclass(kw_only=True)
class EngineWithOptionalQueries(StatechartAnalysisEngine):
    """
    Let the test choose which nodes can receive requests.
    """

    nodes: list[StatechartNode]
    """
    Steps to discover when the chart expands.
    """

    def build(self, *, context: StatechartContext) -> PerceptionPipeline:
        context.require_extension(extension_type=PerceptionContext).register_camera(
            camera_name=CameraName.CAMERA_OF_THE_TEST,
            camera=CameraDeliveringFramesOfTheTest(),
        )
        return pipeline_reading_the_camera_of_the_test(nodes=self.nodes)


@pytest.mark.parametrize(
    ("step", "serves_queries"),
    [(CameraReaderNode(), False), (SequenceAddingAQuery(), True)],
)
def test_action_server_follows_the_expanded_chart(
    *,
    node: Node,
    query_client: ActionClient,
    step: StatechartNode,
    serves_queries: bool,
) -> None:
    """
    Only a chart with a query gate after expansion exposes the action server.
    """
    process = StatechartRoboKudo(
        node=node,
        analysis_engine=EngineWithOptionalQueries(nodes=[step]),
        include_gui=False,
        world_discovery_timeout=0,
    )
    with ExitStack() as cleanup:
        cleanup.callback(process.close)
        process.start()
        assert (
            query_client.wait_for_server(timeout_sec=2 if serves_queries else 0.2)
            is serves_queries
        )


def test_separate_query_queues_are_rejected_after_expansion(*, node: Node) -> None:
    """
    A gate added during expansion must share the other gate's request queue.
    """
    process = StatechartRoboKudo(
        node=node,
        analysis_engine=EngineWithOptionalQueries(
            nodes=[QueryAnnotator(queries=PerceptionQueries()), SequenceAddingAQuery()]
        ),
        include_gui=False,
        world_discovery_timeout=0,
    )
    with ExitStack() as cleanup:
        cleanup.callback(process.close)
        with pytest.raises(MultipleStatechartQueryQueues):
            process.start()


# %% ROS goal outcomes


@pytest.mark.parametrize(
    ("annotator", "expected_status"),
    [
        (AnnotatorRecordingItsCAS(), GoalStatus.STATUS_SUCCEEDED),
        (
            AnnotatorRecordingItsCAS(annotation_succeeds=False),
            GoalStatus.STATUS_ABORTED,
        ),
        (AnnotatorRaising(), GoalStatus.STATUS_ABORTED),
    ],
)
def test_ros_query_reports_the_annotation_outcome(
    *,
    node: Node,
    query_client: ActionClient,
    annotator: StatechartNode,
    expected_status: int,
) -> None:
    """
    Return a successful empty result or abort the goal on perception failure.
    """
    process = StatechartRoboKudo(
        node=node,
        analysis_engine=EngineAnsweringQueries(
            camera=CameraDeliveringFramesOfTheTest(has_unread_frame=True),
            annotator=annotator,
        ),
        include_gui=False,
        tick_rate=30,
        world_discovery_timeout=0,
    )
    with ExitStack() as cleanup:
        cleanup.callback(process.close)
        process.start()
        assert query_client.wait_for_server(timeout_sec=3)
        worker = cleanup.enter_context(ThreadPoolExecutor(max_workers=1))
        running = worker.submit(process.run)
        cleanup.callback(process.request_stop)

        feedback: Queue[Query.Feedback] = Queue()
        accepted = query_client.send_goal_async(
            Query.Goal(),
            feedback_callback=lambda message: feedback.put(message.feedback),
        )
        assert wait_until(accepted.done, timeout=timedelta(seconds=5))
        goal = accepted.result()
        assert goal.accepted is True
        outcome = goal.get_result_async()
        assert wait_until(outcome.done, timeout=timedelta(seconds=5))
        reply = outcome.result()
        assert reply.status == expected_status
        assert reply.result == Query.Result(
            text_result=QueryTermination.ABORTED
            if expected_status == GoalStatus.STATUS_ABORTED
            else ""
        )
        assert feedback.get(timeout=5) == Query.Feedback(feedback="Goal claimed")
        if isinstance(annotator, AnnotatorRaising):
            with pytest.raises(AnnotationError):
                running.result(timeout=5)
        else:
            assert running.done() is False


@pytest.mark.parametrize("cancel_queued", [False, True])
def test_ros_query_cancels_during_a_camera_wait(
    *,
    node: Node,
    query_client: ActionClient,
    cancel_queued: bool,
) -> None:
    """
    Cancel the active or queued goal while the camera has no frames.
    """
    camera = CameraDeliveringFramesOfTheTest()
    process = StatechartRoboKudo(
        node=node,
        analysis_engine=EngineAnsweringQueries(
            camera=camera,
            annotator=AnnotatorRecordingItsCAS(),
        ),
        include_gui=False,
        tick_rate=30,
        world_discovery_timeout=0,
    )
    with ExitStack() as cleanup:
        cleanup.callback(process.close)
        process.start()
        assert query_client.wait_for_server(timeout_sec=3)
        worker = cleanup.enter_context(ThreadPoolExecutor(max_workers=1))
        worker.submit(process.run)
        cleanup.callback(process.request_stop)

        feedback: Queue[Query.Feedback] = Queue()
        accepted = query_client.send_goal_async(
            Query.Goal(),
            feedback_callback=lambda message: feedback.put(message.feedback),
        )
        assert wait_until(accepted.done, timeout=timedelta(seconds=5))
        goal = accepted.result()
        assert goal.accepted is True
        assert feedback.get(timeout=5) == Query.Feedback(feedback="Goal claimed")
        active_outcome = goal.get_result_async()
        queued_acceptance = query_client.send_goal_async(Query.Goal())
        assert wait_until(queued_acceptance.done)
        queued_goal = queued_acceptance.result()
        assert queued_goal.accepted is True
        queued_outcome = queued_goal.get_result_async()
        if cancel_queued:
            goal = queued_goal
        cancelled = goal.cancel_goal_async()
        assert wait_until(cancelled.done, timeout=timedelta(seconds=5))
        assert [item.goal_id for item in cancelled.result().goals_canceling] == [
            goal.goal_id
        ]
        outcome = queued_outcome if cancel_queued else active_outcome
        assert wait_until(outcome.done, timeout=timedelta(seconds=5))
        assert outcome.result().status == GoalStatus.STATUS_CANCELED
        assert outcome.result().result == Query.Result(
            text_result=QueryTermination.CANCELLED
        )
        assert active_outcome.done() is not cancel_queued

        camera.has_unread_frame = True
        remaining = active_outcome if cancel_queued else queued_outcome
        assert wait_until(remaining.done, timeout=timedelta(seconds=5))
        assert remaining.result().status == GoalStatus.STATUS_SUCCEEDED
        assert remaining.result().result == Query.Result()


def test_ros_shutdown_returns_results_to_active_and_queued_clients(
    *,
    node: Node,
    query_client: ActionClient,
) -> None:
    """
    Deliver both aborted goals before removing the action server.
    """
    process = StatechartRoboKudo(
        node=node,
        analysis_engine=EngineAnsweringQueries(
            camera=CameraDeliveringFramesOfTheTest(),
            annotator=AnnotatorRecordingItsCAS(),
        ),
        include_gui=False,
        tick_rate=30,
        world_discovery_timeout=0,
    )
    with ExitStack() as cleanup:
        cleanup.callback(process.close)
        process.start()
        assert query_client.wait_for_server(timeout_sec=3)
        worker = cleanup.enter_context(ThreadPoolExecutor(max_workers=1))
        running = worker.submit(process.run)
        cleanup.callback(process.request_stop)

        claimed: Queue[Query.Feedback] = Queue()
        first_acceptance = query_client.send_goal_async(
            Query.Goal(),
            feedback_callback=lambda message: claimed.put(message.feedback),
        )
        assert wait_until(first_acceptance.done)
        first_goal = first_acceptance.result()
        assert first_goal.accepted is True
        assert claimed.get(timeout=5) == Query.Feedback(feedback="Goal claimed")
        second_acceptance = query_client.send_goal_async(Query.Goal())
        assert wait_until(second_acceptance.done)
        second_goal = second_acceptance.result()
        assert second_goal.accepted is True
        outcomes = [goal.get_result_async() for goal in (first_goal, second_goal)]

        process.request_stop()
        assert running.result(timeout=5) is None
        process.close()

        for outcome in outcomes:
            assert wait_until(outcome.done)
            assert outcome.result().status == GoalStatus.STATUS_ABORTED
            assert outcome.result().result == Query.Result(
                text_result=QueryTermination.ABORTED
            )


# %% Recorded tabletop query


@pytest.mark.parametrize("once", [True, False])
def test_query_demo_returns_one_object_from_recorded_tabletop(
    once: bool,
    *,
    node: Node,
    query_client: ActionClient,
    cup_on_counter_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Run the query demo on the same recorded cup and crop as the behavior tree.
    """
    camera = RGBDFileReaderInterface(
        camera_configuration=FileReaderCameraConfig(
            target_directory=str(cup_on_counter_directory)
        )
    )
    monkeypatch.setattr(
        statechart_rgbd_demo, "KinectCameraInterface", Mock(return_value=camera)
    )
    process = StatechartRoboKudo(
        node=node,
        analysis_engine=statechart_query_demo.AnalysisEngine(),
        include_gui=False,
        once=once,
        tick_rate=30,
        world_discovery_timeout=0,
    )
    with ExitStack() as cleanup:
        cleanup.callback(process.close)
        chart = process.start()
        (crop,) = chart.get_nodes_by_type(node_type=PointcloudCropAnnotator)
        crop.parameters.minimum_x = -0.3
        crop.parameters.maximum_x = 0.3
        (plane,) = chart.get_nodes_by_type(node_type=PlaneAnnotator)
        plane.parameters.random_seed = 31

        assert query_client.wait_for_server(timeout_sec=3)
        worker = cleanup.enter_context(ThreadPoolExecutor(max_workers=1))
        running = worker.submit(process.run)
        cleanup.callback(process.request_stop)
        expected_color = Color.BLUE.name.lower()
        goals = [Query.Goal()]
        if not once:
            matching = Query.Goal()
            matching.obj.color = [expected_color]
            missing = Query.Goal()
            missing.obj.color = [Color.RED.name.lower()]
            goals.extend([matching, missing])

        for request in goals:
            feedback: Queue[Query.Feedback] = Queue()
            accepted = query_client.send_goal_async(
                request,
                feedback_callback=lambda message, target=feedback: target.put(
                    message.feedback
                ),
            )
            assert wait_until(accepted.done, timeout=timedelta(seconds=5))
            goal = accepted.result()
            assert goal.accepted is True
            outcome = goal.get_result_async()
            if once:
                assert running.result(timeout=20) == LifeCycleValue.SUCCEEDED
            assert wait_until(outcome.done, timeout=timedelta(seconds=20))
            reply = outcome.result()
            assert reply.status == GoalStatus.STATUS_SUCCEEDED
            assert feedback.get(timeout=5) == Query.Feedback(feedback="Frame acquired")
            if request.obj.color == [Color.RED.name.lower()]:
                assert len(reply.result.res) == 0
                continue
            assert len(reply.result.res) == 1
            assert reply.result.res[0].color == [expected_color]


def test_query_demo_computes_color_before_world_update() -> None:
    """
    The world receives color annotations before the client receives its result.
    """
    stages = [
        type(node) for node in statechart_query_demo.AnalysisEngine().build_nodes()
    ]
    assert (
        stages.index(ClusterColorAnnotator)
        < stages.index(WorldUpdatingAnnotator)
        < stages.index(GenerateQueryResult)
    )
