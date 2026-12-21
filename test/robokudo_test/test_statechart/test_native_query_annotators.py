"""
Exercise the statechart query stages without the behavior-tree blackboard.
"""

from __future__ import annotations

# %% Imports

from contextlib import ExitStack
from threading import Event
from unittest.mock import patch

from cramph.data_types import LifeCycleValue
from robokudo_msgs.action import Query

from robokudo.annotators.statechart.query import (
    AttachQuery,
    GenerateQueryResult,
    PerceptionQueries,
    QueryAnnotator,
    QueryFeedback,
    QueryFeedbackAndCount,
    QueryReply,
    QueryRequest,
)
from robokudo.annotators.statechart.world_updating import WorldUpdatingAnnotator
from robokudo.annotators.world_updating import PerceptionWorldUpdater
from robokudo.statechart.perception_context import PerceptionVisualizationContext

from ..dataset.camera_mimics import CameraDeliveringFramesOfTheTest
from ._annotator_mimics import (
    AnnotationReleasedByTheTest,
    AnnotatorRecordingItsCAS,
    ThreadedAnnotatorReleasedByTheTest,
    NodeReplacingItsPipelinesCas,
    camera_context,
    compile_perception_executor,
    pipeline_reading_the_camera_of_the_test,
    tick_until,
)

# %% Result handoff


def test_query_stages_attach_the_goal_and_return_empty_success() -> None:
    """
    A matching query can finish with feedback and an empty successful result.
    """
    queries = PerceptionQueries()
    request = QueryRequest(goal=Query.Goal())
    queries.submit(request=request)
    feedback = QueryFeedback(queries=queries, feedback_text="Frame acquired")
    pipeline = pipeline_reading_the_camera_of_the_test(
        nodes=[
            QueryAnnotator(queries=queries),
            NodeReplacingItsPipelinesCas(),
            AttachQuery(queries=queries),
            feedback,
            GenerateQueryResult(queries=queries),
        ]
    )
    executor = compile_perception_executor(
        context=camera_context(camera=CameraDeliveringFramesOfTheTest()),
        pipeline=pipeline,
        visualization=PerceptionVisualizationContext(),
        once=True,
    )
    with ExitStack() as cleanup:
        cleanup.callback(executor.finish_run)
        tick_until(statechart_executor=executor, condition=executor.statechart.is_ended)

    assert pipeline.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert pipeline.cas.query == request.goal
    assert request.feedback.get_nowait().feedback == feedback.feedback_text
    assert request.results.get_nowait() == Query.Result()


def test_cancelled_query_cannot_receive_a_result() -> None:
    """
    Cancellation acknowledges the active goal and keeps its result queue empty.
    """
    queries = PerceptionQueries()
    request = QueryRequest(goal=Query.Goal())
    queries.submit(request=request)
    assert queries.claim() is True
    request.cancellation.set()

    assert queries.send_result(result=Query.Result()) is False
    assert request.cancelled.is_set() is True
    assert queries.active_request is None
    assert request.results.empty() is True


def test_failed_annotation_closes_the_query_on_continuous_reset() -> None:
    """
    A failed pass signals query failure while the executor is still running.
    """
    queries = PerceptionQueries()
    request = QueryRequest(goal=Query.Goal())
    queries.submit(request=request)
    annotator = AnnotatorRecordingItsCAS(annotation_succeeds=False)
    pipeline = pipeline_reading_the_camera_of_the_test(
        nodes=[
            QueryAnnotator(queries=queries),
            NodeReplacingItsPipelinesCas(),
            AttachQuery(queries=queries),
            annotator,
            GenerateQueryResult(queries=queries),
        ]
    )
    executor = compile_perception_executor(
        context=camera_context(camera=CameraDeliveringFramesOfTheTest()),
        pipeline=pipeline,
        visualization=PerceptionVisualizationContext(),
    )
    with ExitStack() as cleanup:
        cleanup.callback(executor.finish_run)
        tick_until(
            statechart_executor=executor,
            condition=lambda: pipeline.life_cycle_state == LifeCycleValue.FAILED,
        )
        tick_until(statechart_executor=executor, condition=request.failed.is_set)

        assert queries.active_request is None
        assert request.cancelled.is_set() is False
        assert request.results.empty() is True
        assert executor.statechart.is_ended() is False

        annotator.annotation_succeeds = True
        next_request = QueryRequest(goal=Query.Goal())
        queries.submit(request=next_request)
        tick_until(
            statechart_executor=executor,
            condition=lambda: not next_request.results.empty(),
        )
        assert next_request.results.get_nowait() == Query.Result()
        first, second = annotator.annotated_cas_instances
        assert first is not second
        assert first.query is request.goal
        assert second.query is next_request.goal


def test_chart_shutdown_resolves_active_and_queued_requests() -> None:
    """
    Closing the chart fails outstanding goals and acknowledges cancelled ones.
    """
    queries = PerceptionQueries()
    active = QueryRequest(goal=Query.Goal())
    queued = QueryRequest(goal=Query.Goal())
    cancelled = QueryRequest(goal=Query.Goal())
    cancelled.cancellation.set()
    for request in (active, queued, cancelled):
        queries.submit(request=request)

    stop = Event()
    pipeline = pipeline_reading_the_camera_of_the_test(
        nodes=[
            QueryAnnotator(queries=queries),
            QueryFeedbackAndCount(queries=queries),
        ]
    )
    executor = compile_perception_executor(
        context=camera_context(camera=CameraDeliveringFramesOfTheTest()),
        pipeline=pipeline,
        visualization=PerceptionVisualizationContext(),
        stop_requested=stop.is_set,
    )
    with ExitStack() as cleanup:
        cleanup.callback(executor.finish_run)
        tick_until(
            statechart_executor=executor,
            condition=lambda: queries.active_request is active,
        )
        stop.set()
        tick_until(statechart_executor=executor, condition=executor.statechart.is_ended)

    assert queries.active_request is None
    assert not queries.requests
    assert (active.failed.is_set(), active.cancelled.is_set()) == (True, False)
    assert (queued.failed.is_set(), queued.cancelled.is_set()) == (True, False)
    assert (cancelled.failed.is_set(), cancelled.cancelled.is_set()) == (False, True)


def test_query_cancellation_waits_for_the_running_annotator() -> None:
    """
    A cancelled goal stays active until its worker ends and receives no result.
    """
    queries = PerceptionQueries()
    request = QueryRequest(goal=Query.Goal())
    queries.submit(request=request)
    work = AnnotationReleasedByTheTest()
    worker = ThreadedAnnotatorReleasedByTheTest(annotations=[work])
    pipeline = pipeline_reading_the_camera_of_the_test(
        nodes=[
            QueryAnnotator(queries=queries),
            NodeReplacingItsPipelinesCas(),
            AttachQuery(queries=queries),
            worker,
            GenerateQueryResult(queries=queries),
        ]
    )
    executor = compile_perception_executor(
        context=camera_context(camera=CameraDeliveringFramesOfTheTest()),
        pipeline=pipeline,
        visualization=PerceptionVisualizationContext(),
    )
    with ExitStack() as cleanup:
        cleanup.callback(executor.finish_run)
        cleanup.callback(work.release.set)
        tick_until(
            statechart_executor=executor, condition=lambda: work.thread is not None
        )
        assert queries.cancel(request=request)
        executor.tick()
        assert queries.active_request is request
        assert not request.cancelled.is_set()

        work.release.set()
        work.wait_until_ended()
        tick_until(statechart_executor=executor, condition=request.cancelled.is_set)
        assert queries.active_request is None
        assert request.results.empty()
        assert not request.failed.is_set()


# %% Consecutive requests and cancellation boundaries


def test_cancellation_before_world_update_skips_commit() -> None:
    """
    A cancellation between ticks prevents the scheduled world write.
    """
    queries = PerceptionQueries()
    request = QueryRequest(goal=Query.Goal())
    queries.submit(request=request)
    update = WorldUpdatingAnnotator()
    pipeline = pipeline_reading_the_camera_of_the_test(
        nodes=[
            QueryAnnotator(queries=queries),
            NodeReplacingItsPipelinesCas(),
            AttachQuery(queries=queries),
            update,
            GenerateQueryResult(queries=queries),
        ]
    )
    executor = compile_perception_executor(
        context=camera_context(camera=CameraDeliveringFramesOfTheTest()),
        pipeline=pipeline,
        visualization=PerceptionVisualizationContext(),
    )
    with ExitStack() as cleanup:
        cleanup.callback(executor.finish_run)
        commit = cleanup.enter_context(patch.object(PerceptionWorldUpdater, "commit"))
        tick_until(
            statechart_executor=executor,
            condition=lambda: update.life_cycle_state == LifeCycleValue.RUNNING,
        )
        commit.assert_not_called()
        assert queries.cancel(request=request)
        tick_until(statechart_executor=executor, condition=request.cancelled.is_set)
        executor.tick()
        commit.assert_not_called()
        assert request.results.empty()


def test_cancelled_backlog_leaves_live_requests_in_order() -> None:
    """
    Cancelled waiters are released even while the active camera is blocked.
    """
    queries = PerceptionQueries()
    queries.submit(request=QueryRequest(goal=Query.Goal()))
    assert queries.claim()
    waiting = [QueryRequest(goal=Query.Goal()) for _ in range(100)]
    for request in waiting:
        queries.submit(request=request)
    for request in reversed(waiting):
        assert queries.cancel(request=request)
        assert request.cancelled.is_set()
    assert not queries.requests
    first = QueryRequest(goal=Query.Goal())
    second = QueryRequest(goal=Query.Goal())
    queries.submit(request=first)
    queries.submit(request=second)
    assert queries.send_result(result=Query.Result())
    assert queries.claim()
    assert queries.active_request is first
    assert queries.send_result(result=Query.Result())
    assert queries.claim()
    assert queries.active_request is second


def test_counter_restarts_for_queued_request_after_cancellation() -> None:
    """
    A partially counted goal cannot shorten its successor's feedback sequence.
    """
    queries = PerceptionQueries()
    active = QueryRequest(goal=Query.Goal())
    queued = QueryRequest(goal=Query.Goal())
    queries.submit(request=active)
    queries.submit(request=queued)
    counter = QueryFeedbackAndCount(queries=queries, count_until=6)
    pipeline = pipeline_reading_the_camera_of_the_test(
        nodes=[QueryAnnotator(queries=queries), counter, QueryReply(queries=queries)]
    )
    executor = compile_perception_executor(
        context=camera_context(camera=CameraDeliveringFramesOfTheTest()),
        pipeline=pipeline,
        visualization=PerceptionVisualizationContext(),
    )
    with ExitStack() as cleanup:
        cleanup.callback(executor.finish_run)
        tick_until(
            statechart_executor=executor, condition=lambda: active.feedback.qsize() == 3
        )
        assert queries.cancel(request=active)
        tick_until(
            statechart_executor=executor, condition=lambda: not queued.results.empty()
        )
        assert active.cancelled.is_set()
        assert [
            queued.feedback.get_nowait().feedback
            for _ in range(queued.feedback.qsize())
        ] == [f"Count: {count}" for count in range(counter.count_until + 1)]


def test_delivered_result_cannot_be_cancelled() -> None:
    """
    Consuming the reply must not reopen an already completed request.
    """
    queries = PerceptionQueries()
    request = queries.submit_goal(goal=Query.Goal())
    assert queries.claim()
    assert queries.send_result(result=Query.Result())
    assert request.results.get_nowait() == Query.Result()
    assert queries.cancel(request=request) is False
    assert not request.cancelled.is_set()
