"""
Exercise the statechart query stages without the behavior-tree blackboard.
"""

from __future__ import annotations

# %% Imports

from contextlib import ExitStack
from threading import Event

from cramph.data_types import LifeCycleValue
from robokudo_msgs.action import Query

from robokudo.annotators.statechart.query import (
    AttachQuery,
    GenerateQueryResult,
    PerceptionQueries,
    QueryAnnotator,
    QueryFeedback,
    QueryFeedbackAndCount,
    QueryRequest,
)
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
    queries.requests.put(request)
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
    executor.tick_until_end(timeout=60)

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
    queries.requests.put(request)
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
    queries.requests.put(request)
    pipeline = pipeline_reading_the_camera_of_the_test(
        nodes=[
            QueryAnnotator(queries=queries),
            NodeReplacingItsPipelinesCas(),
            AttachQuery(queries=queries),
            AnnotatorRecordingItsCAS(annotation_succeeds=False),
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
        queries.requests.put(request)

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
    for _ in range(10):
        executor.tick()
        if queries.active_request is active:
            break
    was_active = queries.active_request is active
    stop.set()
    executor.tick_until_end(timeout=60)

    assert was_active is True
    assert queries.active_request is None
    assert queries.requests.empty() is True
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
