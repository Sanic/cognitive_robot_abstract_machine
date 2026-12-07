"""
Check the inference timing reported by detector benchmarks.
"""

from __future__ import annotations

# %% Imports
from experiments.synthetic_perception.benchmark import InferenceLatency

# %% Latency statistics


def test_latency_percentiles_exclude_the_warmup() -> None:
    """
    The initial slow call does not influence the steady-state percentiles.
    """
    latency = InferenceLatency(
        durations_ms=[100.0, 10.0, 20.0], threads=5, warmup_images=1
    )

    assert latency.summarize() == {
        "images": 2,
        "warmup_images": latency.warmup_images,
        "threads": latency.threads,
        "median_ms": 15.0,
        "p90_ms": 19.0,
    }


def test_latency_is_absent_when_no_calls_follow_the_warmup() -> None:
    """
    A warmup-only benchmark has no steady-state timings to report.
    """
    latency = InferenceLatency(durations_ms=[100.0], threads=5, warmup_images=1)

    assert latency.summarize() is None
