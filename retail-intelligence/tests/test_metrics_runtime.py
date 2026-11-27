"""Runtime FPS / latency-percentile tests on synthetic streams.

Purpose
    The numbers in the dashboard header and in RESULTS.md come from
    ``RuntimeMetrics``; this file checks the arithmetic against hand-computed values
    instead of trusting the implementation to agree with itself.
Inputs
    Synthetic ``(latency_ms, ts)`` pairs fed straight into ``record`` — no clock, no
    sleeps, no frames.
Outputs
    Assertions only.
Callers
    ``make test``.
Verification
    This *is* the verification for ``pipeline/metrics_runtime.py``.
"""

from __future__ import annotations

import pytest

from retail_intel.pipeline.metrics_runtime import RuntimeMetrics


def _feed(metrics: RuntimeMetrics, latencies, step: float = 0.01, start: float = 0.0) -> None:
    """Record ``latencies`` at ``start + i * step`` (a perfect ``1/step`` Hz stream)."""
    for i, lat in enumerate(latencies):
        metrics.record(lat, ts=start + i * step)


def test_fps_is_n_minus_one_over_span():
    """100 frames at 10 ms spacing = 100 FPS exactly, by (n-1)/span."""
    m = RuntimeMetrics(window=200)
    _feed(m, [10.0] * 100, step=0.01)
    assert len(m.stamps) == 100
    span = m.stamps[-1] - m.stamps[0]
    assert span == pytest.approx(0.99, abs=1e-12)
    assert m.fps() == pytest.approx(99 / 0.99, abs=1e-6)
    assert m.fps() == pytest.approx(100.0, abs=1e-6)


def test_fps_needs_two_stamps():
    """A single frame (or a zero span) reports 0.0 rather than dividing by zero."""
    m = RuntimeMetrics()
    assert m.fps() == 0.0
    m.record(5.0, ts=1.0)
    assert m.fps() == 0.0
    m.record(5.0, ts=1.0)          # same timestamp -> span 0
    assert m.fps() == 0.0


def test_percentiles_on_a_hand_sorted_list():
    """p50/p95 on [10,20,30,40,50] match the linear-interpolation formula by hand."""
    m = RuntimeMetrics(window=10)
    _feed(m, [30.0, 10.0, 50.0, 20.0, 40.0])
    # sorted -> [10, 20, 30, 40, 50]; pos(50) = 4*0.5 = 2.0 -> exactly 30
    assert m.percentile(50) == pytest.approx(30.0, abs=1e-9)
    # pos(95) = 4*0.95 = 3.8 -> 40*(0.2) + 50*(0.8) = 48
    assert m.percentile(95) == pytest.approx(48.0, abs=1e-9)
    assert m.percentile(0) == pytest.approx(10.0, abs=1e-9)
    assert m.percentile(100) == pytest.approx(50.0, abs=1e-9)
    snap = m.snapshot()
    assert snap["latency_p50_ms"] == pytest.approx(30.0, abs=1e-3)
    assert snap["latency_p95_ms"] == pytest.approx(48.0, abs=1e-3)
    assert snap["latency_mean_ms"] == pytest.approx(30.0, abs=1e-3)


def test_percentile_of_empty_and_single_window():
    """Empty -> 0.0; a one-sample window returns that sample for every quantile."""
    m = RuntimeMetrics()
    assert m.percentile(95) == 0.0
    m.record(12.5, ts=0.0)
    assert m.percentile(50) == pytest.approx(12.5)
    assert m.percentile(95) == pytest.approx(12.5)


def test_window_is_bounded_but_frames_counter_is_not():
    """The latency window rolls (fixed memory); ``frames`` keeps counting."""
    m = RuntimeMetrics(window=3)
    _feed(m, [1.0, 2.0, 3.0, 4.0, 5.0], step=0.02)
    assert len(m.latencies) == 3
    assert len(m.stamps) == 3
    assert m.frames == 5
    assert sorted(m.latencies) == [3.0, 4.0, 5.0]
    # fps is computed from the window stamps only: (3-1)/(0.08-0.04) = 50
    assert m.fps() == pytest.approx(50.0, rel=1e-9)


def test_mark_dropped_accumulates():
    """Dropped frames accumulate across calls and show up in the snapshot."""
    m = RuntimeMetrics()
    m.mark_dropped()
    m.mark_dropped(3)
    m.mark_dropped(2)
    assert m.dropped == 6
    assert m.snapshot()["dropped"] == 6


def test_reset_clears_windows_and_counters():
    """reset() zeroes every counter, including ``dropped``, and empties both windows."""
    m = RuntimeMetrics(window=8)
    _feed(m, [1.0, 2.0, 3.0])
    m.mark_dropped(4)
    assert m.frames == 3
    m.reset()
    assert m.frames == 0
    assert m.dropped == 0
    assert len(m.latencies) == 0 and len(m.stamps) == 0
    assert m.fps() == 0.0
    assert m.percentile(95) == 0.0
    snap = m.snapshot()
    assert snap["fps"] == 0.0
    assert snap["frames"] == 0
    assert snap["dropped"] == 0
    assert snap["fps_window"] == 0


def test_snapshot_shape_and_types():
    """The snapshot has exactly the documented keys, all JSON-friendly numbers."""
    m = RuntimeMetrics()
    _feed(m, [4.0, 6.0], step=0.05)
    snap = m.snapshot()
    assert set(snap) == {
        "fps", "fps_window", "latency_p50_ms", "latency_p95_ms",
        "latency_mean_ms", "frames", "dropped", "uptime_s",
    }
    assert snap["fps_window"] == 2
    assert snap["frames"] == 2
    assert isinstance(snap["frames"], int) and isinstance(snap["dropped"], int)
    assert snap["uptime_s"] >= 0.0