"""Runtime metrics: FPS, p50/p95 latency, rolling windows — measured, not estimated.

Purpose
    Every throughput number in RESULTS.md comes from this class, so it has to be
    boringly correct: timestamps from ``time.perf_counter``, a fixed-size window (no
    unbounded memory), and a steady-state definition that excludes warmup.

Inputs
    ``record(latency_ms, ts)`` once per processed frame; ``mark_dropped(n)`` when the
    capture ring discards frames.

Outputs
    ``snapshot()`` -> ``{fps, fps_window, latency_p50_ms, latency_p95_ms,
    latency_mean_ms, frames, dropped, uptime_s}``.

Callers
    ``pipeline.scheduler``, ``scripts/benchmark_device.py``, ``server.app`` (/api/state).

Verification
    ``tests/test_metrics_runtime.py`` feeds a synthetic 100 Hz stream with known
    latencies and asserts FPS within 2%, exact p50/p95 on a hand-sorted list, and that
    ``reset()`` clears the window. ``scripts/benchmark_device.py`` cross-checks the
    reported FPS against wall-clock frames/second over 300 frames.
"""

from __future__ import annotations

import statistics
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

__all__ = ["RuntimeMetrics"]


@dataclass
class RuntimeMetrics:
    """Sliding-window FPS and latency percentiles.

    ``window`` is expressed in frames, not seconds: at 15 FPS a 120-frame window is
    eight seconds of steady state, which is long enough to be stable and short enough
    to react to a thermals/CPU-frequency change during a store day.
    """

    window: int = 120
    latencies: Deque[float] = field(default_factory=deque)
    stamps: Deque[float] = field(default_factory=deque)
    frames: int = 0
    dropped: int = 0
    started: float = field(default_factory=time.perf_counter)

    def __post_init__(self) -> None:
        self.latencies = deque(maxlen=self.window)
        self.stamps = deque(maxlen=self.window)
        self.started = time.perf_counter()

    # -- recording ---------------------------------------------------------- #
    def record(self, latency_ms: float, ts: Optional[float] = None) -> None:
        """Register one completed frame."""
        now = time.perf_counter() if ts is None else float(ts)
        self.frames += 1
        self.latencies.append(float(latency_ms))
        self.stamps.append(now)

    def mark_dropped(self, n: int = 1) -> None:
        """Register frames the capture ring discarded (drop-oldest policy)."""
        self.dropped += int(n)

    def reset(self) -> None:
        """Clear windows and counters (between benchmark phases)."""
        self.latencies.clear()
        self.stamps.clear()
        self.frames = 0
        self.dropped = 0
        self.started = time.perf_counter()

    # -- reporting ---------------------------------------------------------- #
    def fps(self) -> float:
        """Frames per second over the window, from the timestamps themselves.

        Computed as ``(n - 1) / (t_last - t_first)``: with n stamps there are n-1
        inter-frame intervals, so this is the true rate and not ``n / span``, which
        would overestimate by one frame per window.
        """
        if len(self.stamps) < 2:
            return 0.0
        span = self.stamps[-1] - self.stamps[0]
        if span <= 0:
            return 0.0
        return float((len(self.stamps) - 1) / span)

    def percentile(self, q: float) -> float:
        """Linear-interpolated percentile over the latency window (0 <= q <= 100)."""
        if not self.latencies:
            return 0.0
        data = sorted(self.latencies)
        if len(data) == 1:
            return float(data[0])
        pos = (len(data) - 1) * (q / 100.0)
        lo, hi = int(pos), min(int(pos) + 1, len(data) - 1)
        frac = pos - lo
        return float(data[lo] * (1 - frac) + data[hi] * frac)

    def snapshot(self) -> Dict[str, float]:
        """The dict the dashboard header and the benchmark JSON both consume."""
        return {
            "fps": round(self.fps(), 3),
            "fps_window": len(self.stamps),
            "latency_p50_ms": round(self.percentile(50), 3),
            "latency_p95_ms": round(self.percentile(95), 3),
            "latency_mean_ms": round(statistics.fmean(self.latencies), 3) if self.latencies else 0.0,
            "frames": int(self.frames),
            "dropped": int(self.dropped),
            "uptime_s": round(time.perf_counter() - self.started, 3),
        }