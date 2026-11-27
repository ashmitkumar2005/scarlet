"""Thread model: capture, infer and emit, with an explicit drop policy.

Purpose
    Decouple decode from inference so a slow model never stalls the camera, and give the
    dashboard a live stream without ever letting the pipeline grow unbounded. This is
    the only place threads are created in the serving path.

Inputs
    A :class:`retail_intel.pipeline.pipeline.FramePipeline`, a
    :class:`retail_intel.io.video_source.VideoSource`, and an ``on_result`` callback
    (the WebSocket hub's publish, or a list append in tests/benchmarks).

Outputs
    ``FrameResult`` objects handed to ``on_result`` from the infer thread, plus
    :class:`retail_intel.pipeline.metrics_runtime.RuntimeMetrics` snapshots.

Callers
    ``server.app`` (started at FastAPI startup), ``cli.py demo``, ``run_e2e_demo.sh``.

Verification
    ``tests/test_pipeline_smoke.py`` starts the scheduler on the sample clip, collects
    results for two seconds, and asserts monotone frame ids, valid results, and that
    ``frames == results`` plus at most ``ring_size`` frames in flight. It also asserts
    the capture thread exits cleanly at end-of-file.

Thread model (and why) — also drawn in docs/ARCHITECTURE.md
    capture thread:  VideoSource.read() -> RingBuffer.put(frame)      [I/O bound]
    infer thread:    RingBuffer.get() -> FramePipeline.process() -> on_result()
                                                                      [CPU bound]
    emit:            on_result -> ws_hub.broadcast (its own asyncio task)

    Drop policy: the ring has ``video.ring_size`` slots and drops the OLDEST frame when
    full. Dropping the newest frame instead would make the stream lag further and
    further behind real time (the classic "queue of stale frames" failure), so old
    frames are the ones to sacrifice: a store manager needs the current state of the
    queue, not a delayed one. Every drop is counted and reported, never hidden.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from ..config import Config
from ..io.video_source import Frame, VideoSource
from ..logging_setup import get_logger
from .frame_result import FrameResult
from .metrics_runtime import RuntimeMetrics
from .pipeline import FramePipeline

log = get_logger("pipeline.scheduler")

__all__ = ["PipelineScheduler", "SchedulerStats"]


@dataclass
class SchedulerStats:
    """Counters the dashboard and the benchmark read; no locks needed on the read side."""

    frames_captured: int = 0
    frames_processed: int = 0
    frames_dropped: int = 0
    errors: int = 0
    started_at: float = 0.0
    stopped_at: float = 0.0

    def as_dict(self) -> Dict[str, float]:
        return {
            "frames_captured": self.frames_captured,
            "frames_processed": self.frames_processed,
            "frames_dropped": self.frames_dropped,
            "errors": self.errors,
            "uptime_s": round((self.stopped_at or time.time()) - self.started_at, 2) if self.started_at else 0.0,
        }


class PipelineScheduler:
    """Owns the capture + infer threads for one video source."""

    def __init__(
        self,
        cfg: Config,
        pipeline: FramePipeline,
        on_result: Optional[Callable[[FrameResult], None]] = None,
        source: Optional[str] = None,
        max_frames: Optional[int] = None,
    ):
        self.cfg = cfg
        self.pipeline = pipeline
        self.on_result = on_result
        self.source = VideoSource(
            source or cfg.video.source,
            width=cfg.video.width,
            height=cfg.video.height,
            fps_cap=cfg.video.fps_cap,
            loop=cfg.video.loop,
            ring_size=cfg.video.ring_size,
        )
        self.max_frames = max_frames
        self.metrics = RuntimeMetrics(window=max(30, cfg.video.fps_cap * 4))
        self.stats = SchedulerStats()
        self._infer_thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._results_lock = threading.Lock()
        self.last_result: Optional[FrameResult] = None

    # -- lifecycle ---------------------------------------------------------- #
    def start(self) -> "PipelineScheduler":
        """Open the source, start the capture thread and the infer thread."""
        self.source.open()
        self.stats.started_at = time.time()
        self._stop.clear()
        self.source.start_thread()
        self._infer_thread = threading.Thread(target=self._infer_loop, name="infer", daemon=True)
        self._infer_thread.start()
        log.info(
            "pipeline started",
            extra={"stage": "scheduler", "source": self.source.source, "ring": self.cfg.video.ring_size},
        )
        return self

    def stop(self) -> None:
        """Signal both threads to finish and release the source."""
        self._stop.set()
        self.source.stop()
        if self._infer_thread is not None:
            self._infer_thread.join(timeout=5.0)
            self._infer_thread = None
        self.source.close()
        self.stats.stopped_at = time.time()
        log.info("pipeline stopped", extra={"stage": "scheduler", **self.stats.as_dict()})

    def __enter__(self) -> "PipelineScheduler":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    # -- infer thread ------------------------------------------------------- #
    def _infer_loop(self) -> None:
        """Pull frames, run both tasks, hand the result to the callback."""
        while not self._stop.is_set():
            frame: Optional[Frame] = self.source.next_frame(timeout=0.25)
            if frame is None:
                if not self.source.ring.stats()["depth"] and self.source.frame_id and self._capture_done():
                    break
                continue
            self._process_frame(frame)
            if self.max_frames and self.stats.frames_processed >= self.max_frames:
                self._stop.set()
                break

    def _capture_done(self) -> bool:
        """True once the capture thread has exited AND drained its ring."""
        t = getattr(self.source, "_thread", None)
        return (t is None or not t.is_alive()) and self.source.ring.stats()["depth"] == 0

    def _process_frame(self, frame: Frame) -> None:
        t0 = time.perf_counter()
        try:
            result = self.pipeline.process(
                frame.image,
                frame_id=frame.frame_id,
                ts=frame.ts,
                source=self.source.source,
                runtime=self._runtime_snapshot(),
            )
        except Exception:  # noqa: BLE001 - a single bad frame must not kill the stream
            self.stats.errors += 1
            log.exception("frame failed", extra={"stage": "infer", "frame_id": frame.frame_id})
            return
        latency_ms = (time.perf_counter() - t0) * 1e3
        self.stats.frames_processed += 1
        self.metrics.record(latency_ms)
        # Capture and drop counters come straight from the source and its ring: the
        # number of frames the operator never sees is a measured fact, not an estimate.
        self.stats.frames_captured = int(self.source.frame_id)
        ring_dropped = int(self.source.ring.dropped)
        if ring_dropped > self.stats.frames_dropped:
            self.metrics.mark_dropped(ring_dropped - self.stats.frames_dropped)
            self.stats.frames_dropped = ring_dropped
        with self._results_lock:
            self.last_result = result
        if self.on_result is not None:
            self.on_result(result)

    def _runtime_snapshot(self):
        """Build the RuntimeStats for the frame currently being processed."""
        snap = self.metrics.snapshot()
        from .frame_result import RuntimeStats

        return RuntimeStats(
            fps=snap["fps"],
            latency_p50_ms=snap["latency_p50_ms"],
            latency_p95_ms=snap["latency_p95_ms"],
            frames_total=snap["frames"],
            frames_dropped=snap["dropped"] + self.stats.frames_dropped,
            uptime_s=snap["uptime_s"],
        )

    # -- synchronous mode --------------------------------------------------- #
    def run_blocking(self, max_frames: Optional[int] = None) -> List[FrameResult]:
        """Single-threaded run (no capture thread): used by the benchmark and tests.

        Throughput numbers must include the whole per-frame cost and must not be
        contaminated by a producer thread racing the consumer, so the benchmark uses
        this path: read -> process -> record, one frame at a time.
        """
        out: List[FrameResult] = []
        limit = int(max_frames or self.max_frames or 0)
        self.source.open()
        self.stats.started_at = time.time()
        try:
            while not self._stop.is_set():
                frame = self.source.read()
                if frame is None:
                    break
                t0 = time.perf_counter()
                result = self.pipeline.process(
                    frame.image, frame_id=frame.frame_id, ts=frame.ts, source=self.source.source,
                    runtime=self._runtime_snapshot(),
                )
                self.metrics.record((time.perf_counter() - t0) * 1e3)
                self.stats.frames_processed += 1
                self.last_result = result
                out.append(result)
                if self.on_result is not None:
                    self.on_result(result)
                if limit and len(out) >= limit:
                    break
        finally:
            self.source.close()
            self.stats.stopped_at = time.time()
        return out

    def snapshot(self) -> Dict[str, Any]:
        """Live stats for ``/api/state``."""
        return {
            **self.stats.as_dict(),
            **self.metrics.snapshot(),
            "ring": self.source.ring.stats(),
        }