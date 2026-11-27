"""Video input abstraction: file, camera, RTSP, with a bounded ring buffer.

Purpose
    Hide every difference between a local file, a USB/V4L2 camera and an RTSP
    stream behind one iterator of ``(frame_id, timestamp, bgr_frame)``. The
    capture side must never block the inference side, so frames land in a small
    ring buffer and the oldest frame is dropped when the reader falls behind —
    this is the "keep latency bounded, never queue to OOM" policy the runbook
    refers to.

Inputs
    ``VideoCfg`` (source string, fps_cap, ring_size, loop) from the config.

Outputs
    ``VideoSource.read() -> Optional[Frame]`` and the iterator protocol; every
    ``Frame`` carries ``frame_id`` (monotonic, pre-drop numbering) which is the
    correlation id used in logs, the DB and the WebSocket payloads.

Callers
    ``retail_intel.pipeline.scheduler`` (capture thread), ``scripts/benchmark_device.py``,
    ``cli.py demo/serve``.

Verification
    ``tests/test_pipeline_smoke.py`` reads the sample clip through this class and
    asserts frame ids are strictly increasing and the ring never exceeds
    ``ring_size``. ``--source 0`` opens a camera; ``--source rtsp://...`` opens a
    stream (both are thin wrappers over ``cv2.VideoCapture``).
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Iterator, Optional, Tuple

import cv2
import numpy as np

from ..logging_setup import get_logger

log = get_logger("io.video_source")

__all__ = ["Frame", "VideoSource", "RingBuffer", "is_stream_source"]


@dataclass(frozen=True)
class Frame:
    """One captured frame plus the metadata every downstream stage needs."""

    frame_id: int
    ts: float                 # wall-clock seconds when the frame was read
    image: np.ndarray         # BGR uint8, (H, W, 3), original resolution
    source: str = ""
    dropped_before: int = 0   # frames the ring buffer dropped since the last read


def is_stream_source(source: str) -> bool:
    """True for camera indices (``"0"``), RTSP/HTTP streams, or ``/dev/video*``."""
    s = str(source)
    if s.isdigit():
        return True
    if s.startswith(("rtsp://", "rtmp://", "http://", "https://", "/dev/video")):
        return True
    return False


class RingBuffer:
    """Thread-safe fixed-capacity frame buffer with drop-oldest back-pressure.

    ``put`` never blocks: when the buffer is full the oldest frame is discarded
    and the drop counter is incremented. That counter travels with the next frame
    so the dashboard can show an honest "frames dropped" number instead of
    pretending the pipeline kept up.
    """

    def __init__(self, capacity: int = 8) -> None:
        if capacity < 1:
            raise ValueError("ring capacity must be >= 1")
        self.capacity = int(capacity)
        self._buf: Deque[Frame] = deque(maxlen=self.capacity)
        self._lock = threading.Lock()
        self.dropped = 0

    def put(self, frame: Frame) -> int:
        """Insert a frame; returns 1 if this insertion evicted the oldest frame, else 0."""
        evicted = 0
        with self._lock:
            if len(self._buf) == self.capacity:
                self._buf.popleft()
                self.dropped += 1
                evicted = 1
            self._buf.append(frame)
        return evicted

    def get(self, timeout: float = 0.5) -> Optional[Frame]:
        """Pop the oldest frame, waiting up to ``timeout`` seconds."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._lock:
                if self._buf:
                    return self._buf.popleft()
            time.sleep(0.002)
        return None

    def __len__(self) -> int:  # pragma: no cover - trivial
        with self._lock:
            return len(self._buf)

    def stats(self) -> dict:
        with self._lock:
            return {"depth": len(self._buf), "capacity": self.capacity, "dropped": self.dropped}


class VideoSource:
    """Uniform reader over file / camera / RTSP, with optional loop and FPS cap.

    Parameters
    ----------
    source:
        File path, camera index as a string (``"0"``), or an RTSP/HTTP URL.
    width, height:
        Target capture size. Files are read at native size; streams are asked to
        deliver this size, which cuts decode cost and upstream bandwidth.
    fps_cap:
        Upper bound on the read rate. ``0`` means "as fast as the source allows"
        (used by the benchmark, which wants throughput, not real time).
    loop:
        Restart a *file* from frame 0 on EOF (the demo clip is short). Streams and
        cameras ignore it.
    ring_size:
        Depth of the internal ring buffer used by :meth:`start_thread`.
    """

    def __init__(
        self,
        source: str,
        width: int = 640,
        height: int = 640,
        fps_cap: int = 30,
        loop: bool = True,
        ring_size: int = 8,
    ) -> None:
        self.source = str(source)
        self.width = int(width)
        self.height = int(height)
        self.fps_cap = int(fps_cap)
        self.loop = bool(loop)
        self.stream = is_stream_source(self.source)
        self.ring = RingBuffer(ring_size)
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_id = 0
        self._next_deadline = 0.0
        self._stopped = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._native_fps = 30.0
        self._rewinds = 0
        if not self.stream and not Path(self.source).exists():
            raise FileNotFoundError(f"video source not found: {self.source}")

    # -- lifecycle ---------------------------------------------------------- #
    def open(self) -> "VideoSource":
        """Open the underlying ``cv2.VideoCapture`` and apply the FPS cap budget."""
        if self.stream:
            self._cap = cv2.VideoCapture(int(self.source) if self.source.isdigit() else self.source)
        else:
            self._cap = cv2.VideoCapture(str(Path(self.source)))
        if not self._cap.isOpened():
            raise RuntimeError(f"could not open video source: {self.source}")
        if self.stream:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._native_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
        return self

    def close(self) -> None:
        """Stop the reader thread (if any) and release the capture handle."""
        self._stopped.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "VideoSource":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()

    # -- properties --------------------------------------------------------- #
    @property
    def native_fps(self) -> float:
        """Source frame rate as reported by the container (falls back to 30)."""
        return self._native_fps

    @property
    def resolution(self) -> Tuple[int, int]:
        """``(width, height)`` of the frames as delivered by the source."""
        if self._cap is None:
            return (self.width, self.height)
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (w or self.width, h or self.height)

    @property
    def frame_id(self) -> int:
        """Id that the *next* frame read will carry."""
        return self._frame_id

    # -- reading ------------------------------------------------------------ #
    def read(self) -> Optional[Frame]:
        """Read one frame, honouring the FPS cap and the loop policy.

        Returns ``None`` at end-of-file when ``loop`` is false, or if the source
        stops delivering frames (camera unplugged, stream dropped).
        """
        if self._cap is None:
            self.open()
        assert self._cap is not None

        if self.fps_cap > 0:
            now = time.perf_counter()
            if self._next_deadline > now:
                time.sleep(min(self._next_deadline - now, 0.25))
            self._next_deadline = max(self._next_deadline, now) + 1.0 / self.fps_cap

        ok, img = self._cap.read()
        if not ok or img is None:
            if self.loop and not self.stream:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, img = self._cap.read()
                self._rewinds += 1
                if not ok or img is None:
                    return None
            else:
                return None

        frame = Frame(
            frame_id=self._frame_id,
            ts=time.time(),
            image=img,
            source=self.source,
            dropped_before=self.ring.dropped,
        )
        self._frame_id += 1
        return frame

    def __iter__(self) -> Iterator[Frame]:
        while not self._stopped.is_set():
            frame = self.read()
            if frame is None:
                return
            yield frame

    # -- threaded capture --------------------------------------------------- #
    def start_thread(self) -> threading.Thread:
        """Start the capture thread that fills the ring buffer.

        The thread owns the decode; consumers call :meth:`next_frame`. This is what
        lets the scheduler keep decode and inference on separate cores, and the
        ring's drop-oldest policy is what keeps end-to-end latency bounded when
        inference is slower than capture.
        """

        def _run() -> None:
            while not self._stopped.is_set():
                frame = self.read()
                if frame is None:
                    log.info("capture reached end of source", extra={"stage": "capture"})
                    break
                self.ring.put(frame)
            self._stopped.set()

        self._thread = threading.Thread(target=_run, name="capture", daemon=True)
        self._thread.start()
        return self._thread

    def next_frame(self, timeout: float = 0.5) -> Optional[Frame]:
        """Blocking pop from the ring (capture thread must be running)."""
        return self.ring.get(timeout=timeout)

    def stop(self) -> None:
        """Signal the capture thread to stop (idempotent)."""
        self._stopped.set()

    def stats(self) -> dict:
        """Ring-buffer and source stats for ``/api/state`` and the benchmark JSON."""
        st = self.ring.stats()
        st.update(
            {
                "source": self.source,
                "stream": self.stream,
                "native_fps": round(self._native_fps, 2),
                "frames_read": self._frame_id,
            }
        )
        return st


def make_sample_clip(
    images: np.ndarray,
    out_path: str,
    fps: float = 12.0,
) -> str:
    """Write a BGR image sequence to an mp4 (used by ``scripts/make_queue_labels.py``).

    Kept here so the demo clip and the benchmark clip are produced by exactly the
    same encoder settings the reader is verified against.
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    h, w = images[0].shape[:2]
    # mp4v is the only codec guaranteed present in a bare OpenCV build; avc1 would
    # be smaller but is optional in the wheel and must not become a hard dependency.
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"could not open video writer for {out}")
    try:
        for img in images:
            writer.write(img)
    finally:
        writer.release()
    if not out.exists() or os.path.getsize(out) == 0:
        raise RuntimeError(f"wrote an empty clip to {out}")
    return str(out)
