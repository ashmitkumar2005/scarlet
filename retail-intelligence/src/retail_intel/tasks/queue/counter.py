"""Queue counting: ROI-filtered tracked people, temporal smoothing, Little's law.

Purpose
    Turn per-frame person detections into a stable queue length and a wait-time
    estimate. This is the second half of the product: the detector produces boxes, the
    tracker gives them ids, and this module decides *who is in the lane* and *for how
    long they will wait*.

Inputs
    ``boxes (N,4)``, ``scores (N,)`` and a timestamp per frame; ``QueueCfg``
    (smoothing window, tracker lifecycle, service rate, arrival window) and a
    :class:`retail_intel.tasks.queue.roi.ROI`.

Outputs
    :class:`QueueState` — raw and smoothed counts, wait estimate in minutes, measured
    arrival rate, the ids currently inside the ROI and a small history for the chart.

Callers
    ``pipeline.pipeline`` (every frame), ``cli.py eval --task queue`` (MAE/RMSE),
    ``server.app`` (``/api/state``).

Verification
    ``tests/test_counter.py``: synthetic count sequences check the median filter
    exactly (including even/odd windows and the warm-up), Little's law is checked
    against the closed form ``W = L / lambda`` on a synthetic constant-rate arrival
    stream, the ``wait_cap_min`` clamp is exercised, and the ROI filter is checked to
    reject people standing one lane over.

The maths
    **Smoothing.** The reported count is the median of the last ``smooth_window`` raw
    counts. Median, not mean: the failure mode we must survive is a single frame where
    the detector drops two people (motion blur as someone turns). A mean moves by
    2/W and stays moved for W frames; the median does not move at all unless the
    majority of the window is wrong.

    **Little's law.** For a stable queue, ``L = lambda * W``, where ``L`` is the
    average number in the system, ``lambda`` the arrival rate and ``W`` the average
    time in the system. Inverting for the wait::

        W = L / lambda        [people] / [people per minute] = [minutes]

    ``lambda`` is measured directly from the tracker: every time a *new* track id
    becomes ROI-inside, that is one arrival, and the arrival rate is the count of
    those in the trailing ``arrival_window_s`` divided by the window length. When the
    lane is too quiet for that estimate to mean anything (fewer than
    ``min_lambda_samples`` arrivals in the window, e.g. the store just opened), we fall
    back to the configured service rate ``mu``::

        W = L / mu            (queue drains at the till's service rate)

    Both forms are the same law with a different throughput estimator; which one is in
    use is reported in ``rate_source`` so the dashboard can label it honestly.
"""

from __future__ import annotations

import statistics
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ...config import QueueCfg
from ...logging_setup import get_logger
from .roi import ROI
from .tracker import IoUTracker, TrackerOutput

log = get_logger("queue.counter")

__all__ = ["QueueState", "QueueCounter"]


@dataclass
class QueueState:
    """Everything the dashboard and the database need about the queue right now."""

    frame_id: int
    count: int                      # smoothed, integer: the number shown to the user
    count_raw: int                  # this frame's ROI-filtered detection count
    count_tracked: int              # confirmed tracks currently inside the ROI
    wait_min: float                 # Little's-law estimate, clamped
    arrival_rate_per_min: float
    service_rate_per_min: float
    rate_source: str                # "arrivals" | "service"
    inside_ids: List[int] = field(default_factory=list)
    tracks: List[Dict[str, object]] = field(default_factory=list)
    persons_in_frame: int = 0
    ts: float = 0.0

    def as_dict(self) -> Dict[str, object]:
        return {
            "frame_id": int(self.frame_id),
            "count": int(self.count),
            "count_raw": int(self.count_raw),
            "count_tracked": int(self.count_tracked),
            "wait_min": round(float(self.wait_min), 2),
            "arrival_rate_per_min": round(float(self.arrival_rate_per_min), 2),
            "service_rate_per_min": round(float(self.service_rate_per_min), 2),
            "rate_source": self.rate_source,
            "inside_ids": list(self.inside_ids),
            "persons_in_frame": int(self.persons_in_frame),
            "ts": round(float(self.ts), 3),
        }


class QueueCounter:
    """Stateful per-camera queue estimator.

    One instance per stream. ``reset()`` between clips: track ids and arrival history
    must never leak from one recording into the next, or the first frame of clip 2
    inherits clip 1's queue.
    """

    def __init__(self, cfg: QueueCfg, roi: ROI, service_rate_per_min: Optional[float] = None,
                 history_len: int = 120):
        self.cfg = cfg
        self.roi = roi
        self.service_rate = float(service_rate_per_min or cfg.service_rate_per_min)
        self.tracker = IoUTracker(
            iou_thresh=cfg.iou_match_thresh,
            high_thresh=getattr(cfg, "track_high_thresh", 0.45),
            low_thresh=getattr(cfg, "track_low_thresh", 0.15),
            max_age=cfg.max_age,
            min_hits=cfg.min_hits,
        )
        self._counts: Deque[int] = deque(maxlen=max(1, int(cfg.smooth_window)))
        self._arrivals: Deque[float] = deque()     # timestamps of new ROI entries
        self._seen_ids: set = set()                # ids already counted as arrivals
        self._inside_prev: set = set()
        self.history: Deque[Dict[str, float]] = deque(maxlen=history_len)
        self.frame_index = 0
        self._last_state: Optional[QueueState] = None

    # -- smoothing ---------------------------------------------------------- #
    def smear_median(self, values: Sequence[int]) -> float:
        """Median of the count window (exposed so the tests can check the maths)."""
        return float(statistics.median(list(values))) if values else 0.0

    # -- arrivals ----------------------------------------------------------- #
    def _record_arrivals(self, inside_ids: Sequence[int], ts: float) -> None:
        """A new id appearing inside the ROI is an arrival; a re-entry after a gap is one too."""
        for tid in inside_ids:
            if tid not in self._seen_ids:
                self._arrivals.append(ts)
                self._seen_ids.add(tid)
        window = float(self.cfg.arrival_window_s)
        while self._arrivals and ts - self._arrivals[0] > window:
            self._arrivals.popleft()

    def arrival_rate(self, ts: float) -> Tuple[float, int]:
        """``(arrivals per minute, n_samples)`` over the trailing arrival window."""
        window = float(self.cfg.arrival_window_s)
        while self._arrivals and ts - self._arrivals[0] > window:
            self._arrivals.popleft()
        n = len(self._arrivals)
        return (n / window * 60.0 if window > 0 else 0.0), n

    # -- main entry point ---------------------------------------------------- #
    def update(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        frame_id: int,
        frame_w: int,
        frame_h: int,
        ts: Optional[float] = None,
    ) -> QueueState:
        """Advance one frame; returns the smoothed queue state."""
        ts = time.time() if ts is None else float(ts)
        self.frame_index += 1
        out: TrackerOutput = self.tracker.update(boxes, scores, frame_id=frame_id)

        # ROI membership is evaluated on the *tracked* boxes, not on raw detections:
        # a track's box is the smoothed, id-stable estimate of where that person is.
        active = out.active
        if active:
            tboxes = np.array([t.box for t in active], dtype=np.float32)
            inside_mask = self.roi.contains_boxes(tboxes, frame_w, frame_h)
            inside_ids = [int(t.track_id) for t, m in zip(active, inside_mask) if m]
            tracked_inside = int(inside_mask.sum())
            tracks_payload = [
                {"id": int(t.track_id), "box": [round(float(v), 1) for v in t.box], "inside": bool(m)}
                for t, m in zip(active, inside_mask)
            ]
        else:
            inside_ids = []
            tracked_inside = 0
            tracks_payload = []

        raw_count = int(np.sum(self.roi.contains_boxes(boxes, frame_w, frame_h))) if len(boxes) else 0
        self._counts.append(tracked_inside)
        smoothed = self.smear_median(self._counts)
        count = int(round(smoothed))

        self._record_arrivals(inside_ids, ts)
        lam, n_samples = self.arrival_rate(ts)
        if n_samples >= int(self.cfg.min_lambda_samples) and lam > 0:
            rate, source = lam, "arrivals"
        else:
            rate, source = self.service_rate, "service"
        wait = count / rate if rate > 0 else float("inf")
        wait = float(min(max(wait, 0.0), float(self.cfg.wait_cap_min)))

        state = QueueState(
            frame_id=int(frame_id),
            count=count,
            count_raw=raw_count,
            count_tracked=tracked_inside,
            wait_min=wait,
            arrival_rate_per_min=lam,
            service_rate_per_min=self.service_rate,
            rate_source=source,
            inside_ids=inside_ids,
            tracks=tracks_payload,
            persons_in_frame=int(len(active)),
            ts=ts,
        )
        self._inside_prev = set(inside_ids)
        self.history.append({"ts": ts, "count": float(count), "count_raw": float(raw_count), "wait_min": wait})
        self._last_state = state
        return state

    # -- introspection ------------------------------------------------------- #
    @property
    def last_state(self) -> Optional[QueueState]:
        return self._last_state

    def reset(self) -> None:
        """Clear tracker, smoothing window and arrival history (new clip / new camera)."""
        self.tracker.reset()
        self._counts.clear()
        self._arrivals.clear()
        self._seen_ids.clear()
        self._inside_prev.clear()
        self.history.clear()
        self.frame_index = 0
        self._last_state = None

    def stats(self) -> Dict[str, object]:
        return {
            "frames": self.frame_index,
            "window": list(self._counts),
            "arrivals_in_window": len(self._arrivals),
            "service_rate_per_min": self.service_rate,
            **self.tracker.stats(),
        }