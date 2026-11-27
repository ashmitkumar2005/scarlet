"""Lightweight IoU tracker with a ByteTrack-style two-stage association.

Purpose
    A frame-by-frame queue count that just tallies detections flickers by ±2 every
    time the detector blinks. Tracking gives each shopper a stable id, so the count is
    "how many distinct people are in the lane" rather than "how many boxes did we get
    this frame", and the arrival rate that feeds Little's law becomes measurable
    (an arrival is a track entering the ROI, not a detection appearing).

Inputs
    Per frame: ``boxes (N, 4)`` in frame pixels, ``scores (N,)``, and a frame timestamp.

Outputs
    :class:`TrackerOutput` with the live tracks (id, box, hits, age, whether they were
    updated this frame) and counters for new/lost tracks.

Callers
    ``tasks.queue.counter.QueueCounter`` (which owns the ROI logic),
    ``tests/test_tracker.py``.

Verification
    ``tests/test_tracker.py`` replays synthetic trajectories (constant velocity, a
    crossing pair, a 5-frame detector dropout, a re-entry) and asserts: one id per
    person, no id switch on crossing, the id survives the dropout, and a person who
    leaves and returns after ``max_age`` gets a new id (which is correct — they are a
    new arrival for queueing purposes).

Why not full ByteTrack / Kalman
    ByteTrack's contribution is the low-score association stage, and that is the part
    that matters when the detector is a 1 MB nano model whose recall dips on occluded
    legs. The Kalman filter adds a motion model that, at 2-10 FPS on a fixed camera,
    is barely better than a constant-velocity extrapolation of the last two boxes — so
    that is what we use, in ~10 lines instead of ~300.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ...logging_setup import get_logger

log = get_logger("queue.tracker")

__all__ = ["Track", "TrackerOutput", "IoUTracker"]


@dataclass
class Track:
    """One tracked person. ``state`` follows ByteTrack's tentative/confirmed/lost cycles."""

    track_id: int
    box: np.ndarray
    score: float
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    state: str = "tentative"
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    trail: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=16))
    first_seen_frame: int = 0
    last_frame: int = 0

    @property
    def anchor(self) -> Tuple[float, float]:
        """Bottom-centre point: the person's floor position (see roi.ROI)."""
        return (float((self.box[0] + self.box[2]) * 0.5), float(self.box[3]))

    def as_dict(self) -> Dict[str, object]:
        return {
            "id": int(self.track_id),
            "box": [round(float(v), 1) for v in self.box],
            "score": round(float(self.score), 3),
            "state": self.state,
            "hits": int(self.hits),
            "age": int(self.age),
            "missed": int(self.time_since_update),
        }


@dataclass
class TrackerOutput:
    """Result of one ``update`` call."""

    tracks: List[Track]
    n_new: int = 0
    n_lost: int = 0
    n_matched: int = 0

    @property
    def active(self) -> List[Track]:
        """Confirmed tracks seen in this frame (or the previous one) — what gets counted."""
        return [t for t in self.tracks if t.state == "confirmed" and t.time_since_update <= 1]

    def as_dict(self) -> Dict[str, object]:
        return {
            "n_tracks": len(self.tracks),
            "n_active": len(self.active),
            "n_new": int(self.n_new),
            "n_lost": int(self.n_lost),
            "n_matched": int(self.n_matched),
        }


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between ``(N, 4)`` and ``(M, 4)`` boxes."""
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0).astype(np.float32)


def _greedy_match(iou: np.ndarray, thresh: float) -> List[Tuple[int, int]]:
    """Greedy highest-IoU-first matching. Returns ``[(track_row, det_col), ...]``.

    Greedy rather than Hungarian: with <= ~30 people in a lane the cost difference is
    irrelevant, and greedy is the association rule ByteTrack itself uses for its
    second stage, so the behaviour is the published one instead of an approximation
    of it.
    """
    if iou.size == 0:
        return []
    pairs: List[Tuple[int, int]] = []
    work = iou.copy()
    while True:
        idx = int(np.argmax(work))
        r, c = np.unravel_index(idx, work.shape)
        if work[r, c] < thresh:
            break
        pairs.append((int(r), int(c)))
        work[r, :] = -1.0
        work[:, c] = -1.0
    return pairs


class IoUTracker:
    """Two-stage IoU tracker with constant-velocity prediction.

    Parameters
    ----------
    iou_thresh:
        IoU needed to associate a detection with a predicted track (stage 1).
    low_thresh:
        Detections scoring below ``high_thresh`` but above this are used in stage 2 to
        keep an existing track alive. They can never *start* a track, so a burst of
        low-confidence false positives cannot inflate the queue count.
    high_thresh:
        Minimum score to start a new track.
    max_age:
        Frames a track may go unmatched before it is dropped.
    min_hits:
        Matches needed before a tentative track is confirmed (and counted).
    """

    def __init__(
        self,
        iou_thresh: float = 0.30,
        high_thresh: float = 0.45,
        low_thresh: float = 0.15,
        max_age: int = 15,
        min_hits: int = 3,
        use_velocity: bool = True,
    ):
        self.iou_thresh = float(iou_thresh)
        self.high_thresh = float(high_thresh)
        self.low_thresh = float(low_thresh)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self.use_velocity = bool(use_velocity)
        self.tracks: List[Track] = []
        self._next_id = 1
        self._frame = 0
        self.total_created = 0
        self.total_lost = 0

    # -- internals ---------------------------------------------------------- #
    def _predict(self, track: Track) -> np.ndarray:
        """Constant-velocity extrapolation of the last box (identity if velocity is off)."""
        if not self.use_velocity:
            return track.box
        pred = track.box + track.velocity
        # Clamp the predicted width/height so a noisy velocity cannot invert the box.
        if pred[2] <= pred[0] or pred[3] <= pred[1]:
            return track.box
        return pred

    def _new_track(self, box: np.ndarray, score: float, frame_id: int) -> Track:
        t = Track(
            track_id=self._next_id,
            box=box.astype(np.float32).copy(),
            score=float(score),
            first_seen_frame=int(frame_id),
            last_frame=int(frame_id),
        )
        t.trail.append(t.anchor)
        self._next_id += 1
        self.total_created += 1
        return t

    # -- public API --------------------------------------------------------- #
    def update(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        frame_id: Optional[int] = None,
    ) -> TrackerOutput:
        """Advance the tracker by one frame and return the association result."""
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        if boxes.shape[0] != scores.shape[0]:
            raise ValueError(f"boxes ({boxes.shape[0]}) and scores ({scores.shape[0]}) disagree")
        self._frame += 1
        frame_id = self._frame if frame_id is None else int(frame_id)
        n_new = n_lost = 0

        # ---- stage 1: high-confidence detections against predicted tracks ----
        high = np.nonzero(scores >= self.high_thresh)[0]
        ordered_tracks = list(self.tracks)
        pred_boxes = np.array([self._predict(t) for t in ordered_tracks], dtype=np.float32).reshape(-1, 4)
        iou = _iou_matrix(pred_boxes, boxes[high]) if ordered_tracks and high.size else np.zeros((len(ordered_tracks), 0), np.float32)
        matches = _greedy_match(iou, self.iou_thresh)

        unmatched_tracks = set(range(len(ordered_tracks)))
        unmatched_high = set(range(high.size))
        matched_pairs: List[Tuple[int, int]] = []  # (track list index, detection global index)
        for r, c in matches:
            matched_pairs.append((r, int(high[c])))
            unmatched_tracks.discard(r)
            unmatched_high.discard(c)

        # ---- stage 2: low-confidence detections rescue unmatched tracks ----
        low = np.nonzero((scores < self.high_thresh) & (scores >= self.low_thresh))[0]
        if unmatched_tracks and low.size:
            rem_rows = sorted(unmatched_tracks)
            rem_pred = np.array([self._predict(ordered_tracks[r]) for r in rem_rows], dtype=np.float32)
            iou2 = _iou_matrix(rem_pred, boxes[low])
            # A slightly looser gate for stage 2: the point is continuity, not precision.
            for r2, c2 in _greedy_match(iou2, self.iou_thresh * 0.8):
                matched_pairs.append((rem_rows[r2], int(low[c2])))
                unmatched_tracks.discard(rem_rows[r2])

        # ---- update matched tracks ----
        matched_rows = {p[0] for p in matched_pairs}
        for r, det_i in matched_pairs:
            t = ordered_tracks[r]
            new_box = boxes[det_i]
            old_centre = (t.box[:2] + t.box[2:]) * 0.5
            new_centre = (new_box[:2] + new_box[2:]) * 0.5
            # Exponential smoothing of the centre displacement = the velocity estimate.
            # A box shifts by (dx, dy, dx, dy), hence the tiled delta.
            delta = np.tile((new_centre - old_centre).astype(np.float32), 2)
            t.velocity = 0.6 * t.velocity + 0.4 * delta
            t.box = new_box.copy()
            t.score = float(scores[det_i])
            t.hits += 1
            t.age += 1
            t.time_since_update = 0
            t.last_frame = frame_id
            t.trail.append(t.anchor)
            if t.state == "tentative" and t.hits >= self.min_hits:
                t.state = "confirmed"

        # ---- age unmatched tracks / drop the dead ----
        survivors: List[Track] = []
        for r, t in enumerate(ordered_tracks):
            if r in matched_rows:
                survivors.append(t)
                continue
            t.time_since_update += 1
            t.age += 1
            if t.time_since_update > self.max_age:
                n_lost += 1
                self.total_lost += 1
                continue
            if t.state == "confirmed" and t.time_since_update > 1:
                # A confirmed track that missed a frame is "lost" but kept: one dropped
                # detection from an occlusion must not spawn a second id.
                t.state = "confirmed"
            survivors.append(t)

        # ---- brand-new tracks from unmatched high-confidence detections ----
        for c in sorted(unmatched_high):
            t = self._new_track(boxes[int(high[c])], float(scores[int(high[c])]), frame_id)
            if self.min_hits <= 1:
                t.state = "confirmed"
            survivors.append(t)
            n_new += 1

        self.tracks = survivors
        return TrackerOutput(tracks=self.tracks, n_new=n_new, n_lost=n_lost, n_matched=len(matched_pairs))

    def reset(self) -> None:
        """Clear all state (used between clips so ids do not leak across sequences)."""
        self.tracks = []
        self._next_id = 1
        self._frame = 0
        self.total_created = 0
        self.total_lost = 0

    def stats(self) -> Dict[str, int]:
        return {
            "live_tracks": len(self.tracks),
            "confirmed": sum(1 for t in self.tracks if t.state == "confirmed"),
            "created": int(self.total_created),
            "lost": int(self.total_lost),
        }