"""Tracker tests: id stability, occlusion survival, no double counting.

Purpose
    A queue count is only as stable as its ids. These tests replay trajectories whose
    correct id assignment is unambiguous and assert the tracker never splits or merges
    them.
Inputs
    Synthetic box trajectories.
Outputs
    Assertions only.
Callers
    ``make test``.
Verification
    This is the verification for ``tasks/queue/tracker.py``.
"""

from __future__ import annotations

import numpy as np

from retail_intel.tasks.queue.tracker import IoUTracker


def _step(boxes: np.ndarray) -> np.ndarray:
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def test_single_person_keeps_one_id():
    """A person walking across the frame keeps a single id for 20 frames."""
    tr = IoUTracker(min_hits=2, max_age=5)
    for i in range(20):
        x = 20 + i * 4
        out = tr.update(_step([[x, 50, x + 30, 150]]), np.array([0.9], dtype=np.float32))
    assert len(out.tracks) == 1
    assert out.tracks[0].track_id == 1
    assert tr.total_created == 1
    assert out.tracks[0].state == "confirmed"


def test_two_crossing_people_keep_separate_ids():
    """Two people crossing keep one id each — no switch, no duplicate."""
    tr = IoUTracker(min_hits=2, max_age=5, iou_thresh=0.2)
    justice_l, justice_r = [], []
    for i in range(24):
        left = [20 + i * 6.0, 50, 60 + i * 6.0, 150]
        right = [200 - i * 6.0, 55, 240 - i * 6.0, 155]
        out = tr.update(_step([left, right]), np.asarray([0.9, 0.88], dtype=np.float32))
        justice_l.append(len(out.tracks))
        justice_r.append(out.n_new)
    assert max(justice_l) == 2
    # Two creations at frame 1 only: nothing new after the crossing.
    assert sum(justice_r) == 2


def test_dropout_survives_max_age():
    """A five-frame detector dropout does not create a second id."""
    tr = IoUTracker(min_hits=2, max_age=6)
    for i in range(6):
        tr.update(_step([[40 + i * 2, 50, 70 + i * 2, 150]]), np.array([0.9], dtype=np.float32))
    for _ in range(5):
        out = tr.update(np.zeros((0, 4), np.float32), np.zeros((0,), np.float32))
    assert len(out.tracks) == 1
    assert out.tracks[0].time_since_update == 5
    out = tr.update(_step([[52, 50, 82, 150]]), np.array([0.9], dtype=np.float32))
    assert tr.total_created == 1
    assert out.n_matched == 1


def test_track_dies_after_max_age_and_reentry_is_new():
    """Beyond ``max_age`` the track is gone; a re-entry is a new arrival (by design)."""
    tr = IoUTracker(min_hits=1, max_age=3)
    tr.update(_step([[40, 50, 70, 150]]), np.array([0.9], dtype=np.float32))
    lost_events = 0
    for _ in range(5):
        out = tr.update(np.zeros((0, 4), np.float32), np.zeros((0,), np.float32))
        lost_events += out.n_lost
    assert len(out.tracks) == 0
    # ``n_lost`` is per-update: the track is reported lost once, on the update where it
    # crosses max_age, which is why the event is counted across the loop.
    assert lost_events == 1
    assert tr.total_lost == 1
    out = tr.update(_step([[40, 50, 70, 150]]), np.array([0.9], dtype=np.float32))
    assert out.tracks[0].track_id != 1


def test_low_score_cannot_start_a_track():
    """A weak detection may continue a track but never create one (ByteTrack stage 2)."""
    tr = IoUTracker(high_thresh=0.5, low_thresh=0.1, min_hits=1)
    out = tr.update(_step([[10, 10, 40, 60]]), np.array([0.3], dtype=np.float32))
    assert len(out.tracks) == 0
    assert out.n_new == 0


def test_low_score_keeps_an_existing_track_alive():
    """One weak detection prevents an id switch during a partial occlusion."""
    tr = IoUTracker(high_thresh=0.5, low_thresh=0.1, min_hits=1)
    tr.update(_step([[10, 10, 40, 60]]), np.array([0.9], dtype=np.float32))
    out = tr.update(_step([[12, 10, 42, 60]]), np.array([0.25], dtype=np.float32))
    assert len(out.tracks) == 1
    assert out.tracks[0].track_id == 1
    assert tr.total_created == 1


def test_confirmed_requires_min_hits():
    """A tentative track is not counted until it has been matched min_hits times."""
    tr = IoUTracker(min_hits=3, max_age=5)
    out = tr.update(_step([[10, 10, 40, 60]]), np.array([0.9], dtype=np.float32))
    assert out.tracks[0].state == "tentative"
    assert out.active == []
    for i in range(2):
        out = tr.update(_step([[12 + i, 10, 42 + i, 60]]), np.array([0.9], dtype=np.float32))
    assert out.tracks[0].state == "confirmed"
    assert len(out.active) == 1


def test_reset_clears_state():
    """``reset`` returns the tracker to its initial state (ids restart at 1)."""
    tr = IoUTracker(min_hits=1)
    tr.update(_step([[10, 10, 40, 60]]), np.array([0.9], dtype=np.float32))
    tr.reset()
    assert tr.tracks == []
    out = tr.update(_step([[10, 10, 40, 60]]), np.array([0.9], dtype=np.float32))
    assert out.tracks[0].track_id == 1


def test_mismatched_input_lengths_raise():
    """A programming error (boxes without scores) fails loudly, not silently."""
    tr = IoUTracker()
    try:
        tr.update(_step([[0, 0, 10, 10]]), np.array([0.5, 0.5], dtype=np.float32))
    except ValueError as exc:
        assert "disagree" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")
