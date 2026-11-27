"""Counter tests: median smoothing, Little's law, ROI filtering.

Purpose
    The queue number shown to a store manager is produced here; these tests pin the
    smoothing maths, the wait-time formula and the ROI filter against hand-computed
    values.
Inputs
    Synthetic counts, boxes and timestamps (no detector, no video).
Outputs
    Assertions only.
Callers
    ``make test``.
Verification
    This is the verification for ``tasks/queue/counter.py`` and, indirectly,
    ``tasks/queue/roi.py``'s anchor rule.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from retail_intel.tasks.queue.counter import QueueCounter
from retail_intel.tasks.queue.roi import ROI


def _roi() -> ROI:
    """A left-half ROI covering y in [0.4, 0.95] and x in [0, 0.5]."""
    return ROI.from_config([[0.0, 0.40], [0.50, 0.40], [0.50, 0.95], [0.0, 0.95]], anchor="bottom_center")


def _person(x: float, y_bottom: float = 0.8, w: int = 100, h: int = 100, size: int = 200) -> np.ndarray:
    """A person box whose bottom-centre is at ``(x, y_bottom)`` in normalised coords."""
    cx, cy = x * size, y_bottom * size
    return np.asarray([[cx - w / 2, cy - h, cx + w / 2, cy]], dtype=np.float32)


def test_median_smoothing_odd_window(queue_cfg):
    """With window 3 the reported count is the median of the last three raw counts."""
    counter = QueueCounter(queue_cfg, _roi())
    counter._counts.extend([0, 0, 5])
    assert counter.smear_median(counter._counts) == 0.0
    counter._counts.clear()
    counter._counts.extend([5, 5, 1])
    assert counter.smear_median(counter._counts) == 5.0


def test_smoothing_rejects_single_frame_dropout(queue_cfg):
    """A one-frame detection dropout does not move the smoothed count."""
    cfg = queue_cfg
    counter = QueueCounter(cfg, _roi())
    counts = []
    layout = [3, 3, 3, 0, 3, 3, 3]      # frame 4 loses everyone (motion blur / occlusion)
    for i, expected in enumerate(layout):
        boxes = np.concatenate([_person(0.1 + 0.15 * k) for k in range(expected)]) if expected else np.zeros((0, 4), np.float32)
        scores = np.full(len(boxes), 0.9, dtype=np.float32)
        state = counter.update(boxes, scores, frame_id=i, frame_w=200, frame_h=200, ts=i * 0.5)
        counts.append(state.count)
    assert counts[-1] == 3, counts
    assert max(counts) == 3


def test_roi_filter_excludes_people_outside(queue_cfg):
    """A person standing to the right of the ROI is not counted."""
    counter = QueueCounter(queue_cfg, _roi())
    inside = _person(0.2)
    outside = _person(0.9)
    boxes = np.concatenate([inside, outside])
    scores = np.full(2, 0.9, dtype=np.float32)
    for i in range(4):
        state = counter.update(boxes, scores, frame_id=i, frame_w=200, frame_h=200, ts=i * 0.5)
    assert state.count_raw == 1
    assert state.count_tracked == 1


def test_anchor_rule_uses_bottom_centre(queue_cfg):
    """A box whose centre is inside but whose feet are below the ROI is not counted."""
    roi = ROI.from_config([[0.0, 0.0], [1.0, 0.0], [1.0, 0.5], [0.0, 0.5]], anchor="bottom_center")
    counter = QueueCounter(queue_cfg, roi)
    tall = np.asarray([[40, 10, 80, 190]], dtype=np.float32)   # centre y=100 inside, feet y=190 outside
    scores = np.array([0.9], dtype=np.float32)
    state = counter.update(tall, scores, frame_id=0, frame_w=200, frame_h=200, ts=0.0)
    assert state.count_raw == 0


def test_littles_law_arrival_rate(queue_cfg):
    """W = L / lambda with lambda measured from arrivals inside the window."""
    cfg = queue_cfg
    counter = QueueCounter(cfg, _roi())
    # Four distinct people arrive over 10 s; they stay in the ROI the whole time.
    boxes = np.concatenate([_person(0.1), _person(0.2), _person(0.3), _person(0.4)])
    scores = np.full(4, 0.9, dtype=np.float32)
    state = None
    for i in range(20):
        state = counter.update(boxes, scores, frame_id=i, frame_w=200, frame_h=200, ts=i * 0.5)
    assert state is not None
    # 4 arrivals in a 10 s window = 24 per minute; L = 4 -> W = 4/24 min = 10 s.
    assert state.rate_source == "arrivals"
    assert state.arrival_rate_per_min == pytest.approx(24.0, rel=0.25)
    assert state.wait_min == pytest.approx(state.count / state.arrival_rate_per_min, rel=1e-6)


def test_littles_law_falls_back_to_service_rate(queue_cfg):
    """With too few arrivals the configured service rate is used and labelled as such."""
    # Demand 10 arrivals before trusting the measured rate; this clip provides 2.
    cfg = dataclasses.replace(queue_cfg, min_lambda_samples=10)
    counter = QueueCounter(cfg, _roi())
    boxes = np.concatenate([_person(0.1), _person(0.2)])
    scores = np.full(2, 0.9, dtype=np.float32)
    state = None
    for i in range(6):
        state = counter.update(boxes, scores, frame_id=i, frame_w=200, frame_h=200, ts=i * 0.1)
    assert state is not None
    assert state.rate_source == "service"
    assert state.wait_min == pytest.approx(min(state.count / cfg.service_rate_per_min, cfg.wait_cap_min))


def test_wait_is_capped(queue_cfg):
    """A long queue with a slow till is clamped at ``wait_cap_min``, never reported as 3 hours."""
    cfg = queue_cfg
    # A till that serves one customer every two minutes: 5 people need 10 min of service,
    # and the estimate is clamped at the configured cap rather than reported as-is.
    counter = QueueCounter(dataclasses.replace(cfg, min_lambda_samples=10), _roi(), service_rate_per_min=0.01)
    people = [_person(0.05 + 0.1 * k) for k in range(5)]
    boxes = np.concatenate(people)
    scores = np.full(len(boxes), 0.9, dtype=np.float32)
    state = None
    for i in range(8):
        state = counter.update(boxes, scores, frame_id=i, frame_w=200, frame_h=200, ts=i * 0.2)
    assert state.wait_min == cfg.wait_cap_min


def test_count_errors_match_hand_computation():
    """MAE/RMSE on a tiny example are exactly the hand-computed values."""
    from retail_intel.metrics import count_errors

    out = count_errors([1, 2, 3, 4], [1, 3, 3, 6])
    # ``count_errors`` rounds to 4 decimals for JSON stability, hence abs=1e-4.
    assert out["mae"] == pytest.approx((0 + 1 + 0 + 2) / 4, abs=1e-4)
    assert out["rmse"] == pytest.approx(np.sqrt((0 + 1 + 0 + 4) / 4), abs=1e-4)
    assert out["bias"] == pytest.approx((0 + 1 + 0 + 2) / 4)
    assert out["max_abs_err"] == 2.0
    assert out["n"] == 4


def test_reset_clears_history(queue_cfg):
    """``reset`` clears window, arrivals and tracks so clips cannot bleed into each other."""
    counter = QueueCounter(queue_cfg, _roi())
    boxes = _person(0.2)
    counter.update(boxes, np.array([0.9], dtype=np.float32), frame_id=0, frame_w=200, frame_h=200, ts=0.0)
    counter.reset()
    assert len(counter._counts) == 0
    assert counter.tracker.tracks == []
    assert counter.last_state is None