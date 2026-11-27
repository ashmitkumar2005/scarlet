"""Gap detection tests: intervals in, gap boxes out.

Purpose
    Pin the occupancy/merge/threshold logic on cases whose right answer is obvious.
Inputs
    Synthetic intervals and box layouts.
Outputs
    Assertions only.
Callers
    ``make test``.
Verification
    This is the verification for ``tasks/shelf/gap_detect.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from retail_intel.tasks.shelf.gap_detect import detect_gaps, gap_mask, merge_intervals, occupancy_intervals


def test_merge_intervals_basic():
    """Overlapping intervals merge; touching ones merge; a real hole survives."""
    # (0,10) and (5,15) overlap -> (0,15). (16,20) does not touch (15) -> separate.
    # (40,50) is a genuine hole of 20 px.
    assert merge_intervals([(0, 10), (5, 15), (16, 20), (40, 50)]) == [(0.0, 15.0), (16.0, 20.0), (40.0, 50.0)]
    # Touching intervals (end == start) are one occupied run, not a hole.
    assert merge_intervals([(0, 10), (10, 20)]) == [(0.0, 20.0)]


def test_merge_intervals_tolerance():
    """A sub-tolerance gap is closed; a larger one is kept."""
    assert merge_intervals([(0, 10), (12, 20)], tol=3.0) == [(0.0, 20.0)]
    assert merge_intervals([(0, 10), (16, 20)], tol=3.0) == [(0.0, 10.0), (16.0, 20.0)]


def test_merge_intervals_empty_and_degenerate():
    """Empty input and zero-width intervals are handled without a special case."""
    assert merge_intervals([]) == []
    assert merge_intervals([(5, 5)]) == []
    assert merge_intervals([(0, 1), (1, 1)]) == [(0.0, 1.0)]


def test_occupancy_padding():
    """Padding widens each box, which is what absorbs detector jitter.

    With pad=5 the two 10 px products at x=10 and x=30 become the intervals (5,25) and
    (25,45); they meet exactly at 25 and therefore merge into one occupied run — the
    intended behaviour, because two products sharing a boundary leave no hole.
    """
    boxes = np.asarray([[10, 0, 20, 10], [30, 0, 40, 10]], dtype=np.float32)
    assert occupancy_intervals(boxes, pad=0) == [(10.0, 20.0), (30.0, 40.0)]
    assert occupancy_intervals(boxes, pad=5) == [(5.0, 45.0)]
    # A gap wide enough to survive the padding stays split.
    far = np.asarray([[10, 0, 20, 10], [80, 0, 90, 10]], dtype=np.float32)
    assert occupancy_intervals(far, pad=5) == [(5.0, 25.0), (75.0, 95.0)]


def _row_boxes(xs, y=40.0, w=30.0, h=60.0) -> np.ndarray:
    return np.asarray([[x, y, x + w, y + h] for x in xs], dtype=np.float32)


def test_one_obvious_hole_is_found(shelf_cfg):
    """A hole twice the median box width is reported with the right extent."""
    boxes = _row_boxes([20, 54, 88, 190, 224, 258])  # hole from 118 to 190 (72 px)
    gaps = detect_gaps(boxes, None, 320, 240, shelf_cfg)
    assert len(gaps) == 1
    g = gaps[0]
    assert abs(g.x1 - 118.0) < 3.0 and abs(g.x2 - 190.0) < 3.0
    assert g.width > 60.0
    assert 0.0 <= g.score <= 1.0
    assert g.width_ratio > 2.0


def test_narrow_hole_is_rejected(shelf_cfg):
    """A hole of 20 px against a 30 px median (ratio 0.67) is below the 0.75 threshold."""
    boxes = _row_boxes([20, 54, 88, 138, 172, 206])  # hole 118..138 = 20 px
    gaps = detect_gaps(boxes, None, 320, 240, shelf_cfg)
    assert gaps == []


def test_packed_row_has_no_gaps(shelf_cfg):
    """A fully packed row produces no empty interval at all."""
    xs = [20 + i * 32 for i in range(9)]
    gaps = detect_gaps(_row_boxes(xs), None, 320, 240, shelf_cfg)
    assert gaps == []


def test_two_rows_report_independent_gaps(shelf_cfg):
    """One hole per row yields two gap boxes on two different rows."""
    boxes = np.concatenate(
        [
            _row_boxes([20, 54, 88, 190, 224], y=20.0),
            _row_boxes([20, 54, 88, 122, 230, 264], y=140.0),
        ]
    )
    gaps = detect_gaps(boxes, None, 320, 240, shelf_cfg)
    assert len(gaps) == 2
    assert {g.row for g in gaps} == {0, 1}
    assert gaps[0].score >= gaps[1].score  # wider hole ranks first


def test_row_edges_are_not_gaps(shelf_cfg):
    """Space before the first and after the last product is not reported."""
    boxes = _row_boxes([90, 124, 158, 192])
    gaps = detect_gaps(boxes, None, 320, 240, shelf_cfg)
    assert gaps == []


def test_empty_detections_return_no_gaps(shelf_cfg):
    """No detections is not a giant gap; it is no information."""
    assert detect_gaps(np.zeros((0, 4), np.float32), None, 320, 240, shelf_cfg) == []


def test_gap_mask_marks_the_box(shelf_cfg):
    """The mask helper marks exactly the reported rectangle."""
    boxes = _row_boxes([20, 54, 88, 190, 224, 258])
    gaps = detect_gaps(boxes, None, 320, 240, shelf_cfg)
    mask = gap_mask(gaps, 320, 240)
    assert mask.sum() > 0
    x1 = int(np.floor(gaps[0].x1))
    y1 = int(np.floor(gaps[0].y1))
    assert mask[y1, x1]


def test_recovered_hole_matches_synthesised_hole(shelf_cfg):
    """End to end on a synthetic shelf: the detector recovers the hole it was given."""
    from retail_intel.io.image_ops import letterbox_blob  # noqa: F401  (import parity)
    from retail_intel.tasks.shelf.labels import synthesize_gap_labels

    img = np.full((240, 320, 3), 40, dtype=np.uint8)
    boxes = _row_boxes([20, 54, 88, 122, 156, 190, 224, 258])
    for b in boxes:
        img[int(b[1]) : int(b[3]), int(b[0]) : int(b[2])] = 200
    labels = np.zeros(len(boxes), dtype=np.int64)
    res = synthesize_gap_labels(img, boxes, labels, shelf_cfg, seed=7, image_id="synthetic", erase_pixels=True)
    assert res.gap_boxes.shape[0] >= 1
    # Feed the kept boxes straight into the gap detector: the removed run must be found.
    gaps = detect_gaps(res.kept_boxes, None, 320, 240, shelf_cfg)
    assert len(gaps) == res.gap_boxes.shape[0]
    gt = res.gap_boxes[0]
    best = max(
        abs(g.x1 - gt[0]) + abs(g.x2 - gt[2]) for g in gaps
    )
    assert best < 12.0, f"recovered gap {[g.box for g in gaps]} does not match GT {gt}"
