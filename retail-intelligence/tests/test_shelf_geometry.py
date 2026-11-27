"""Shelf-row recovery tests on hand-built layouts.

Purpose
    Rows are the precondition for gap detection; if row estimation is wrong the gaps are
    reported on the wrong shelf and mAP collapses. These tests fix the expected rows for
    four layouts an author can reason about without looking at a picture.
Inputs
    Synthetic box arrays.
Outputs
    Assertions only.
Callers
    ``make test``.
Verification
    This is the verification for ``tasks/shelf/shelf_geometry.py``.
"""

from __future__ import annotations

import numpy as np

from retail_intel.tasks.shelf.shelf_geometry import assign_to_rows, estimate_rows, row_width_stats


def _row(y: float, n: int, x0: float = 20.0, w: float = 30.0, h: float = 60.0, step: float = 34.0) -> np.ndarray:
    return np.asarray([[x0 + i * step, y, x0 + i * step + w, y + h] for i in range(n)], dtype=np.float32)


def test_three_clean_rows():
    """Three well-separated rows are recovered in top-to-bottom order."""
    boxes = np.concatenate([_row(20, 8), _row(120, 8), _row(220, 8)])
    rows = estimate_rows(boxes, band_frac=0.55, min_boxes=3)
    assert len(rows) == 3
    assert [r.index for r in rows] == [0, 1, 2]
    assert [len(r.members) for r in rows] == [8, 8, 8]
    assert rows[0].y_center < rows[1].y_center < rows[2].y_center


def test_vertical_jitter_still_one_row():
    """±8 px of jitter inside a 60 px-tall row must not split it."""
    rng = np.random.default_rng(1)
    jitter = rng.uniform(-8, 8, size=8)
    boxes = np.asarray(
        [[20 + i * 34, 120 + jitter[i], 50 + i * 34, 180 + jitter[i]] for i in range(8)], dtype=np.float32
    )
    rows = estimate_rows(boxes, band_frac=0.55, min_boxes=3)
    assert len(rows) == 1
    assert len(rows[0].members) == 8


def test_tall_product_does_not_split_the_row():
    """A 120 px-tall product among 60 px ones keeps the row intact (percentile extents).

    The percentile trick needs a few more members than the tall box: with 21 boxes the
    5th percentile is the second value in the sorted list and the overhang is ignored,
    which is exactly how a single mis-sized product is prevented from dragging a shelf
    row's y-extent into the shelf below.
    """
    boxes = np.concatenate([_row(120, 20), np.asarray([[190, 90, 220, 210]], dtype=np.float32)])
    rows = estimate_rows(boxes, band_frac=0.55, min_boxes=3)
    assert len(rows) == 1
    assert len(rows[0].members) == 21
    assert rows[0].y1 >= 118
    assert rows[0].y2 <= 182


def test_single_row_below_min_boxes_returns_empty():
    """Two boxes cannot define shelf structure; the caller then treats the frame as one row."""
    boxes = _row(50, 2)
    assert estimate_rows(boxes, band_frac=0.55, min_boxes=3) == []


def test_row_stats_median_width():
    """Median width is the scale gaps are measured in; the mean would be skewed here."""
    boxes = np.concatenate([_row(50, 4, w=30.0), np.asarray([[300, 50, 420, 110]], dtype=np.float32)])
    rows = estimate_rows(boxes, band_frac=0.55, min_boxes=3)
    med_w, med_h = row_width_stats(boxes, rows[0])
    assert abs(med_w - 30.0) < 1e-6
    assert abs(med_h - 60.0) < 1e-6


def test_assign_to_rows():
    """Every box is assigned to the row whose centre is nearest, or -1 without rows."""
    boxes = np.concatenate([_row(20, 8), _row(220, 8)])
    rows = estimate_rows(boxes, band_frac=0.55, min_boxes=3)
    labels = assign_to_rows(boxes, rows)
    assert labels[:8].tolist() == [0] * 8
    assert labels[8:].tolist() == [1] * 8
    assert (assign_to_rows(boxes, []) == -1).all()
