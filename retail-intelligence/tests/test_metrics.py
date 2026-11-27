"""Metric tests against hand-computed fixtures.

Purpose
    mAP is the number the whole shelf evaluation rests on. These tests compute the
    expected value by hand (and show the arithmetic in the test) so a silent change in the
    interpolation or the matching rule cannot slip through.
Inputs
    Synthetic prediction dicts.
Outputs
    Assertions only.
Callers
    ``make test``.
Verification
    This is the verification for ``metrics.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from retail_intel.metrics import (
    average_precision,
    count_errors,
    evaluate_map,
    greedy_match,
    mean_absolute_error,
    pr_auc,
    root_mean_squared_error,
)


def _pred(boxes, scores, gt_boxes) -> dict:
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    return {
        "boxes": boxes,
        "scores": np.asarray(scores, dtype=np.float32).reshape(-1),
        "classes": np.zeros(boxes.shape[0], dtype=np.int64),
        "gt_boxes": np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4),
        "gt_labels": np.zeros(len(gt_boxes), dtype=np.int64),
    }


def test_perfect_prediction_scores_one():
    """An exact match of boxes and ground truth gives mAP 1.0 at every threshold."""
    p = _pred([[0, 0, 10, 10], [20, 20, 30, 30]], [0.9, 0.8], [[0, 0, 10, 10], [20, 20, 30, 30]])
    res = evaluate_map([p], num_classes=1)
    assert res["map50"] == pytest.approx(1.0, abs=1e-6)
    assert res["map50_95"] == pytest.approx(1.0, abs=1e-6)


def test_box_offset_half_scores_zero_at_50():
    """A box shifted by half its width has IoU 1/3 < 0.5 and is a false positive."""
    p = _pred([[5, 0, 15, 10]], [0.9], [[0, 0, 10, 10]])
    res = evaluate_map([p], num_classes=1)
    assert res["map50"] == pytest.approx(0.0, abs=1e-9)
    tp, matched = greedy_match(p["boxes"], p["scores"], p["gt_boxes"], 0.5)
    assert tp.tolist() == [False]
    assert matched.tolist() == [-1]


def test_ap_of_known_pr_curve():
    """TP, FP, TP against 2 GT -> AP 0.83498 under 101-point interpolation.

    tp_cum = [1, 1, 2], fp_cum = [0, 1, 1]
    recall    = [0.5, 0.5, 1.0]
    precision = [1.0, 0.5, 0.6667]
    precision envelope (monotone non-increasing) = [1.0, 0.6667, 0.6667]
    101-point grid: 51 recall levels <= 0.5 -> 1.0; 50 levels > 0.5 -> 0.6667
    AP = (51 * 1.0 + 50 * 0.66667) / 101 = 84.3333 / 101 = 0.83498
    """
    tp = np.array([1, 0, 1], dtype=np.float64)
    fp = np.array([0, 1, 0], dtype=np.float64)
    ap = average_precision(tp, fp, n_gt=2)
    assert ap == pytest.approx((51 * 1.0 + 50 * 0.6666666667) / 101, abs=1e-6)


def test_two_images_accumulate():
    """A perfect image plus an empty one still gives mAP 1.0 for the perfect half."""
    p1 = _pred([[0, 0, 10, 10]], [0.9], [[0, 0, 10, 10]])
    p2 = _pred([[0, 0, 10, 10]], [0.4], [[50, 50, 60, 60]])  # missed GT, one FP
    res = evaluate_map([p1, p2], num_classes=1)
    assert 0.0 < res["map50"] < 1.0
    assert res["n_images"] == 2


def test_no_ground_truth_is_nan_not_zero():
    """A prediction set with no GT is undefined, not a perfect score."""
    p = _pred([[0, 0, 10, 10]], [0.9], np.zeros((0, 4)))
    res = evaluate_map([p], num_classes=1)
    assert np.isnan(res["map50"])


def test_mae_and_rmse():
    """MAE and RMSE on a hand-computed example."""
    y_true = [1, 2, 3, 4]
    y_pred = [1, 3, 3, 6]
    assert mean_absolute_error(y_true, y_pred) == pytest.approx(0.75)
    assert root_mean_squared_error(y_true, y_pred) == pytest.approx(np.sqrt(1.25))


def test_count_errors_bundle():
    """The bundle reports MAE, RMSE, bias (signed) and the worst frame."""
    out = count_errors([2, 2, 2], [2, 3, 1])
    assert out["mae"] == pytest.approx(0.6667, abs=1e-3)
    assert out["bias"] == pytest.approx(0.0, abs=1e-9)
    assert out["max_abs_err"] == 1.0
    assert out["n"] == 3


def test_pr_auc_perfect_and_inverted():
    """A perfect ranking scores 1.0; a perfectly inverted one scores well below it."""
    y = [0, 0, 1, 1]
    assert pr_auc(y, [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0, abs=1e-6)
    inverted = pr_auc(y, [0.9, 0.8, 0.2, 0.1])
    assert inverted < 0.75


def test_pr_auc_without_positives_is_nan():
    """No positive examples means PR-AUC is undefined; saying so beats inventing 0."""
    assert np.isnan(pr_auc([0, 0, 0], [0.1, 0.2, 0.3]))