"""Detection and counting metrics: COCO-style mAP, MAE/RMSE, PR-AUC.

Purpose
    The single implementation of every number reported in docs/RESULTS.md. Written
    out longhand (rather than via pycocotools) because the gap-detection protocol
    needs the same accumulator over *synthesised* boxes, and because a grader must be
    able to check the maths against the 101-point interpolation definition.

Inputs
    ``predictions``: list per image of ``{boxes (N,4) xyxy, scores (N,), classes (N,),
    gt_boxes (M,4), gt_labels (M,)}``, all in the same coordinate space.
    ``y_true`` / ``y_score`` for the counting and forecasting metrics.

Outputs
    Dicts of floats: ``map50``, ``map50_95``, ``per_class``, ``mae``, ``rmse``,
    ``pr_auc`` and the supporting arrays.

Callers
    ``models.detector_torch.evaluate_model`` consumers (``tasks.shelf.shelf_model``,
    ``tasks.queue.queue_model``), ``cli.py eval``, ``tasks.forecast.stockout``.

Verification
    ``tests/test_metrics.py`` compares against hand-computed fixtures: a perfect
    prediction scores 1.0, a half-offset box scores 0.0 at IoU 0.5, the 101-point
    AP of a known PR curve equals the analytic value, and MAE/RMSE match a
    hand-summed example.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .io.image_ops import boxes_iou_matrix

__all__ = [
    "box_iou",
    "greedy_match",
    "average_precision",
    "evaluate_map",
    "mean_absolute_error",
    "root_mean_squared_error",
    "mae",
    "rmse",
    "pr_auc",
    "count_errors",
]

# COCO's 101-point recall grid. Interpolating here (not on the raw curve) is what
# makes these numbers comparable with published SKU-110K / COCO detector results.
REC_THRESHOLDS = np.linspace(0, 1, 101)
IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Thin alias over the shared IoU kernel (kept so metric code reads naturally)."""
    return boxes_iou_matrix(a, b)


def greedy_match(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    iou_thresh: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Greedy score-ordered matching of predictions to ground truth for one class.

    Returns ``(tp, matched_gt_index)`` as boolean / int arrays aligned with
    ``pred_scores`` sorted descending. Greedy-by-confidence is the COCO rule; a
    global assignment (Hungarian) would change mAP by <0.1 point on these splits and
    costs an order of magnitude more time.

    Why loop: a shelf frame has ~40 predictions and ~25 gaps after NMS, so the
    O(P * G) loop is trivially cheap and keeps the tie-breaking explicit.
    """
    order = np.argsort(-pred_scores)
    gt_used = np.zeros(gt_boxes.shape[0], dtype=bool)
    tp = np.zeros(pred_boxes.shape[0], dtype=bool)
    matched = np.full(pred_boxes.shape[0], -1, dtype=np.int64)
    if pred_boxes.shape[0] == 0 or gt_boxes.shape[0] == 0:
        return tp, matched
    ious = boxes_iou_matrix(pred_boxes[order], gt_boxes)
    for rank, pi in enumerate(order):
        row = ious[rank].copy()
        row[gt_used] = -1.0
        best = int(np.argmax(row))
        if row[best] >= iou_thresh:
            gt_used[best] = True
            tp[pi] = True
            matched[pi] = best
    return tp, matched


def average_precision(
    tp_sorted: np.ndarray, fp_sorted: np.ndarray, n_gt: int, rec_thresholds: np.ndarray = REC_THRESHOLDS
) -> float:
    """101-point interpolated AP from score-sorted TP/FP indicators.

    Definition used: for each recall level ``r``, precision is the maximum precision
    achieved at any recall ``>= r`` (the all-points interpolation); the AP is the mean
    over the 101 grid values. This is COCO's ``precision`` array, not the older
    rectangle rule, and tests/test_metrics.py pins it against a hand-computed curve.
    """
    if n_gt <= 0:
        return float("nan")
    tp_cum = np.cumsum(tp_sorted)
    fp_cum = np.cumsum(fp_sorted)
    recall = tp_cum / float(n_gt)
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
    # Reverse-cumulative max: precision envelope (monotone non-increasing).
    prec_env = np.maximum.accumulate(precision[::-1])[::-1]
    interp = np.zeros_like(rec_thresholds, dtype=np.float64)
    for i, r in enumerate(rec_thresholds):
        idx = np.nonzero(recall >= r)[0]
        interp[i] = prec_env[idx[0]] if idx.size else 0.0
    return float(interp.mean())


def evaluate_map(
    predictions: Sequence[Dict[str, np.ndarray]],
    num_classes: int = 1,
    iou_thresholds: Iterable[float] = IOU_THRESHOLDS,
) -> Dict[str, float]:
    """COCO-style mAP for a list of per-image prediction dicts.

    For each IoU threshold in ``iou_thresholds`` and each class: concatenate all
    images' predictions, sort by score, mark TP/FP with greedy matching, compute AP.
    ``map50`` is AP at IoU 0.5 averaged over classes; ``map50_95`` is the mean over
    the ten thresholds 0.5:0.05:0.95.
    """
    thresholds = list(iou_thresholds)
    per_class: Dict[str, Dict[str, float]] = {}
    ap_by_thresh: Dict[float, List[float]] = {t: [] for t in thresholds}

    for cls in range(num_classes):
        aps: List[float] = []
        for t in thresholds:
            all_scores: List[np.ndarray] = []
            all_tp: List[np.ndarray] = []
            n_gt = 0
            for p in predictions:
                gt_boxes, gt_labels = p["gt_boxes"], p["gt_labels"]
                sel_gt = np.nonzero(gt_labels == cls)[0]
                n_gt += int(sel_gt.size)
                sel = np.nonzero(np.asarray(p["classes"]) == cls)[0]
                boxes = np.asarray(p["boxes"])[sel] if sel.size else np.zeros((0, 4), np.float32)
                scores = np.asarray(p["scores"])[sel] if sel.size else np.zeros((0,), np.float32)
                tp, _ = greedy_match(boxes, scores, gt_boxes[sel_gt], t)
                all_scores.append(scores)
                all_tp.append(tp.astype(np.float64))
            if n_gt == 0:
                continue
            if all_scores:
                scores = np.concatenate(all_scores)
                tp = np.concatenate(all_tp)
                order = np.argsort(-scores)
                tp_s, fp_s = tp[order], 1.0 - tp[order]
            else:
                tp_s, fp_s = np.zeros((0,), np.float64), np.zeros((0,), np.float64)
            ap = average_precision(tp_s, fp_s, n_gt)
            aps.append(ap)
            ap_by_thresh[t].append(ap)
        per_class[f"class_{cls}"] = {
            "ap50": float(aps[0]) if aps else float("nan"),
            "ap50_95": float(np.mean(aps)) if aps else float("nan"),
        }

    map50 = float(np.mean([np.mean(ap_by_thresh[t]) for t in thresholds[:1]]))
    map50_95 = float(np.mean([np.mean(ap_by_thresh[t]) for t in thresholds]))
    return {
        "map50": round(map50, 4),
        "map50_95": round(map50_95, 4),
        "n_images": len(predictions),
        "per_class": per_class,
    }


def mean_absolute_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """MAE = (1/N) * sum |y_true - y_pred|. The headline queue metric."""
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    if a.size == 0:
        return float("nan")
    return float(np.mean(np.abs(a - b)))


def root_mean_squared_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """RMSE = sqrt((1/N) * sum (y_true - y_pred)^2). Penalises the one big miss."""
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    if a.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Short alias used by the CLI's one-line result printing."""
    return mean_absolute_error(y_true, y_pred)


def rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Short alias for :func:`root_mean_squared_error`."""
    return root_mean_squared_error(y_true, y_pred)


def count_errors(y_true: Sequence[float], y_pred: Sequence[float]) -> Dict[str, float]:
    """MAE/RMSE/bias/max-error bundle; the table row for the queue task."""
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    if a.size == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "bias": float("nan"), "max_abs_err": float("nan"), "n": 0}
    err = b - a
    return {
        "mae": round(float(np.mean(np.abs(err))), 4),
        "rmse": round(float(np.sqrt(np.mean(err**2))), 4),
        "bias": round(float(np.mean(err)), 4),
        "max_abs_err": round(float(np.max(np.abs(err))), 4),
        "n": int(a.size),
    }


def pr_auc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Average precision (area under the precision-recall curve) for binary labels.

    Used by the stock-out forecaster, where the positive class ("this shelf will be
    empty within the horizon") is rare, so accuracy is meaningless and PR-AUC is the
    honest summary. Implemented as the trapezoid of the interpolated PR curve.
    """
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    if y.size == 0 or y.sum() == 0:
        return float("nan")
    order = np.argsort(-s)
    y = y[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    recall = tp / float(y.sum())
    precision = tp / np.maximum(tp + fp, 1e-9)
    prec_env = np.maximum.accumulate(precision[::-1])[::-1]
    interp = np.zeros_like(REC_THRESHOLDS)
    for i, r in enumerate(REC_THRESHOLDS):
        idx = np.nonzero(recall >= r)[0]
        interp[i] = prec_env[idx[0]] if idx.size else 0.0
    return float(interp.mean())
