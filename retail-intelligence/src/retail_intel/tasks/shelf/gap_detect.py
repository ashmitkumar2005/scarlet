"""Gap detection: detections -> shelf occupancy intervals -> gap boxes.

Purpose
    The whole "shelf gap" half of the product lives here: no second neural network is
    trained for gaps. Given per-frame product boxes we estimate shelf rows, collapse
    each row's boxes into a 1-D occupancy interval set, and report every empty
    interval that is wide enough to be a real hole rather than detector noise.

Inputs
    ``boxes``: ``(N, 4)`` product detections, ``(N,)`` scores, frame size, and the
    ``ShelfCfg`` thresholds (band fraction, padding, min/max gap width, NMS IoU).

Outputs
    ``List[GapBox]`` — xyxy boxes with a ranking score, the row they came from, the
    measured empty width and the local median product width that judged them.

Callers
    ``pipeline.pipeline`` (every frame), ``tasks.shelf.shelf_model`` (validation
    hook), ``cli.py eval --task shelf``, ``tasks.forecast.features``.

Verification
    ``tests/test_gap_detect.py``: hand-built interval sets (one obvious hole, a hole
    exactly at the threshold, a hole too narrow to report, two rows with independent
    holes, an empty row) plus an end-to-end check that the box-level path recovers
    the holes the label synthesis created in a synthetic shelf image.

Algorithm detail
    1. **Rows.** ``shelf_geometry.estimate_rows`` groups boxes by vertical centre. If
       it returns nothing (fewer than ``min_boxes`` detections, i.e. a close-up of a
       single shelf) the frame is treated as one row.
    2. **Occupancy.** Each box becomes ``[x1 - pad, x2 + pad]``. Padding absorbs
       detector jitter: a product's predicted box is typically 1-3 px narrower than
       the shelf slot it fills, and without padding every row would look peppered
       with 2 px "gaps". Intervals are then merged — overlapping slots mean occupied
       shelf, no matter how many products sit in them.
    3. **Empty intervals.** Between consecutive merged intervals, ``w = start_i -
       end_{i-1}``. The interval is reported when ``w >= gap_min_width_frac *
       local_median_width``. The median is *local* (the five products closest to the
       hole) because shelf-product width changes along a row — a 30 px hole between
       wide detergent bottles is a hole, the same 30 px between toothbrushes is not.
       Edges of the row are never reported: the space beyond the first/last product
       is the end of the rack or the frame border, not a stock-out.
    4. **Vertical extent.** The gap box inherits the median top/bottom of the boxes
       that bound it, and is rejected if that height is under
       ``min_gap_height_frac * row_height`` (a thin sliver is a vertical gap between
       stacked products, not a missing face-out).
    5. **Ranking.** NMS at ``gap_nms_iou`` then a score in ``[0, 1]``:
       ``0.5 * sigmoid(1.5 * (w / local_median - 1)) + 0.5 * mean(bounding box
       scores)``. Wider-than-expected holes rank higher, and so do holes bounded by
       boxes the detector was confident about. It is a heuristic confidence, not a
       calibrated probability — stated as such in docs/METRICS.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ...config import ShelfCfg
from ...models.postprocess import nms
from .shelf_geometry import ShelfRow, estimate_rows, row_width_stats

__all__ = ["GapBox", "merge_intervals", "occupancy_intervals", "detect_gaps", "gap_mask"]


@dataclass(frozen=True)
class GapBox:
    """One detected gap, with the evidence that produced it."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    row: int
    width: float
    local_median_width: float
    left_box: int
    right_box: int

    @property
    def box(self) -> Tuple[float, float, float, float]:
        return (float(self.x1), float(self.y1), float(self.x2), float(self.y2))

    @property
    def width_ratio(self) -> float:
        return float(self.width / max(self.local_median_width, 1e-6))

    def as_dict(self) -> Dict[str, float]:
        return {
            "box": [round(float(self.x1), 1), round(float(self.y1), 1), round(float(self.x2), 1), round(float(self.y2), 1)],
            "score": round(float(self.score), 4),
            "row": int(self.row),
            "width_px": round(float(self.width), 1),
            "local_median_width_px": round(float(self.local_median_width), 1),
            "width_ratio": round(float(self.width_ratio), 3),
        }


def merge_intervals(intervals: Sequence[Tuple[float, float]], tol: float = 0.0) -> List[Tuple[float, float]]:
    """Union of 1-D intervals; intervals closer than ``tol`` are merged.

    Sorted-by-start single pass. Merging is what turns "N products" into "occupied
    or not occupied" — two boxes that overlap even by a pixel mean there is no hole
    between them, and a hole must be wide enough on its own to matter.
    """
    if not intervals:
        return []
    ordered = sorted((float(a), float(b)) for a, b in intervals if b > a)
    if not ordered:
        return []
    merged = [list(ordered[0])]
    for a, b in ordered[1:]:
        if a <= merged[-1][1] + tol:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def occupancy_intervals(boxes: np.ndarray, pad: float = 2.0) -> List[Tuple[float, float]]:
    """Collapse ``(N, 4)`` boxes onto the x axis as a merged interval set."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if boxes.size == 0:
        return []
    intervals = [(float(b[0]) - pad, float(b[2]) + pad) for b in boxes]
    return merge_intervals(intervals)


def _local_median_width(
    widths: np.ndarray, centres: np.ndarray, x: float, k: int = 5
) -> float:
    """Median product width of the ``k`` products closest to ``x`` along the row."""
    if widths.size == 0:
        return 1.0
    k = int(min(max(k, 1), widths.size))
    idx = np.argsort(np.abs(centres - x))[:k]
    return float(np.median(widths[idx]))


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def detect_gaps(
    boxes: np.ndarray,
    scores: Optional[np.ndarray],
    image_w: int,
    image_h: int,
    cfg: ShelfCfg,
) -> List[GapBox]:
    """Run the full gap-detection chain for one frame.

    ``boxes``/``scores`` are in the original frame's pixel space (the pipeline undoes
    the letterbox before calling this), so every threshold in ``ShelfCfg`` is also in
    original pixels and behaves identically at any capture resolution.
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if boxes.shape[0] == 0:
        return []
    if scores is None:
        scores = np.ones((boxes.shape[0],), dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)

    # Keep everything inside the frame: a box clipped to a negative width would make
    # the occupancy interval collapse and create a phantom gap.
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, image_w)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, image_h)
    valid = (boxes[:, 2] - boxes[:, 0] > 0) & (boxes[:, 3] - boxes[:, 1] > 0)
    boxes, scores = boxes[valid], scores[valid]
    if boxes.shape[0] == 0:
        return []

    rows = estimate_rows(boxes, band_frac=cfg.row_band_frac, min_boxes=cfg.min_row_boxes)
    if not rows:
        # Too few detections for a row structure: treat the frame as one shelf.
        rows = [
            ShelfRow(
                index=0,
                y_center=float(((boxes[:, 1] + boxes[:, 3]) * 0.5).mean()),
                y1=float(np.percentile(boxes[:, 1], 5)),
                y2=float(np.percentile(boxes[:, 3], 95)),
                x1=float(boxes[:, 0].min()),
                x2=float(boxes[:, 2].max()),
                members=tuple(range(boxes.shape[0])),
            )
        ]

    gaps: List[GapBox] = []
    for row in rows:
        members = np.asarray(row.members, dtype=np.int64)
        if members.size < 2:
            continue
        sub = boxes[members]
        sub_scores = scores[members]
        med_w, med_h = row_width_stats(boxes, row)
        if med_w <= 0:
            continue
        widths = np.clip(sub[:, 2] - sub[:, 0], 1.0, None)
        centres = (sub[:, 0] + sub[:, 2]) * 0.5

        order = np.argsort(sub[:, 0])
        merged = occupancy_intervals(sub, pad=float(cfg.occupancy_pad_px))
        if len(merged) < 2:
            continue  # a fully packed row has no empty interval at all

        # Map the merged interval edges back to the boxes that produced them, so the
        # gap can inherit a vertical extent and a confidence from its neighbours.
        for i in range(1, len(merged)):
            left_end = merged[i - 1][1] - float(cfg.occupancy_pad_px)
            right_start = merged[i][0] + float(cfg.occupancy_pad_px)
            width = right_start - left_end
            if width <= 0:
                continue
            local_med = _local_median_width(widths, centres, 0.5 * (left_end + right_start))
            if width < cfg.gap_min_width_frac * local_med:
                continue
            if width > cfg.gap_max_width_frac * local_med:
                continue

            # Bounding boxes: nearest member to the left of the hole and to the right.
            left_candidates = np.nonzero(sub[:, 2] <= right_start)[0]
            right_candidates = np.nonzero(sub[:, 0] >= left_end)[0]
            if left_candidates.size == 0 or right_candidates.size == 0:
                continue
            left_i = left_candidates[np.argmax(sub[left_candidates, 2])]
            right_i = right_candidates[np.argmin(sub[right_candidates, 0])]
            y1 = float(np.median([sub[left_i, 1], sub[right_i, 1]]))
            y2 = float(np.median([sub[left_i, 3], sub[right_i, 3]]))
            if y2 <= y1:
                y1, y2 = float(min(sub[left_i, 1], sub[right_i, 1])), float(max(sub[left_i, 3], sub[right_i, 3]))
            if (y2 - y1) < cfg.min_gap_height_frac * max(med_h, 1.0):
                continue

            neighbour_conf = float(np.mean([sub_scores[left_i], sub_scores[right_i]]))
            score = 0.5 * _sigmoid(1.5 * (width / max(local_med, 1e-6) - 1.0)) + 0.5 * neighbour_conf
            gaps.append(
                GapBox(
                    x1=float(np.clip(left_end, 0, image_w)),
                    y1=float(np.clip(y1, 0, image_h)),
                    x2=float(np.clip(right_start, 0, image_w)),
                    y2=float(np.clip(y2, 0, image_h)),
                    score=float(np.clip(score, 0.0, 1.0)),
                    row=int(row.index),
                    width=float(width),
                    local_median_width=float(local_med),
                    left_box=int(members[order[left_i]]),
                    right_box=int(members[order[right_i]]),
                )
            )

    if not gaps:
        return []
    boxes_arr = np.array([g.box for g in gaps], dtype=np.float32)
    gap_scores = np.array([g.score for g in gaps], dtype=np.float32)
    keep = nms(boxes_arr, gap_scores, iou_thresh=cfg.gap_nms_iou, max_dets=cfg.max_gaps)
    out = [gaps[int(i)] for i in keep]
    out.sort(key=lambda g: -g.score)
    return out


def gap_mask(gaps: Sequence[GapBox], width: int, height: int) -> np.ndarray:
    """Boolean mask of every reported gap box (used by the dashboard overlay export)."""
    mask = np.zeros((height, width), dtype=bool)
    for g in gaps:
        x1, y1 = int(max(0, np.floor(g.x1))), int(max(0, np.floor(g.y1)))
        x2, y2 = int(min(width, np.ceil(g.x2))), int(min(height, np.ceil(g.y2)))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = True
    return mask