"""Shelf-row estimation from a product box layout.

Purpose
    A shelf gap is only meaningful *within a row*. Before we can turn detections into
    1-D occupancy intervals we have to know which detections share a shelf plane.
    This module recovers those planes from the geometry alone — no extra model, no
    training data, no assumption that the camera is level.

Inputs
    ``boxes``: ``(N, 4)`` detections in any consistent pixel space (original frame or
    letterbox), ``band_frac``: vertical tolerance as a fraction of the median box
    height, ``min_boxes``: rows with fewer members are discarded as noise.

Outputs
    ``List[ShelfRow]`` sorted top-to-bottom, each with its member indices, the
    y-extent and the x-extent of the row.

Callers
    ``tasks.shelf.gap_detect.detect_gaps``, ``tasks.shelf.labels.synthesize_gap_labels``,
    ``tasks.forecast.features`` (per-row occupancy time series).

Verification
    ``tests/test_shelf_geometry.py`` builds four synthetic shelf layouts (3 clean
    rows, rows with vertical jitter, rows with overlapping tall products, and a
    single-row image) and asserts the recovered rows, member counts and ordering.

Method
    1. Seed the row count with a 1-D gap split on box y-centres: sort the centres and
       cut wherever consecutive centres differ by more than ``band_frac * median_h``.
       Products on one shelf have similar vertical centres, so the gaps between
       rows are much larger than the jitter inside a row.
    2. Refine with 1-D Lloyd iterations (k-means on y-centre with k from step 1). The
       gap split can over-segment a row whose products differ in height; Lloyd
       iteration pulls those fragments back together because assignment is by
       distance to the row centre, not by adjacency in the sorted order.
    3. Merge rows whose centres are closer than half the tolerance, then drop rows
       with fewer than ``min_boxes`` members.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["ShelfRow", "estimate_rows", "row_width_stats", "assign_to_rows"]


@dataclass(frozen=True)
class ShelfRow:
    """One shelf plane: its members and its bounding extent."""

    index: int
    y_center: float
    y1: float
    y2: float
    x1: float
    x2: float
    members: Tuple[int, ...]

    @property
    def height(self) -> float:
        return float(self.y2 - self.y1)

    @property
    def width(self) -> float:
        return float(self.x2 - self.x1)

    def as_dict(self) -> dict:
        return {
            "index": self.index,
            "y_center": round(float(self.y_center), 2),
            "y1": round(float(self.y1), 2),
            "y2": round(float(self.y2), 2),
            "x1": round(float(self.x1), 2),
            "x2": round(float(self.x2), 2),
            "n_boxes": len(self.members),
        }


def _centres(boxes: np.ndarray) -> np.ndarray:
    return (boxes[:, 1] + boxes[:, 3]) * 0.5


def _gap_split(centres: np.ndarray, tol: float) -> List[np.ndarray]:
    """Cut the sorted centres wherever the jump exceeds ``tol``."""
    order = np.argsort(centres)
    sorted_c = centres[order]
    cuts = np.nonzero(np.diff(sorted_c) > tol)[0]
    groups = np.split(order, cuts + 1)
    return [g for g in groups if g.size > 0]


def _lloyd(centres: np.ndarray, labels: np.ndarray, iters: int = 8) -> np.ndarray:
    """1-D k-means refinement of an initial labelling. Returns the new labels."""
    uniq = np.unique(labels)
    means = np.array([centres[labels == u].mean() for u in uniq])
    for _ in range(iters):
        # Assignment step: nearest row centre. Vectorised (N x k) distance matrix;
        # N is at most a few thousand boxes and k is at most ~8 shelves.
        d = np.abs(centres[:, None] - means[None, :])
        new = np.argmin(d, axis=1)
        new_means = np.array([centres[new == j].mean() if np.any(new == j) else means[j] for j in range(means.size)])
        if new_means.size == means.size and np.allclose(new_means, means, atol=1e-6):
            means = new_means
            break
        means = new_means
    return new


def assign_to_rows(boxes: np.ndarray, rows: Sequence[ShelfRow]) -> np.ndarray:
    """Index of the nearest row for every box; ``-1`` when ``rows`` is empty."""
    if not rows or boxes.size == 0:
        return np.full((boxes.shape[0],), -1, dtype=np.int64)
    centres = _centres(boxes)
    row_centres = np.array([r.y_center for r in rows])
    return np.argmin(np.abs(centres[:, None] - row_centres[None, :]), axis=1).astype(np.int64)


def estimate_rows(
    boxes: np.ndarray,
    band_frac: float = 0.55,
    min_boxes: int = 3,
) -> List[ShelfRow]:
    """Recover the shelf planes for one frame's detections.

    Returns an empty list when there are too few boxes to justify any row structure;
    callers then treat the whole frame as one row (see ``gap_detect``), which is the
    right behaviour for a close-up shot of a single shelf.
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    n = boxes.shape[0]
    if n == 0:
        return []
    heights = np.clip(boxes[:, 3] - boxes[:, 1], 1.0, None)
    med_h = float(np.median(heights))
    tol = max(1.0, float(band_frac) * med_h)
    centres = _centres(boxes)

    groups = _gap_split(centres, tol)
    labels = np.zeros(n, dtype=np.int64)
    for gi, g in enumerate(groups):
        labels[g] = gi

    # Fold fragments smaller than min_boxes into the nearest real row before Lloyd,
    # otherwise k-means happily keeps a 1-box "row" alive forever.
    sizes = np.bincount(labels, minlength=len(groups))
    keep_ids = [i for i, s in enumerate(sizes) if s >= min_boxes] or list(range(len(groups)))
    if len(keep_ids) < len(groups):
        means = np.array([centres[labels == i].mean() for i in keep_ids])
        labels = np.argmin(np.abs(centres[:, None] - means[None, :]), axis=1)

    labels = _lloyd(centres, labels)

    # Merge rows whose centres are within half a tolerance (happens when two
    # fragments of one shelf were separated only by a slightly tall product).
    means = {u: float(centres[labels == u].mean()) for u in np.unique(labels)}
    ordered = sorted(means.items(), key=lambda kv: kv[1])
    merged: List[List[int]] = []
    for u, m in ordered:
        if merged and m - merged[-1][-1][1] <= tol * 0.5:
            merged[-1].append((u, m))
        else:
            merged.append([(u, m)])
    relabel = np.empty_like(labels)
    for new_id, group in enumerate(merged):
        for u, _ in group:
            relabel[labels == u] = new_id
    labels = relabel

    rows: List[ShelfRow] = []
    for rid in range(len(merged)):
        members = np.nonzero(labels == rid)[0]
        if members.size < min_boxes:
            continue
        sub = boxes[members]
        # Percentile extents, not min/max: a single mis-detected box hanging below a
        # shelf should not drag the row's y-extent into the next shelf plane.
        y1 = float(np.percentile(sub[:, 1], 5))
        y2 = float(np.percentile(sub[:, 3], 95))
        rows.append(
            ShelfRow(
                index=len(rows),
                y_center=float(_centres(sub).mean()),
                y1=y1,
                y2=y2,
                x1=float(sub[:, 0].min()),
                x2=float(sub[:, 2].max()),
                members=tuple(int(m) for m in members.tolist()),
            )
        )
    rows.sort(key=lambda r: r.y_center)
    return [ShelfRow(index=i, y_center=r.y_center, y1=r.y1, y2=r.y2, x1=r.x1, x2=r.x2, members=r.members)
            for i, r in enumerate(rows)]


def row_width_stats(boxes: np.ndarray, row: ShelfRow) -> Tuple[float, float]:
    """``(median_width, median_height)`` of the boxes in ``row``.

    The median (not the mean) is the scale the gap threshold is expressed in: a
    shelf with a few wide items next to many narrow ones would otherwise hide real
    gaps behind an inflated mean.
    """
    sub = boxes[list(row.members)]
    if sub.size == 0:
        return 0.0, 0.0
    widths = np.clip(sub[:, 2] - sub[:, 0], 1.0, None)
    heights = np.clip(sub[:, 3] - sub[:, 1], 1.0, None)
    return float(np.median(widths)), float(np.median(heights))