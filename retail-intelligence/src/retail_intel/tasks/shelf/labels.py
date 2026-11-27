"""Gap-label synthesis: turn held-out product boxes into real gap annotations.

Purpose
    SKU-110K has product boxes, not gap boxes. This module manufactures gap ground
    truth *and* the pixels to go with it: a deterministic fraction of each shelf's
    boxes is held out of the training labels, the held-out run is treated as one
    annotated gap, and (by default) the pixels under it are painted as an empty shelf
    plane so the image genuinely shows a hole. Without the pixel step a "gap" would
    be a region where the products are still visible and only their labels are
    missing, which teaches the detector to suppress real products — see
    docs/METRICS.md for why the pixel-erasing variant is the honest protocol and what
    the alternative measures.

Inputs
    One image (BGR), its product boxes ``(N, 4)`` and labels ``(N,)``, the ``ShelfCfg``
    hold-out knobs, and a seed. The seed is derived from ``(cfg.seed, image_id)`` so
    the split is reproducible but differs per image.

Outputs
    :class:`GapLabelResult` — the kept product boxes (training labels), the removed
    boxes, the synthesised gap boxes, and the pixel-erased image.

Callers
    ``scripts/make_gap_labels.py`` (writes the processed dataset),
    ``tasks.shelf.sku110k_dataset`` (on-the-fly augmentation mode for smoke tests),
    ``tests/test_gap_labels.py``.

Verification
    ``notebooks/02_gap_label_synthesis.ipynb`` renders before/after pairs;
    ``tests/test_gap_labels.py`` asserts the invariants: held-out fraction within
    tolerance, kept and removed boxes are disjoint and cover the input, every gap box
    contains its run, gap boxes never overlap a kept box by more than a sliver, and
    the same ``(image_id, seed)`` always yields the same split.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ...config import ShelfCfg
from ...logging_setup import get_logger
from .shelf_geometry import ShelfRow, estimate_rows

log = get_logger("shelf.labels")

__all__ = ["GapLabelResult", "synthesize_gap_labels", "rng_for", "erase_region", "erase_cluster"]


@dataclass
class GapLabelResult:
    """Everything one image contributes to the gap dataset."""

    kept_boxes: np.ndarray
    kept_labels: np.ndarray
    removed_boxes: np.ndarray
    gap_boxes: np.ndarray
    gap_meta: List[Dict[str, float]] = field(default_factory=list)
    image: Optional[np.ndarray] = None
    heldout_frac: float = 0.0

    def as_dict(self) -> Dict[str, object]:
        return {
            "n_boxes": int(self.kept_boxes.shape[0] + self.removed_boxes.shape[0]),
            "n_kept": int(self.kept_boxes.shape[0]),
            "n_removed": int(self.removed_boxes.shape[0]),
            "n_gaps": int(self.gap_boxes.shape[0]),
            "heldout_frac": round(float(self.heldout_frac), 4),
            "gaps": self.gap_meta,
        }


def rng_for(image_id: str, seed: int) -> np.random.Generator:
    """Stable per-image RNG.

    ``hash()`` in CPython is randomised per process (PYTHONHASHSEED), so using it
    would make the hold-out non-reproducible between runs — the one thing a dataset
    split must never be. We hash with sha256 instead.
    """
    digest = hashlib.sha256(f"{image_id}:{seed}".encode("utf-8")).hexdigest()
    return np.random.default_rng(int(digest[:16], 16))


def _row_groups(boxes: np.ndarray, cfg: ShelfCfg) -> List[np.ndarray]:
    """Split box indices into rows, falling back to one row when geometry is thin."""
    rows = estimate_rows(boxes, band_frac=cfg.row_band_frac, min_boxes=cfg.min_row_boxes)
    if rows:
        groups = [np.asarray(r.members, dtype=np.int64) for r in rows]
        assigned = np.concatenate(groups) if groups else np.zeros((0,), np.int64)
        leftover = np.setdiff1d(np.arange(boxes.shape[0]), assigned)
        if leftover.size:
            # Boxes not in any row (outliers below the row threshold) join the row
            # whose centre is nearest, so nothing is silently dropped from the image.
            centres = (boxes[:, 1] + boxes[:, 3]) * 0.5
            row_centres = np.array([r.y_center for r in rows])
            target = np.argmin(np.abs(centres[leftover, None] - row_centres[None, :]), axis=1)
            for t in np.unique(target):
                groups[int(t)] = np.concatenate([groups[int(t)], leftover[target == t]])
        return groups
    return [np.arange(boxes.shape[0], dtype=np.int64)]


def erase_cluster(
    image: np.ndarray,
    boxes: np.ndarray,
    context_px: int = 8,
    dilate_px: int = 2,
    blur_sigma: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Paint the *union of the given boxes* (dilated) as empty shelf plane, in place.

    Why a mask and not the bounding rectangle: the gap annotation is the union box of a
    removed run, but that rectangle also sweeps across neighbouring products from the
    shelf row above/below when the run is not perfectly axis-aligned. Erasing the whole
    rectangle would delete the pixels of products that remain in the labels, which would
    inject label noise exactly where the model must be most precise. Only the removed
    boxes' own area (dilated so the fill has no seams between adjacent products inside
    the run) is erased.

    Returns ``(image, mask)`` where ``mask`` is the uint8 erase mask (0/255).
    """
    h, w = image.shape[:2]
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    mask = np.zeros((h, w), dtype=np.uint8)
    for b in boxes:
        x1 = int(max(0, math.floor(b[0]) - dilate_px))
        y1 = int(max(0, math.floor(b[1]) - dilate_px))
        x2 = int(min(w, math.ceil(b[2]) + dilate_px))
        y2 = int(min(h, math.ceil(b[3]) + dilate_px))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 255
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return image, mask
    iy1, iy2 = int(ys.min()), int(ys.max()) + 1
    ix1, ix2 = int(xs.min()), int(xs.max()) + 1

    def strip_mean(x_from: int, x_to: int) -> np.ndarray:
        x_from, x_to = max(0, x_from), min(w, x_to)
        if x_to <= x_from:
            return np.zeros((iy2 - iy1, image.shape[2]), dtype=np.float32)
        return image[iy1:iy2, x_from:x_to].astype(np.float32).mean(axis=1)

    left = strip_mean(ix1 - context_px, ix1)
    right = strip_mean(ix2 + 1, ix2 + 1 + context_px)
    if not left.any():
        left = right
    if not right.any():
        right = left
    if not left.any() and not right.any():
        colour = np.full((image.shape[2],), 114.0, dtype=np.float32)
        fill = np.broadcast_to(colour, (iy2 - iy1, ix2 - ix1, image.shape[2])).astype(np.float32)
    else:
        alpha = np.linspace(0.0, 1.0, ix2 - ix1, dtype=np.float32)[None, :, None]
        fill = left[:, None, :] * (1.0 - alpha) + right[:, None, :] * alpha
    fill = cv2.GaussianBlur(np.clip(fill, 0, 255).astype(np.uint8), (0, 0), blur_sigma).astype(np.float32)

    # Feather the mask itself so the boundary is soft; a hard-edged fill would give the
    # detector an artificial cue that "this rectangle is background".
    soft = cv2.GaussianBlur(mask[iy1:iy2, ix1:ix2].astype(np.float32) / 255.0, (0, 0), blur_sigma)
    region = image[iy1:iy2, ix1:ix2].astype(np.float32)
    image[iy1:iy2, ix1:ix2] = np.clip(region * (1.0 - soft[..., None]) + fill * soft[..., None], 0, 255).astype(np.uint8)
    return image, mask


def erase_region(
    image: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    context_px: int = 8,
    blur_sigma: float = 1.5,
) -> np.ndarray:
    """Paint one rectangle as an empty shelf plane, in place, and return the image.

    The fill is a per-row linear blend between the mean colour of the strip just left
    of the region and the strip just right of it. That reproduces the two things a
    real empty slot shows: the shelf back panel's vertical gradient and the cast
    shading from the neighbouring products. A flat grey rectangle would be an
    out-of-distribution patch the detector learns to ignore for the wrong reason.

    Used by the demo-clip builder for a deliberately rectangular hole; the gap-label
    synthesis uses :func:`erase_cluster`, which is mask-accurate.
    """
    box = np.asarray([[x1, y1, x2, y2]], dtype=np.float32)
    out, _ = erase_cluster(image, box, context_px=context_px, dilate_px=0, blur_sigma=blur_sigma)
    return out


def synthesize_gap_labels(
    image: np.ndarray,
    boxes: np.ndarray,
    labels: np.ndarray,
    cfg: ShelfCfg,
    seed: int = 1337,
    image_id: str = "",
    erase_pixels: Optional[bool] = None,
) -> GapLabelResult:
    """Hold out horizontal runs of products per shelf row and annotate them as gaps.

    A run (not a random scatter of boxes) is held out because a gap is a *contiguous*
    empty interval on a shelf: dropping every third box would produce a striped
    pattern that no real shelf ever shows and that the occupancy step would report as
    a dozen 3 px gaps.
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    do_erase = cfg.erase_pixels if erase_pixels is None else bool(erase_pixels)
    n = boxes.shape[0]
    if n == 0:
        return GapLabelResult(
            kept_boxes=boxes, kept_labels=labels, removed_boxes=np.zeros((0, 4), np.float32),
            gap_boxes=np.zeros((0, 4), np.float32), image=image.copy() if do_erase else None, heldout_frac=0.0,
        )

    rng = rng_for(image_id or f"img{n}", seed)
    target = max(1, int(round(cfg.holdout_frac * n)))
    groups = _row_groups(boxes, cfg)
    removed: List[int] = []
    runs: List[Tuple[np.ndarray, int]] = []  # (member indices of the run, row index)

    # Quota proportional to row population, at least one box from a non-trivial row.
    sizes = np.array([g.size for g in groups], dtype=np.float64)
    quotas = np.floor(sizes / max(sizes.sum(), 1) * target).astype(int)
    if quotas.sum() < target:
        quotas[int(np.argmax(sizes))] += target - quotas.sum()

    for row_i, group in enumerate(groups):
        quota = int(quotas[row_i])
        if quota <= 0 or group.size < 2:
            continue
        order = group[np.argsort(boxes[group, 0])]  # left-to-right along the row
        taken = 0
        attempts = 0
        while taken < quota and attempts < 6:
            attempts += 1
            run_len = int(min(max(cfg.holdout_min_cluster_boxes, quota - taken), 5, order.size - 1))
            if run_len <= 0:
                break
            # Interior runs only: holding out the very first or last product creates a
            # gap flush with the rack edge, which the detector is told not to report.
            start_lo, start_hi = 1, order.size - run_len - 1
            if start_hi < start_lo:
                start_lo = start_hi = 0
            start = int(rng.integers(start_lo, start_hi + 1)) if start_hi > start_lo else start_lo
            run = order[start : start + run_len]
            if np.isin(run, removed).any():
                continue
            removed.extend(int(i) for i in run.tolist())
            runs.append((run, row_i))
            taken += run_len
            if runs and len(runs) >= 4:
                break

    removed_arr = np.array(sorted(set(removed)), dtype=np.int64)
    keep_mask = np.ones(n, dtype=bool)
    keep_mask[removed_arr] = False

    gap_boxes: List[Tuple[float, float, float, float]] = []
    gap_meta: List[Dict[str, float]] = []
    out_image = image.copy() if do_erase else None
    for run, row_i in runs:
        sub = boxes[run]
        gx1 = float(sub[:, 0].min())
        gy1 = float(sub[:, 1].min())
        gx2 = float(sub[:, 2].max())
        gy2 = float(sub[:, 3].max())
        gap_boxes.append((gx1, gy1, gx2, gy2))
        gap_meta.append(
            {
                "row": int(row_i),
                "n_products_removed": int(run.size),
                "width_px": round(gx2 - gx1, 1),
                "height_px": round(gy2 - gy1, 1),
            }
        )
        if out_image is not None:
            erase_cluster(out_image, sub, dilate_px=int(cfg.holdout_dilate_px))

    gap_arr = np.array(gap_boxes, dtype=np.float32) if gap_boxes else np.zeros((0, 4), np.float32)
    return GapLabelResult(
        kept_boxes=boxes[keep_mask],
        kept_labels=labels[keep_mask],
        removed_boxes=boxes[removed_arr] if removed_arr.size else np.zeros((0, 4), np.float32),
        gap_boxes=gap_arr,
        gap_meta=gap_meta,
        image=out_image,
        heldout_frac=float(removed_arr.size / max(n, 1)),
    )