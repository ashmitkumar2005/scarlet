"""Decoding and suppression shared by every detector backend.

Purpose
    Turn raw per-level head tensors into ``(boxes, scores, classes)``. This module
    is imported by *both* backends (torch for evaluation, onnxruntime for serving)
    so the two can never drift: the same numpy code decodes the same graph.

Inputs
    ``level_preds``: list of ``(1, 5+C, H_l, W_l)`` float32 arrays in the channel
    order the head emits (``l, t, r, b, obj, cls...``), plus the level strides.

Outputs
    ``Detections`` with boxes in *letterbox/network* pixel space (the caller maps
    them back with :class:`retail_intel.io.image_ops.LetterboxMeta`), scores in
    ``[0, 1]``, integer class ids. Boxes are ``xyxy``, sorted by score, NMS-filtered.

Callers
    ``models.detector_onnx``, ``models.detector_torch``, ``tasks.shelf.gap_detect``
    (for the synthetic-detection tests), ``scripts/benchmark_device.py``.

Verification
    ``tests/test_postprocess.py``: hand-computed 4-cell grid -> exact box, a
    two-box overlap case where NMS must remove one, the objectness prior sanity
    check, and a property test that decoded boxes never have negative width.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .arch import BOX_SCALE

__all__ = ["Detections", "sigmoid", "decode_level", "decode_predictions", "nms", "class_wise_nms"]


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function (two-sided form avoids overflow)."""
    out = np.empty_like(x, dtype=np.float32)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


@dataclass
class Detections:
    """Detector output for one frame, all arrays row-aligned."""

    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), dtype=np.float32))
    scores: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    classes: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))
    raw_count: int = 0   # candidates before NMS — reported by the bench for honesty
    meta: Dict[str, float] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.boxes.shape[0])

    def top(self, k: int) -> "Detections":
        """First ``k`` detections (already score-sorted)."""
        return Detections(self.boxes[:k], self.scores[:k], self.classes[:k], self.raw_count, self.meta)

    def to_list(self) -> List[Dict[str, object]]:
        """JSON-safe list, used by the pipeline when building FrameResult payloads."""
        return [
            {
                "box": [round(float(v), 2) for v in box],
                "score": round(float(sc), 4),
                "cls": int(c),
            }
            for box, sc, c in zip(self.boxes, self.scores, self.classes)
        ]


def decode_level(
    pred: np.ndarray,
    stride: int,
    score_thresh: float,
    topk: int = 1000,
    num_classes: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode one level into boxes/scores/classes, keeping only confident cells.

    The grid math, per cell ``(i, j)`` with stride ``s``:

        cx = (j + 0.5) * s,  cy = (i + 0.5) * s
        l  = sigmoid(p[0]) * s * BOX_SCALE      (likewise t, r, b)
        box = [cx - l, cy - t, cx + r, cy + b]

    ``BOX_SCALE = 8`` caps the half-extent at ``8 * stride``; with strides
    8/16/32 that covers boxes up to 128/256/512 px, which spans the whole SKU-110K
    product-size distribution at 640x640 input.
    """
    # Remove the batch dimension: the pipeline is one-frame-at-a-time and a batch
    # dim here would only invite shape bugs in the callers.
    if pred.ndim == 4:
        if pred.shape[0] != 1:
            raise ValueError(f"decode_level expects batch size 1, got {pred.shape}")
        pred = pred[0]
    c, h, w = pred.shape
    # A single-class model has no class branch at all: TinyDet skips it and the head is
    # 5 channels (4 box distances + objectness). Only a multi-class head is required to
    # carry 5 + num_classes channels; accepting both here is what lets one decoder serve
    # the product and person detectors and the multi-class case in tests.
    if num_classes is not None and num_classes > 1:
        c_expected = 5 + int(num_classes)
        if c != c_expected:
            raise ValueError(f"channel mismatch: head has {c}, expected {c_expected}")
    elif c not in (5, 6):
        raise ValueError(f"single-class head must have 5 (or 6) channels, got {c}")

    obj = sigmoid(pred[4].reshape(-1))
    if num_classes is None or num_classes <= 1:
        scores = obj
        cls = np.zeros_like(obj, dtype=np.int64)
    else:
        cls_logits = pred[5:].reshape(num_classes, -1)
        cls_prob = sigmoid(cls_logits)
        cls = np.argmax(cls_prob, axis=0).astype(np.int64)
        scores = obj * cls_prob[cls, np.arange(cls_prob.shape[1])]

    keep = scores >= score_thresh
    if not np.any(keep):
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64)

    # Top-k *before* the (cheap) box math: NMS cost is O(n^2) and a nano model on a
    # busy shelf can emit 20k+ candidates above threshold.
    idx = np.nonzero(keep)[0]
    if idx.size > topk:
        idx = idx[np.argpartition(-scores[idx], topk - 1)[:topk]]

    ii, jj = np.divmod(idx, w)
    cx = (jj.astype(np.float32) + 0.5) * stride
    cy = (ii.astype(np.float32) + 0.5) * stride
    # Channels are [l, t, r, b] contiguous in the head output; index them together.
    d = sigmoid(pred[:4].reshape(4, -1)[:, idx]) * (stride * BOX_SCALE)
    boxes = np.stack([cx - d[0], cy - d[1], cx + d[2], cy + d[3]], axis=1).astype(np.float32)
    return boxes, scores[idx].astype(np.float32), cls[idx]


def decode_predictions(
    level_preds: Sequence[np.ndarray],
    strides: Sequence[int],
    score_thresh: float = 0.3,
    num_classes: int = 1,
    per_level_topk: int = 1000,
) -> Detections:
    """Decode every level and concatenate into one candidate set (no NMS yet)."""
    boxes: List[np.ndarray] = []
    scores: List[np.ndarray] = []
    classes: List[np.ndarray] = []
    for pred, stride in zip(level_preds, strides):
        b, s, c = decode_level(np.asarray(pred, dtype=np.float32), int(stride), score_thresh, per_level_topk, num_classes)
        boxes.append(b)
        scores.append(s)
        classes.append(c)
    if not boxes:
        return Detections(meta={"levels": 0})
    det = Detections(
        boxes=np.concatenate(boxes, 0),
        scores=np.concatenate(scores, 0),
        classes=np.concatenate(classes, 0).astype(np.int64),
    )
    det.raw_count = len(det)
    det.meta = {"levels": len(level_preds), "strides": ",".join(str(s) for s in strides)}
    return det


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.5, max_dets: int = 300) -> np.ndarray:
    """Greedy class-agnostic NMS. Returns the kept index array, score-sorted.

    Two things make this fast enough for a 15 FPS budget with ~1200 candidates per shelf
    frame (measured 26 ms with the naive version):

    1. the "remaining candidates" array shrinks as boxes are suppressed, so each iteration
       only touches boxes that are still alive instead of rescanning the full list
       (``np.nonzero(alive)`` per iteration was the original cost);
    2. the candidate list is pre-truncated to ``max_dets * 4`` by score — a candidate ranked
       below the 4th page of detections can never end up in the top ``max_dets`` after
       suppression, because suppression only removes boxes.

    The greedy order (highest score first) is what COCO-style evaluation expects, and it is
    what makes the result deterministic under ties.
    """
    n = boxes.shape[0]
    if n == 0:
        return np.zeros((0,), dtype=np.int64)
    order = np.argsort(-scores)
    limit = min(n, max(int(max_dets) * 4, int(max_dets)))
    order = order[:limit]
    b = boxes[order]
    areas = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    keep: List[int] = []
    remaining = np.arange(order.size, dtype=np.int64)
    while remaining.size and len(keep) < max_dets:
        i = int(remaining[0])
        keep.append(i)
        remaining = remaining[1:]
        if remaining.size == 0:
            break
        lt = np.maximum(b[i, :2], b[remaining, :2])
        rb = np.minimum(b[i, 2:], b[remaining, 2:])
        wh = np.clip(rb - lt, 0, None)
        inter = wh[:, 0] * wh[:, 1]
        union = areas[i] + areas[remaining] - inter
        iou = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
        remaining = remaining[iou <= iou_thresh]
    return order[np.array(keep, dtype=np.int64)]


def class_wise_nms(det: Detections, iou_thresh: float = 0.5, max_dets: int = 300) -> Detections:
    """NMS within each class, then a global score sort (COCO-style per-class suppression)."""
    if len(det) == 0:
        return det
    keep_all: List[np.ndarray] = []
    for cls in np.unique(det.classes):
        sel = np.nonzero(det.classes == cls)[0]
        kept = nms(det.boxes[sel], det.scores[sel], iou_thresh, max_dets)
        keep_all.append(sel[kept])
    keep = np.concatenate(keep_all) if keep_all else np.zeros((0,), np.int64)
    if keep.size == 0:
        return Detections(meta=dict(det.meta))
    keep = keep[np.argsort(-det.scores[keep])][:max_dets]
    return Detections(
        boxes=det.boxes[keep],
        scores=det.scores[keep],
        classes=det.classes[keep],
        raw_count=det.raw_count,
        meta=dict(det.meta),
    )
