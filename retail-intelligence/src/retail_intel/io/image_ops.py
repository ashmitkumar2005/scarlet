"""Geometric pre-processing shared by every model and every task.

Purpose
    One implementation of letterbox / resize / normalise / coordinate round-trip.
    Getting the inverse mapping wrong is the classic silent way to lose 5 mAP, so
    it lives in exactly one place and is unit-tested against a random-box round-trip.

Inputs
    ``numpy`` BGR frames as produced by :mod:`retail_intel.io.video_source`
    (OpenCV convention), target ``(h, w)``, box arrays shaped ``(N, 4)`` or ``(N, 6)``
    in ``[x1, y1, x2, y2]`` (absolute pixels in whichever frame of reference the
    caller names).

Outputs
    Padded ``float32`` NCHW blob, and :class:`LetterboxMeta`, which converts boxes
    letterbox-space <-> original-frame-space.

Callers
    ``retail_intel.pipeline.pipeline`` (pre/post-processing), ``models.export``
    (calibration set), ``models.postprocess``, the dataset classes, and the
    gap-label synthesis script.

Verification
    ``tests/test_image_ops.py``: (a) a random 1-round-trip of 500 boxes is within
    1 px after mapping original -> letterbox -> original; (b) padding is exactly
    ``(114, 114, 114)``; (c) ``scaleup=False`` never enlarges an image.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import cv2
import numpy as np

__all__ = [
    "LetterboxMeta",
    "letterbox",
    "letterbox_blob",
    "undo_letterbox",
    "scale_boxes",
    "clip_boxes",
    "resize_keep_aspect",
    "to_gray",
]

PAD_VALUE = 114  # YOLO-family convention; statistically neutral for ImageNet norms


@dataclass(frozen=True)
class LetterboxMeta:
    """Everything needed to map coordinates between original and network space.

    The mapping is affine and separable, which is why two floats (``ratio`` and
    the two paddings) fully describe it::

        x_net = x_orig * ratio + pad_x
        y_net = y_orig * ratio + pad_y
        x_orig = (x_net - pad_x) / ratio
        y_orig = (y_net - pad_y) / ratio
    """

    orig_w: int
    orig_h: int
    net_w: int
    net_h: int
    ratio: float
    pad_x: float
    pad_y: float

    def to_original(self, boxes: np.ndarray) -> np.ndarray:
        """Map ``(N, >=4)`` boxes from network space back to original pixels.

        Only the first four columns are transformed; trailing columns (score,
        class id) pass through untouched.
        """
        out = np.asarray(boxes, dtype=np.float32).copy()
        if out.size == 0:
            return out.reshape(0, 4)
        out[:, [0, 2]] = (out[:, [0, 2]] - self.pad_x) / self.ratio
        out[:, [1, 3]] = (out[:, [1, 3]] - self.pad_y) / self.ratio
        return out

    def to_network(self, boxes: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`to_original`: original pixels -> network space."""
        out = np.asarray(boxes, dtype=np.float32).copy()
        if out.size == 0:
            return out.reshape(0, 4)
        out[:, [0, 2]] = out[:, [0, 2]] * self.ratio + self.pad_x
        out[:, [1, 3]] = out[:, [1, 3]] * self.ratio + self.pad_y
        return out

    def as_dict(self) -> dict:
        """JSON-safe view, embedded in FrameResult so overlays can be drawn client-side."""
        return {
            "orig_w": int(self.orig_w),
            "orig_h": int(self.orig_h),
            "net_w": int(self.net_w),
            "net_h": int(self.net_h),
            "ratio": round(float(self.ratio), 6),
            "pad_x": round(float(self.pad_x), 3),
            "pad_y": round(float(self.pad_y), 3),
        }


def letterbox(
    img: np.ndarray,
    new_shape: Tuple[int, int] = (640, 640),
    color: int = PAD_VALUE,
    scaleup: bool = True,
) -> Tuple[np.ndarray, LetterboxMeta]:
    """Aspect-preserving resize + centre pad.

    ``new_shape`` is ``(height, width)``. Padding is split as evenly as the odd
    pixel budget allows (``pad_left = floor(dw)``), and the *fractional* leftover
    is remembered in :class:`LetterboxMeta` so the inverse mapping stays exact
    rather than losing up to 0.5 px on one axis.
    """
    h, w = img.shape[:2]
    new_h, new_w = int(new_shape[0]), int(new_shape[1])
    ratio = min(new_h / h, new_w / w)
    if not scaleup:
        ratio = min(ratio, 1.0)

    unpad_w, unpad_h = int(round(w * ratio)), int(round(h * ratio))
    if (w, h) != (unpad_w, unpad_h):
        interp = cv2.INTER_LINEAR if ratio > 1 else cv2.INTER_AREA
        img = cv2.resize(img, (unpad_w, unpad_h), interpolation=interp)

    dw = (new_w - unpad_w) / 2.0
    dh = (new_h - unpad_h) / 2.0
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))

    padded = cv2.copyMakeBorder(
        img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(color, color, color)
    )
    if padded.shape[0] != new_h or padded.shape[1] != new_w:
        # copyMakeBorder rounds the odd pixel on one side; force the exact shape.
        padded = cv2.resize(padded, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    meta = LetterboxMeta(
        orig_w=w, orig_h=h, net_w=new_w, net_h=new_h, ratio=float(ratio), pad_x=float(left), pad_y=float(top)
    )
    return padded, meta


def letterbox_blob(
    img: np.ndarray,
    new_shape: Tuple[int, int] = (640, 640),
    color: int = PAD_VALUE,
    scaleup: bool = True,
    rgb: bool = True,
    dtype: np.dtype = np.float32,
) -> Tuple[np.ndarray, LetterboxMeta]:
    """Letterbox -> normalise to ``[0, 1]`` -> CHW -> batch dim. Model input.

    Returns ``(blob, meta)`` with ``blob`` shaped ``(1, 3, H, W)``.
    """
    padded, meta = letterbox(img, new_shape=new_shape, color=color, scaleup=scaleup)
    if rgb:
        padded = padded[:, :, ::-1]
    arr = np.ascontiguousarray(padded.transpose(2, 0, 1), dtype=dtype) / 255.0
    return arr[None, ...], meta


def undo_letterbox(boxes: np.ndarray, meta: LetterboxMeta, clip: bool = True) -> np.ndarray:
    """Functional form of :meth:`LetterboxMeta.to_original` (kept for array callers)."""
    out = meta.to_original(boxes)
    if clip and out.size:
        out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, meta.orig_w)
        out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, meta.orig_h)
    return out


def scale_boxes(boxes: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """Scale ``(N, 4+)`` boxes by independent x/y factors (used for ROI resolution)."""
    out = np.asarray(boxes, dtype=np.float32).copy()
    if out.size == 0:
        return out.reshape(0, 4)
    out[:, [0, 2]] *= sx
    out[:, [1, 3]] *= sy
    return out


def clip_boxes(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    """Clamp ``(N, >=4)`` boxes to the frame; degenerate boxes become zero-area."""
    out = np.asarray(boxes, dtype=np.float32).copy()
    if out.size == 0:
        return out.reshape(0, 4)
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0.0, float(width))
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0.0, float(height))
    return out


def resize_keep_aspect(img: np.ndarray, max_side: int) -> Tuple[np.ndarray, float]:
    """Downscale so ``max(h, w) == max_side``; never upscales. Returns ``(img, ratio)``."""
    h, w = img.shape[:2]
    ratio = min(1.0, max_side / float(max(h, w)))
    if ratio == 1.0:
        return img, 1.0
    return cv2.resize(img, (int(round(w * ratio)), int(round(h * ratio))), interpolation=cv2.INTER_AREA), ratio


def to_gray(img: np.ndarray) -> np.ndarray:
    """BGR -> single-channel uint8 (used by the ROI editor's dimmed backdrop)."""
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def boxes_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between ``(N, 4)`` and ``(M, 4)`` boxes in the same coordinate frame.

    Implemented with ``min/max`` broadcasting rather than a loop: N is ~500 boxes
    per frame for SKU-110K and this is the tracker's and NMS's inner kernel.
    """
    a = np.asarray(a, dtype=np.float32).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0).astype(np.float32)


def batch_letterbox(
    images: Sequence[np.ndarray], new_shape: Tuple[int, int] = (640, 640)
) -> Tuple[np.ndarray, list]:
    """Letterbox a list of frames into one NCHW blob plus their metas (calibration / eval)."""
    blobs, metas = [], []
    for img in images:
        blob, meta = letterbox_blob(img, new_shape=new_shape)
        blobs.append(blob)
        metas.append(meta)
    return np.concatenate(blobs, axis=0), metas
