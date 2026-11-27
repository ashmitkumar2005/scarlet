"""I/O subpackage: video decoding and image geometry.

Purpose
    Namespace marker for the input side of the pipeline. Imports are re-exported
    so ``from retail_intel.io import letterbox_blob`` works without knowing the
    module layout.

Inputs
    none.
Outputs
    ``Frame``, ``VideoSource``, ``RingBuffer``, ``LetterboxMeta``, ``letterbox``,
    ``letterbox_blob``, ``undo_letterbox``.
Callers
    ``retail_intel.pipeline.*``, ``retail_intel.models.*``, ``scripts/*.py``.
Verification
    ``tests/test_image_ops.py`` and ``tests/test_pipeline_smoke.py`` import through
    this namespace, so a broken re-export fails the suite.
"""

from __future__ import annotations

from .image_ops import (
    LetterboxMeta,
    batch_letterbox,
    boxes_iou_matrix,
    clip_boxes,
    letterbox,
    letterbox_blob,
    resize_keep_aspect,
    scale_boxes,
    to_gray,
    undo_letterbox,
)
from .video_source import Frame, RingBuffer, VideoSource, is_stream_source, make_sample_clip

__all__ = [
    "Frame",
    "RingBuffer",
    "VideoSource",
    "is_stream_source",
    "make_sample_clip",
    "LetterboxMeta",
    "letterbox",
    "letterbox_blob",
    "undo_letterbox",
    "scale_boxes",
    "clip_boxes",
    "resize_keep_aspect",
    "to_gray",
    "boxes_iou_matrix",
    "batch_letterbox",
]
