"""Letterbox round-trip, padding and coordinate-mapping tests.

Purpose
    Verify the one piece of geometry every other number depends on.
Inputs
    Synthetic images and random boxes.
Outputs
    Assertions only.
Callers
    ``make test``.
Verification
    This *is* the verification for ``io/image_ops.py``.
"""

from __future__ import annotations

import numpy as np

from retail_intel.io.image_ops import (
    LetterboxMeta,
    boxes_iou_matrix,
    clip_boxes,
    letterbox,
    letterbox_blob,
    scale_boxes,
    undo_letterbox,
)


def test_letterbox_roundtrip_within_one_pixel():
    """original -> network -> original loses at most 1 px on any coordinate."""
    rng = np.random.default_rng(0)
    for w, h in ((320, 240), (1920, 1080), (640, 640), (1000, 999)):
        img = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
        _, meta = letterbox(img, (640, 640))
        boxes = rng.uniform([0, 0, 10, 10], [w - 1, h - 1, w, h], size=(500, 4)).astype(np.float32)
        boxes[:, 2] = np.clip(boxes[:, 2], boxes[:, 0] + 1, w)
        boxes[:, 3] = np.clip(boxes[:, 3], boxes[:, 1] + 1, h)
        net = meta.to_network(boxes)
        back = meta.to_original(net)
        assert np.allclose(back, boxes, atol=1.0), f"max drift {(np.abs(back - boxes)).max()} for {w}x{h}"


def test_letterbox_pads_with_114_and_keeps_aspect():
    """Padding is exactly (114, 114, 114) and the aspect ratio is preserved."""
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    padded, meta = letterbox(img, (640, 640))
    assert padded.shape == (640, 640, 3)
    # A 320x240 image scaled by 2.0 is 640x480: 160 px of padding, 80 top and bottom.
    assert meta.ratio == 2.0
    assert padded[0, 0].tolist() == [114, 114, 114]
    assert padded[-1, -1].tolist() == [114, 114, 114]
    assert padded[320, 320].tolist() == [0, 0, 0]


def test_no_scaleup_never_enlarges():
    """``scaleup=False`` leaves an image smaller than the canvas unpadded-but-unscaled."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    padded, meta = letterbox(img, (640, 640), scaleup=False)
    assert meta.ratio == 1.0
    assert padded.shape == (640, 640, 3)


def test_blob_shape_and_range():
    """The model blob is (1, 3, H, W) float32 in [0, 1] with RGB channel order."""
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    img[:, :, 2] = 255  # red in BGR
    blob, meta = letterbox_blob(img, (320, 320))
    assert blob.shape == (1, 3, 320, 320)
    assert blob.dtype == np.float32
    assert blob.min() >= 0.0 and blob.max() <= 1.0
    # A 200x100 image in a 320x320 canvas scales by 1.6 -> 320x160 with 80 px of
    # padding top and bottom; sample the middle of the image, not the padding.
    assert meta.ratio == 1.6
    assert abs(float(blob[0, 0, 160, 160]) - 1.0) < 1e-6      # red stays red
    assert abs(float(blob[0, 2, 160, 160]) - 0.0) < 1e-6      # blue stays empty
    assert abs(float(blob[0, 0, 5, 5]) - 114 / 255) < 1e-6    # top padding, BGR 114


def test_undo_letterbox_clips_to_frame():
    """Boxes that fall in the padding are clipped back inside the original frame."""
    meta = LetterboxMeta(orig_w=100, orig_h=100, net_w=640, net_h=640, ratio=1.0, pad_x=270.0, pad_y=270.0)
    boxes = np.asarray([[0.0, 0.0, 640.0, 640.0]], dtype=np.float32)
    out = undo_letterbox(boxes, meta, clip=True)
    assert out[0].tolist() == [0.0, 0.0, 100.0, 100.0]


def test_scale_and_clip_boxes():
    """Independent x/y scaling then clipping lands inside the frame."""
    boxes = np.asarray([[10.0, 10.0, 20.0, 20.0]], dtype=np.float32)
    scaled = scale_boxes(boxes, 2.0, 3.0)
    assert scaled[0].tolist() == [20.0, 30.0, 40.0, 60.0]
    clipped = clip_boxes(scaled, 30, 30)
    assert clipped[0].tolist() == [20.0, 30.0, 30.0, 30.0]


def test_iou_matrix_known_values():
    """IoU of identical boxes is 1, of disjoint boxes is 0, of half-overlap is 1/3."""
    a = np.asarray([[0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 10, 10]], dtype=np.float32)
    b = np.asarray([[0, 0, 10, 10], [20, 20, 30, 30], [5, 0, 15, 10]], dtype=np.float32)
    iou = boxes_iou_matrix(a, b)
    assert iou[0, 0] == 1.0
    assert iou[0, 1] == 0.0
    assert abs(iou[0, 2] - 1 / 3) < 1e-5
