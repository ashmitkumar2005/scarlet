"""Shelf evaluation wiring: gaps and products on a 4-image synthetic split.

Purpose
    Prove ``evaluate_gaps`` and ``evaluate_products`` run end to end — dataset load,
    detector call, gap chain, metric — and return the documented dict, without a
    trained checkpoint and without the real SKU-110K split.
Inputs
    Four 300x200 synthetic shelf images written into a ``data/processed``-shaped
    directory inside ``tmp_path``, plus stub detectors that return the boxes the
    ground truth was built from.
Outputs
    Assertions only.
Callers
    ``make test``.
Verification
    This is the verification for the evaluation half of ``tasks/shelf/shelf_model.py``.
    The last two tests pin the head/decoder channel contract (single-class heads are 5
    channels, multi-class heads are 5 + C) that both evaluation paths depend on.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Sequence, Tuple

import cv2
import numpy as np
import pytest

from retail_intel.models.base import Detector, DetectorSpec
from retail_intel.models.postprocess import Detections
from retail_intel.io.image_ops import LetterboxMeta
from retail_intel.tasks.shelf.shelf_model import evaluate_gaps, evaluate_products

IMAGE_W, IMAGE_H = 300, 200
N_PRODUCTS = 10
BOX_W, BOX_H = 30.0, 60.0
ROW_Y = 40.0
# The two slots held out of each image's labels; the gap is their union box.
HOLES = ((3, 4), (5, 6), (3, 4), (6, 7))


class ScriptedDetector(Detector):
    """Deterministic detector that replays one scripted box set per call.

    The evaluation code only needs ``infer_frame``: boxes in the frame's own pixel
    space plus the letterbox metadata it already undid. Returning the boxes the
    ground truth was built from isolates the evaluation wiring from detector accuracy.
    """

    def __init__(self, script: Sequence[Tuple[np.ndarray, np.ndarray]], classes=("product",)):
        spec = DetectorSpec(
            name="scripted_shelf",
            weights="",
            input_size=320,
            classes=tuple(classes),
            score_thresh=0.05,
            max_dets=400,
        )
        super().__init__(spec)
        self.script = list(script)
        self.calls = 0

    def _run(self, blob: np.ndarray):  # noqa: D401 - unused, see infer_frame
        raise NotImplementedError("scripted detector overrides infer_frame")

    def infer_frame(self, frame_bgr: np.ndarray):
        """Return the next scripted box set in original frame pixels."""
        boxes, scores = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        h, w = frame_bgr.shape[:2]
        meta = LetterboxMeta(
            orig_w=w, orig_h=h, net_w=self.input_size, net_h=self.input_size, ratio=1.0, pad_x=0.0, pad_y=0.0
        )
        return Detections(boxes=boxes.copy(), scores=scores.copy(), classes=np.zeros(len(boxes), np.int64)), meta

    def close(self) -> None:
        """Nothing to release."""
        return None


def _products() -> np.ndarray:
    """Ten adjacent products in one shelf row, touching so the hole has exact edges."""
    return np.asarray(
        [[10.0 + BOX_W * i, ROW_Y, 10.0 + BOX_W * (i + 1), ROW_Y + BOX_H] for i in range(N_PRODUCTS)],
        dtype=np.float32,
    )


def _scene(index: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(image, product_boxes, gap_box)`` for one synthetic shelf.

    The image really shows the hole (the held-out slots are painted as shelf plane),
    so the split on disk looks like what the prep script produces.
    """
    products = _products()
    image = np.full((IMAGE_H, IMAGE_W, 3), 40, dtype=np.uint8)
    for box in products:
        image[int(box[1]) : int(box[3]), int(box[0]) : int(box[2])] = 150 + 10 * index
    first, last = HOLES[index]
    gap = np.asarray(
        [[products[first, 0], ROW_Y, products[last, 2], ROW_Y + BOX_H]],
        dtype=np.float32,
    )
    image[int(gap[0, 1]) : int(gap[0, 3]), int(gap[0, 0]) : int(gap[0, 2])] = 90
    return image, products, gap


def _write_split(root: Path):
    """Write ``sku110k/test`` and ``sku110k_gap/test``; return the detectors' scripts.

    Returns ``(product_script, kept_script)``: the products are the GT of the product
    split, the kept boxes are the evidence the gap detector needs to find each hole.
    """
    scenes = [_scene(i) for i in range(4)]
    product_script = [(products, np.full(len(products), 0.9, dtype=np.float32)) for _, products, _ in scenes]
    kept_script = [
        (
            np.delete(products, list(HOLES[i]), axis=0),
            np.full(N_PRODUCTS - len(HOLES[i]), 0.9, dtype=np.float32),
        )
        for i, (_, products, _) in enumerate(scenes)
    ]

    for split, ann_name, which in (
        ("sku110k", "annotations_test.json", "products"),
        ("sku110k_gap", "gap_annotations_test.json", "gap"),
    ):
        split_dir = root / split / "test"
        (split_dir / "images").mkdir(parents=True, exist_ok=True)
        images, annotations = [], []
        next_id = 1
        for i, (image, products, gap) in enumerate(scenes):
            name = f"{split}_{i:06d}.jpg"
            cv2.imwrite(str(split_dir / "images" / name), image)
            images.append({"id": i + 1, "file_name": name, "width": IMAGE_W, "height": IMAGE_H})
            source = products if which == "products" else gap
            for box in source:
                x1, y1, x2, y2 = (float(v) for v in box)
                annotations.append(
                    {
                        "id": next_id,
                        "image_id": i + 1,
                        "category_id": 1,
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "area": (x2 - x1) * (y2 - y1),
                        "iscrowd": 0,
                    }
                )
                next_id += 1
        payload = {
            "info": {"split": "test", "n_images": 4, "n_boxes": len(annotations)},
            "licenses": [],
            "categories": [{"id": 1, "name": "product", "supercategory": "object"}],
            "images": images,
            "annotations": annotations,
        }
        (split_dir / ann_name).write_text(json.dumps(payload), encoding="utf-8")
    return product_script, kept_script


def _cfg_for(tmp_path: Path, cfg):
    """The dev config with ``paths.processed_dir`` pointed at the synthetic split."""
    return replace(cfg, paths=replace(cfg.paths, processed_dir=str(tmp_path)))


@pytest.fixture()
def split(tmp_path, cfg):
    """The synthetic processed split plus the config and scripts that read it."""
    product_script, gap_script = _write_split(tmp_path)
    return {"cfg": _cfg_for(tmp_path, cfg), "products": product_script, "gaps": gap_script, "root": tmp_path}


# --------------------------------------------------------------------------- #
# Gap evaluation
# --------------------------------------------------------------------------- #


def test_evaluate_gaps_recovers_the_synthesised_holes(split):
    """Feeding the kept products back in reproduces the holes: gap mAP@0.5 > 0."""
    detector = ScriptedDetector(split["gaps"])
    try:
        result = evaluate_gaps(split["cfg"], detector, split="test")
    finally:
        detector.close()

    assert {"map50", "map50_95", "n_images"} <= set(result)
    assert result["n_images"] == 4
    assert result["map50"] > 0.0, result
    assert 0.0 <= result["map50_95"] <= result["map50"]
    assert result["mean_predicted_gaps"] == pytest.approx(1.0)
    assert result["split"] == "test"
    assert detector.calls == 4, "one inference per image in the split"


def test_evaluate_gaps_scores_zero_for_a_detector_that_sees_nothing(split, blind_queue_detector):
    """The metric is not vacuous: no product detections means no gap agrees with the GT."""
    result = evaluate_gaps(split["cfg"], blind_queue_detector, split="test")
    assert result["n_images"] == 4
    assert result["map50"] == 0.0
    assert result["mean_predicted_gaps"] == 0.0


def test_evaluate_gaps_respects_the_limit(split):
    """``limit`` caps the number of images the evaluation touches."""
    detector = ScriptedDetector(split["gaps"])
    try:
        result = evaluate_gaps(split["cfg"], detector, split="test", limit=2)
    finally:
        detector.close()
    assert result["n_images"] == 2
    assert detector.calls == 2


# --------------------------------------------------------------------------- #
# Product evaluation
# --------------------------------------------------------------------------- #


def test_evaluate_products_perfect_stub_scores_one(split):
    """A stub that returns the ground-truth boxes exactly must score map50 == 1.0."""
    detector = ScriptedDetector(split["products"])
    try:
        result = evaluate_products(split["cfg"], detector, split="test")
    finally:
        detector.close()

    assert {"map50", "map50_95", "n_images"} <= set(result)
    assert result["map50"] == 1.0
    assert result["map50_95"] == 1.0
    assert result["n_images"] == 4
    assert result["split"] == "test"
    assert result["detector"]["name"] == "scripted_shelf"
    assert detector.calls == 4


def test_evaluate_products_ignores_a_trailing_false_positive(split):
    """One lower-scored extra box: every GT is still matched, so AP stays 1.0."""
    products = _scene(0)[1]
    extra = np.asarray([[250.0, 120.0, 280.0, 180.0]], dtype=np.float32)
    script = [
        (np.vstack([products, extra]), np.concatenate([np.full(len(products), 0.9, np.float32), [0.06]]))
        for _ in range(4)
    ]
    detector = ScriptedDetector(script)
    try:
        result = evaluate_products(split["cfg"], detector, split="test")
    finally:
        detector.close()
    assert result["map50"] == pytest.approx(1.0, abs=1e-6)
    assert result["n_images"] == 4


# --------------------------------------------------------------------------- #
# Head/decoder channel contract (what every trained checkpoint depends on)
# --------------------------------------------------------------------------- #


def test_single_class_head_is_accepted_by_the_decoder():
    """The repo's only configured model (one class) must decode.

    ``TinyDet`` skips the class branch for ``num_classes <= 1``, so the head is 4 box
    distances + objectness = 5 channels, while ``decode_level`` is handed the configured
    ``num_classes=1`` by every caller (``base.py``, ``detector_torch``, ``shelf_model``,
    ``queue_model``). Mismatching the two made every served/evaluated checkpoint raise
    ``channel mismatch``; this asserts the decoder accepts the 5-channel head.
    """
    import torch

    from retail_intel.models.arch import TinyDet, TinyDetConfig
    from retail_intel.models.postprocess import decode_predictions

    model = TinyDet(TinyDetConfig(num_classes=1, width_mult=0.25, depth=(1, 1, 1)))
    with torch.no_grad():
        preds = model(torch.zeros(1, 3, 320, 320))
    det = decode_predictions(
        [p.numpy() for p in preds], strides=(8, 16, 32), score_thresh=0.3, num_classes=1
    )
    assert det.boxes.shape[0] >= 0


def test_multiclass_head_forward_matches_the_neck_channels():
    """A class-carrying head must have the channels its input actually has.

    The class conv is applied to the neck feature map (width ``c3/c4/c5``), not to the
    narrower head-hidden tensor the box/objectness branches end on; building it from the
    wrong width raised ``RuntimeError`` at the first forward pass for ``num_classes > 1``.
    """
    import torch

    from retail_intel.models.arch import TinyDet, TinyDetConfig

    model = TinyDet(TinyDetConfig(num_classes=2, width_mult=0.25, depth=(1, 1, 1)))
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 320, 320))
    assert [tuple(o.shape[1:2]) for o in out] == [(7,), (7,), (7,)]