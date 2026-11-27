"""SKU-110K parquet -> COCO conversion and the letterboxing torch Dataset.

Purpose
    Prove the two halves of the shelf data path on a shard this test builds itself: the
    one-shot conversion into the repo's COCO layout, and the dataset that letterboxes,
    augments and returns network-space boxes.
Inputs
    A synthetic parquet shard written with pyarrow (real JPEG bytes via ``cv2.imencode``)
    in ``tmp_path``; no dataset download and no network.
Outputs
    Assertions only.
Callers
    ``make test``.
Verification
    This is the verification for ``tasks/shelf/sku110k_dataset.py``. The module skips
    itself when pyarrow is unavailable, because the shard cannot be built without it.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

pa = pytest.importorskip("pyarrow", reason="pyarrow is required to build the synthetic SKU-110K shard")
pq = pytest.importorskip("pyarrow.parquet", reason="pyarrow.parquet is required to write the shard")

from retail_intel.tasks.shelf.sku110k_dataset import (  # noqa: E402  (after the importorskip)
    CATEGORY_ID,
    Sku110kDataset,
    convert_shards_to_coco,
    coco_split_boxes,
    iter_parquet,
    load_coco,
)

IMAGE_W, IMAGE_H = 100, 60
BOX_W, BOX_H = 25.0, 40.0
BOXES_PER_ROW = 3


def _shard_schema() -> "pa.Schema":
    """The mirror's layout: JPEG bytes in a struct, boxes as fixed-size float lists."""
    return pa.schema(
        [
            ("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
            (
                "objects",
                pa.struct(
                    [
                        ("bbox", pa.list_(pa.list_(pa.float32(), 4))),
                        ("category", pa.list_(pa.int64())),
                    ]
                ),
            ),
        ]
    )


def _jpeg_bytes(seed: int) -> bytes:
    """A tiny but genuine JPEG (the conversion decodes it, so it cannot be a stub)."""
    rng = np.random.default_rng(seed)
    img = np.full((IMAGE_H, IMAGE_W, 3), 30, dtype=np.uint8)
    for j in range(BOXES_PER_ROW):
        x = 5 + j * 30
        img[10:50, x : x + 25] = tuple(int(c) for c in rng.integers(60, 240, size=3))
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _write_shard(path: Path, rows: int = 4) -> Path:
    """Write ``rows`` images, each with ``BOXES_PER_ROW`` boxes in xywh."""
    table = pa.Table.from_pylist(
        [
            {
                "image": {"bytes": _jpeg_bytes(i), "path": f"sku110k/{i}.jpg"},
                "objects": {
                    "bbox": [[5.0 + j * 30, 10.0, BOX_W, BOX_H] for j in range(BOXES_PER_ROW)],
                    "category": [1] * BOXES_PER_ROW,
                },
            }
            for i in range(rows)
        ],
        schema=_shard_schema(),
    )
    pq.write_table(table, str(path))
    return path


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    """A converted ``test`` split built once per module (4 images, 12 boxes)."""
    root = tmp_path_factory.mktemp("sku110k")
    shard = _write_shard(root / "shard0.parquet", rows=4)
    ann = convert_shards_to_coco([str(shard)], str(root / "processed"), "test")
    return {"root": root, "shard": shard, "ann": ann, "coco": load_coco(ann)}


# --------------------------------------------------------------------------- #
# Parquet -> COCO
# --------------------------------------------------------------------------- #


def test_iter_parquet_streams_bytes_boxes_and_paths(converted):
    """The reader yields the mirror's fields under stable names."""
    rows = list(iter_parquet([str(converted["shard"])]))
    assert len(rows) == 4
    first = rows[0]
    assert set(first) == {"jpeg", "path", "bbox", "category"}
    assert first["jpeg"][:2] == b"\xff\xd8"                      # a real JPEG SOI marker
    assert first["path"] == "sku110k/0.jpg"
    assert len(first["bbox"]) == BOXES_PER_ROW
    assert first["bbox"][0] == [5.0, 10.0, BOX_W, BOX_H]
    assert first["category"] == [1, 1, 1]


def test_convert_shards_to_coco_writes_the_repo_layout(converted):
    """Images on disk, a COCO json next to them, and the documented counts."""
    coco = converted["coco"]
    split_dir = Path(converted["ann"]).parent
    assert split_dir == converted["root"] / "processed" / "test"
    assert Path(converted["ann"]).name == "annotations_test.json"

    assert len(coco["images"]) == 4
    assert len(coco["annotations"]) == 4 * BOXES_PER_ROW
    assert coco["categories"] == [{"id": CATEGORY_ID, "name": "product", "supercategory": "object"}]
    assert coco["info"]["n_images"] == 4 and coco["info"]["n_boxes"] == 12

    for entry in coco["images"]:
        assert (split_dir / "images" / entry["file_name"]).exists()
        assert (entry["width"], entry["height"]) == (IMAGE_W, IMAGE_H)

    for ann in coco["annotations"]:
        assert ann["category_id"] == CATEGORY_ID
        assert ann["iscrowd"] == 0
        x, y, w, h = ann["bbox"]
        assert (w, h) == (BOX_W, BOX_H)
        assert ann["area"] == pytest.approx(w * h)
        assert 0 <= x and 0 <= y and x + w <= IMAGE_W and y + h <= IMAGE_H
    assert [a["id"] for a in coco["annotations"]] == list(range(1, 13))

    images, by_image = coco_split_boxes(coco)
    assert len(images) == 4
    assert sorted(by_image) == [1, 2, 3, 4]
    assert all(len(v) == BOXES_PER_ROW for v in by_image.values())


def test_conversion_is_idempotent(tmp_path):
    """A second call short-circuits on the ``.done`` marker instead of re-converting."""
    shard = _write_shard(tmp_path / "shard0.parquet", rows=4)
    out = tmp_path / "processed"
    ann = Path(convert_shards_to_coco([str(shard)], str(out), "test"))
    assert (ann.parent / ".done").exists()
    signature = json.loads((ann.parent / ".done").read_text())
    assert signature["shards"] == ["shard0.parquet"] and signature["limit"] is None

    # A sentinel that a re-conversion would overwrite proves the short-circuit.
    ann.write_text("SENTINEL", encoding="utf-8")
    mtimes = {p.name: p.stat().st_mtime_ns for p in (ann.parent / "images").glob("*.jpg")}
    again = convert_shards_to_coco([str(shard)], str(out), "test")
    assert again == str(ann)
    assert ann.read_text(encoding="utf-8") == "SENTINEL"
    assert {p.name: p.stat().st_mtime_ns for p in (ann.parent / "images").glob("*.jpg")} == mtimes

    # A different shard list is a different conversion: it must not be skipped.
    other = _write_shard(tmp_path / "shard1.parquet", rows=2)
    convert_shards_to_coco([str(other)], str(out), "test")
    assert ann.read_text(encoding="utf-8") != "SENTINEL"
    assert len(load_coco(str(ann))["images"]) == 2


def test_overhanging_gt_box_is_clamped_not_dropped(tmp_path):
    """A source box that hangs off the border is clipped to the image, and kept."""
    row = {
        "image": {"bytes": _jpeg_bytes(7), "path": "sku110k/edge.jpg"},
        "objects": {"bbox": [[90.0, 50.0, 40.0, 40.0]], "category": [1]},   # 30 px past the right edge
    }
    shard = tmp_path / "edge.parquet"
    pq.write_table(pa.Table.from_pylist([row], schema=_shard_schema()), str(shard))
    ann = convert_shards_to_coco([str(shard)], str(tmp_path / "processed"), "test")
    coco = load_coco(ann)

    assert len(coco["annotations"]) == 1, "the overhanging box must be clamped, not dropped"
    x, y, w, h = coco["annotations"][0]["bbox"]
    assert x == pytest.approx(90.0) and y == pytest.approx(50.0)
    assert (w, h) == (10.0, 10.0)                     # clamped to the 100x60 image
    assert x + w <= IMAGE_W and y + h <= IMAGE_H and w > 0 and h > 0
    assert coco["annotations"][0]["area"] == pytest.approx(w * h)


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #


def test_dataset_returns_letterboxed_chw_tensors_and_network_boxes(converted):
    """(3, 512, 512) float32 in [0, 1], boxes inside the letterboxed canvas."""
    ds = Sku110kDataset(converted["ann"], input_size=512, augment=False)
    assert len(ds) == 4
    for i in range(len(ds)):
        image, boxes, labels = ds[i]
        assert image.shape == (3, 512, 512)
        assert image.dtype == torch.float32
        assert float(image.min()) >= 0.0 and float(image.max()) <= 1.0
        assert boxes.shape == (BOXES_PER_ROW, 4) and boxes.dtype == torch.float32
        assert labels.shape == (BOXES_PER_ROW,) and labels.dtype == torch.int64
        assert torch.all(labels == 0), "single-class shelf data uses label index 0"
        arr = boxes.numpy()
        assert arr.min() >= 0.0 and arr.max() <= 512.0
        assert np.all(arr[:, 2] > arr[:, 0]) and np.all(arr[:, 3] > arr[:, 1])

        # The letterbox scales the 100x60 image up by 5.12: box width 25 -> 128 px.
        assert arr[0, 2] - arr[0, 0] == pytest.approx(BOX_W * 512.0 / IMAGE_W, rel=0.02)


def test_augment_false_is_deterministic(converted):
    """Two reads of the same item are bit-identical when augmentation is off."""
    ds = Sku110kDataset(converted["ann"], input_size=512, augment=False)
    img_a, box_a, lab_a = ds[1]
    img_b, box_b, lab_b = ds[1]
    assert torch.equal(img_a, img_b)
    assert torch.equal(box_a, box_b)
    assert torch.equal(lab_a, lab_b)


def test_augment_true_with_different_seeds_changes_the_boxes(converted):
    """The augmenting dataset is seeded, and different seeds really do differ."""
    ds_a = Sku110kDataset(converted["ann"], input_size=512, augment=True, seed=1337)
    ds_b = Sku110kDataset(converted["ann"], input_size=512, augment=True, seed=2024)
    ds_a2 = Sku110kDataset(converted["ann"], input_size=512, augment=True, seed=1337)

    differing = 0
    for i in range(len(ds_a)):
        box_a = ds_a[i][1]
        box_b = ds_b[i][1]
        box_a2 = ds_a2[i][1]
        assert box_a.shape == box_a2.shape and torch.equal(box_a, box_a2)   # same seed -> same boxes
        if box_a.shape != box_b.shape or not torch.equal(box_a, box_b):
            differing += 1
    assert differing >= 1, "different seeds produced identical geometry on every image"

    # Augmentation must not leave any box outside the canvas either.
    for i in range(len(ds_a)):
        boxes = ds_a[i][1].numpy()
        assert boxes.size == 0 or (boxes.min() >= 0.0 and boxes.max() <= 512.0)


def test_dataset_can_be_built_without_labels(converted):
    """``load_labels=False`` yields images with empty box/label tensors."""
    ds = Sku110kDataset(converted["ann"], input_size=512, augment=False, load_labels=False)
    image, boxes, labels = ds[0]
    assert image.shape == (3, 512, 512)
    assert boxes.shape == (0, 4) and labels.shape == (0,)


def test_max_images_takes_a_deterministic_stride_subset(converted):
    """A capped dataset is a uniform subset, not just the first N images."""
    ds = Sku110kDataset(converted["ann"], input_size=512, augment=False, max_images=2)
    assert len(ds) == 2
    names = [d["file_name"] for d in ds.images]
    assert names == sorted(names)                      # first, then a strided second
    assert names[0] == converted["coco"]["images"][0]["file_name"]
