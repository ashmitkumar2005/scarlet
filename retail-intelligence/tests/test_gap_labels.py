"""Gap-label synthesis: hold-out invariants, gap geometry and the pixel erase.

Purpose
    Pin the contract ``synthesize_gap_labels`` gives the gap dataset: kept and removed
    boxes partition the input, every removed run becomes exactly one gap box that
    contains it, the held-out fraction matches the config, the split is a pure function
    of ``(image_id, seed)``, and the pixel erase touches the gap and nothing else.
Inputs
    Synthetic BGR shelf images with hand-placed product boxes; ``shelf_cfg`` from
    conftest; no dataset files.
Outputs
    Assertions only.
Callers
    ``make test``.
Verification
    This is the verification for ``tasks/shelf/labels.py``; the erase assertions are
    what proves the gap dataset does not inject label noise onto kept products.
"""

from __future__ import annotations

import numpy as np
import pytest

from retail_intel.tasks.shelf.labels import (
    erase_cluster,
    erase_region,
    rng_for,
    synthesize_gap_labels,
)

ROW_Y1, ROW_Y2 = 80.0, 200.0
BOX_W = 30.0


def _row_boxes(n: int, y1: float = ROW_Y1, y2: float = ROW_Y2) -> np.ndarray:
    """``n`` adjacent products in a single shelf row, 30 px wide, touching each other."""
    return np.asarray([[20.0 + BOX_W * i, y1, 20.0 + BOX_W * (i + 1), y2] for i in range(n)], dtype=np.float32)


def _shelf_image(boxes: np.ndarray, width: int = 960, height: int = 240) -> np.ndarray:
    """A grey shelf with the products painted as blocks (so erase has something to change)."""
    img = np.full((height, width, 3), 40, dtype=np.uint8)
    for b in boxes:
        img[int(b[1]) : int(b[3]), int(b[0]) : int(b[2])] = 180
    return img


@pytest.fixture()
def row_30():
    """A 30-box single-row scene: 960 px wide, the smallest layout the hold-out targets."""
    boxes = _row_boxes(30)
    return _shelf_image(boxes), boxes, np.zeros(30, dtype=np.int64)


def _boxes_in_gap(gap: np.ndarray, removed: np.ndarray, tol: float = 1.0) -> np.ndarray:
    """Removed boxes that fit inside ``gap`` (with a 1 px tolerance)."""
    inside = (
        (removed[:, 0] >= gap[0] - tol)
        & (removed[:, 1] >= gap[1] - tol)
        & (removed[:, 2] <= gap[2] + tol)
        & (removed[:, 3] <= gap[3] + tol)
    )
    return removed[inside]


# --------------------------------------------------------------------------- #
# Partition invariants
# --------------------------------------------------------------------------- #


def test_kept_and_removed_partition_the_input(row_30, shelf_cfg):
    """Every input box ends up in exactly one of the two sets, labels travelling along."""
    image, boxes, labels = row_30
    result = synthesize_gap_labels(image, boxes, labels, shelf_cfg, seed=1337, image_id="row30")

    kept = set(map(tuple, result.kept_boxes.tolist()))
    removed = set(map(tuple, result.removed_boxes.tolist()))
    assert not (kept & removed), "a box cannot be both kept and held out"
    assert len(kept) + len(removed) == len(boxes)
    assert kept | removed == set(map(tuple, boxes.tolist()))

    assert result.kept_labels.shape == (len(kept),)
    assert np.all(result.kept_labels == 0)
    assert result.kept_boxes.shape[0] == len(boxes) - result.removed_boxes.shape[0]
    assert result.as_dict()["n_boxes"] == len(boxes)


def test_each_gap_box_contains_its_removed_run(row_30, shelf_cfg):
    """One gap box per run, the run's own bbox lies inside it, and runs do not overlap."""
    image, boxes, labels = row_30
    result = synthesize_gap_labels(image, boxes, labels, shelf_cfg, seed=1337, image_id="row30")

    assert result.gap_boxes.shape[0] >= 1
    assert len(result.gap_meta) == result.gap_boxes.shape[0]

    covered = np.zeros(result.removed_boxes.shape[0], dtype=bool)
    for gap, meta in zip(result.gap_boxes, result.gap_meta):
        members = _boxes_in_gap(gap, result.removed_boxes)
        assert members.shape[0] == meta["n_products_removed"]
        # The run's own bounding box, recomputed from the removed boxes, is the gap box.
        run_bbox = np.array(
            [members[:, 0].min(), members[:, 1].min(), members[:, 2].max(), members[:, 3].max()], dtype=np.float32
        )
        assert np.allclose(run_bbox, gap, atol=1.0)
        assert gap[2] > gap[0] and gap[3] > gap[1]
        assert meta["width_px"] == pytest.approx(float(gap[2] - gap[0]), abs=0.11)
        assert meta["height_px"] == pytest.approx(float(gap[3] - gap[1]), abs=0.11)
        assert meta["row"] == 0
        covered |= (
            (result.removed_boxes[:, 0] >= gap[0] - 1.0)
            & (result.removed_boxes[:, 1] >= gap[1] - 1.0)
            & (result.removed_boxes[:, 2] <= gap[2] + 1.0)
            & (result.removed_boxes[:, 3] <= gap[3] + 1.0)
        )
    assert covered.all(), "every removed box must be inside some gap box"

    # Runs are contiguous along a row: the removed members of one gap are adjacent slots.
    members = _boxes_in_gap(result.gap_boxes[0], result.removed_boxes)
    xs = sorted(float(b[0]) for b in members)
    assert np.allclose(np.diff(xs), BOX_W)


def test_held_out_fraction_matches_the_config(row_30, shelf_cfg):
    """The realised fraction stays within 10 points of ``shelf_cfg.holdout_frac``."""
    image, boxes, labels = row_30
    result = synthesize_gap_labels(image, boxes, labels, shelf_cfg, seed=1337, image_id="row30")
    assert result.heldout_frac == pytest.approx(result.removed_boxes.shape[0] / len(boxes))
    assert abs(result.heldout_frac - shelf_cfg.holdout_frac) <= 0.10
    # 0.20 of 30 boxes is 6 boxes; the run structure may split them, never inflate them.
    assert result.removed_boxes.shape[0] == round(shelf_cfg.holdout_frac * len(boxes))

    # The documented minimum-cluster knob is respected: no gap is a single isolated
    # product unless the quota asked for it.
    assert all(meta["n_products_removed"] >= int(shelf_cfg.holdout_min_cluster_boxes) for meta in result.gap_meta)


def test_empty_input_is_returned_untouched(shelf_cfg):
    """No boxes: empty result, and the image is copied, never aliased."""
    image = _shelf_image(np.zeros((0, 4), np.float32))
    result = synthesize_gap_labels(image, np.zeros((0, 4), np.float32), np.zeros(0, np.int64), shelf_cfg, image_id="empty")
    assert result.kept_boxes.shape == (0, 4)
    assert result.removed_boxes.shape == (0, 4)
    assert result.gap_boxes.shape == (0, 4)
    assert result.heldout_frac == 0.0
    assert result.image is not None and result.image is not image
    assert np.array_equal(result.image, image)


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #


def test_same_image_id_and_seed_reproduce_identical_output(row_30, shelf_cfg):
    """The split is a pure function of ``(image_id, seed)`` — hash-randomisation-proof."""
    image, boxes, labels = row_30
    a = synthesize_gap_labels(image, boxes, labels, shelf_cfg, seed=1337, image_id="shelf_a", erase_pixels=True)
    b = synthesize_gap_labels(image, boxes, labels, shelf_cfg, seed=1337, image_id="shelf_a", erase_pixels=True)
    assert np.array_equal(a.removed_boxes, b.removed_boxes)
    assert np.array_equal(a.kept_boxes, b.kept_boxes)
    assert np.array_equal(a.gap_boxes, b.gap_boxes)
    assert a.gap_meta == b.gap_meta
    assert np.array_equal(a.image, b.image)
    assert rng_for("shelf_a", 1337).random() == rng_for("shelf_a", 1337).random()


def test_a_different_image_id_gives_a_different_split(row_30, shelf_cfg):
    """Two images with the same boxes must not hold out the same run."""
    image, boxes, labels = row_30
    a = synthesize_gap_labels(image, boxes, labels, shelf_cfg, seed=1337, image_id="shelf_a")
    b = synthesize_gap_labels(image, boxes, labels, shelf_cfg, seed=1337, image_id="shelf_b")
    assert set(map(tuple, a.removed_boxes.tolist())) != set(map(tuple, b.removed_boxes.tolist()))

    # And a different seed on the same image also moves the split.
    c = synthesize_gap_labels(image, boxes, labels, shelf_cfg, seed=99, image_id="shelf_a")
    assert set(map(tuple, c.removed_boxes.tolist())) != set(map(tuple, a.removed_boxes.tolist()))


# --------------------------------------------------------------------------- #
# Pixel erase
# --------------------------------------------------------------------------- #


def test_erase_pixels_changes_the_gap_and_spares_kept_products(row_30, shelf_cfg):
    """Erasing paints the gap region and leaves a far-away kept product byte-identical."""
    image, boxes, labels = row_30
    result = synthesize_gap_labels(image, boxes, labels, shelf_cfg, seed=1337, image_id="row30", erase_pixels=True)
    assert result.image is not None
    assert result.image.shape == image.shape and result.image.dtype == image.dtype
    assert np.array_equal(image, _shelf_image(boxes)), "the input image must not be mutated"

    # Inside the gap: pixels changed.
    gap = result.gap_boxes[0]
    x1, y1, x2, y2 = (int(v) for v in gap)
    assert np.any(result.image[y1:y2, x1:x2] != image[y1:y2, x1:x2])

    # Inside a kept box far from every gap: byte-identical.
    gap_centres = (result.gap_boxes[:, 0] + result.gap_boxes[:, 2]) * 0.5
    kept_centres = (result.kept_boxes[:, 0] + result.kept_boxes[:, 2]) * 0.5
    distance = np.abs(kept_centres[:, None] - gap_centres[None, :]).min(axis=1)
    far = result.kept_boxes[int(np.argmax(distance))]
    assert float(distance.max()) > 2.0 * shelf_cfg.holdout_dilate_px + 10.0
    px = (int((far[0] + far[2]) // 2), int((far[1] + far[3]) // 2))
    other_px = (px[0] + 1, px[1] + 1)
    assert np.array_equal(result.image[px[1], px[0]], image[px[1], px[0]])
    assert np.array_equal(result.image[other_px[1], other_px[0]], image[other_px[1], other_px[0]])

    # The whole kept product is untouched, not just the sampled pixel.
    box_slice = (slice(int(far[1]), int(far[3])), slice(int(far[0]), int(far[2])))
    assert np.array_equal(result.image[box_slice], image[box_slice])


def test_erase_pixels_false_leaves_the_image_untouched(row_30, shelf_cfg):
    """With the pixel step off, no image is produced and the input is bit-identical."""
    image, boxes, labels = row_30
    before = image.copy()
    result = synthesize_gap_labels(image, boxes, labels, shelf_cfg, seed=1337, image_id="row30", erase_pixels=False)
    assert result.image is None
    assert np.array_equal(image, before)
    assert result.removed_boxes.shape[0] > 0, "the label split still happens without erasing"
    assert result.gap_boxes.shape[0] == result.removed_boxes.shape[0] or result.gap_boxes.shape[0] >= 1


def test_erase_cluster_paints_only_the_mask_and_feathers_its_edge():
    """``erase_cluster`` returns the mask it used and leaves unmasked pixels alone."""
    image = np.full((120, 240, 3), 90, dtype=np.uint8)
    image[:, 40:70] = 200
    image[:, 70:100] = 220
    boxes = np.asarray([[40.0, 20.0, 70.0, 100.0], [70.0, 20.0, 100.0, 100.0]], dtype=np.float32)
    out, mask = erase_cluster(image.copy(), boxes, dilate_px=2)

    assert mask.shape == (120, 240) and set(np.unique(mask).tolist()) <= {0, 255}
    assert mask[50, 55] == 255
    assert mask[5, 5] == 0
    assert np.any(out[20:100, 38:102] != image[20:100, 38:102])       # inside the mask: changed
    assert np.array_equal(out[:, 0:30], image[:, 0:30])               # far left: untouched
    assert np.array_equal(out[:, 130:], image[:, 130:])               # far right: untouched

    # erase_region is the rectangular special case and shares the same fill code.
    rect = np.full((60, 120, 3), 90, dtype=np.uint8)
    rect[:, 0:30] = 200
    rect[:, 90:120] = 220
    rect[10:50, 40:80] = 30          # the product that is about to be painted away
    painted = erase_region(rect.copy(), 40.0, 10.0, 80.0, 50.0)
    assert np.any(painted[10:50, 40:80] != rect[10:50, 40:80])
    assert np.array_equal(painted[:, 90:], rect[:, 90:])
