"""Target assignment and loss contract for TinyDet training.

Purpose
    Verify the two properties training silently depends on: (a) no ground-truth box is
    ever dropped by the assigner, and the positive cells it picks for a hand-checkable
    box are exactly the cells whose centre falls inside it; (b) the loss is finite,
    non-negative, has the documented weighting, and actually goes down when optimised.
Inputs
    Synthetic single-box and two-box batches in letterbox pixel space, 256x256 input.
Outputs
    Assertions only.
Callers
    ``make test``.
Verification
    This *is* the verification for ``models/loss.py``.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from retail_intel.models.arch import BOX_SCALE, TinyDet, TinyDetConfig
from retail_intel.models.loss import TinyDetLoss, assign_targets

INPUT = 256
STRIDES = (8, 16, 32)
LEVEL_SHAPES = [(1, INPUT // s, INPUT // s) for s in STRIDES]
SINGLE_CLASS = 1


@pytest.fixture()
def tiny() -> TinyDet:
    """A fresh width-0.25 TinyDet, seeded so the optimisation trajectory is fixed."""
    torch.manual_seed(0)
    return TinyDet(TinyDetConfig(num_classes=SINGLE_CLASS, width_mult=0.25, depth=(1, 1, 1)))


@pytest.fixture()
def capped_threads():
    """Pin intra-op threads to 2 for the heavy loops and restore them afterwards.

    Torch defaults to ``cpu_count - 1`` threads. On a box that is also running a dozen
    other test suites that oversubscribes hard: the same 10 training steps measured
    0.64 s with 2 threads and 53.8 s with 12.
    """
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def _one_box(x1: float, y1: float, x2: float, y2: float):
    return [torch.tensor([[x1, y1, x2, y2]], dtype=torch.float32)], [torch.tensor([0])]


def _positives(box, classes: int = SINGLE_CLASS):
    """Per-level positive-cell counts for a single-box image, plus the boolean maps."""
    boxes, labels = _one_box(*box)
    _, _, _, pos_t = assign_targets(boxes, labels, LEVEL_SHAPES, STRIDES, classes)
    return [int(p.sum()) for p in pos_t], pos_t


@pytest.mark.parametrize(
    "box",
    [
        (113.0, 113.0, 143.0, 143.0),      # 30x30: comfortably inside stride 8
        (10.0, 10.0, 13.0, 13.0),          # 3x3: thinner than the stride
        (8.5, 8.5, 11.0, 11.0),            # centre lands between two cells
        (200.0, 8.0, 204.0, 120.0),        # thin in x, tall in y
        (0.0, 0.0, 1.0, 1.0),              # degenerate corner box
        (60.0, 60.0, 180.0, 180.0),        # large: must be routed to stride 32
        (0.0, 0.0, 250.0, 250.0),          # largest box the assignment must place
    ],
)
def test_every_gt_box_gets_at_least_one_positive_cell(box):
    """The "no dropped box" invariant: each GT box owns >= 1 positive somewhere."""
    per_level, _ = _positives(box)
    assert sum(per_level) >= 1, f"box {box} produced no positive cell at any level"


def test_every_box_in_a_multibox_image_gets_a_positive_cell():
    """Three boxes on one image: the assignment must place at least one cell per box."""
    boxes = [torch.tensor([[10.0, 10.0, 13.0, 13.0], [113.0, 113.0, 143.0, 143.0], [40.0, 40.0, 150.0, 150.0]])]
    labels = [torch.tensor([0, 0, 0])]
    _, _, _, pos_t = assign_targets(boxes, labels, LEVEL_SHAPES, STRIDES, SINGLE_CLASS)
    total = sum(int(p.sum()) for p in pos_t)
    assert total >= 3, f"3 boxes must own >= 3 cells, got {total}"


def test_single_box_positive_pattern_matches_hand_computed_cells():
    """A 30x30 box at (113,113,143,143): exactly the stride-8 cells 14..17 in x and y.

    Cell centres on level 0 are ``(i + 0.5) * 8 = 4, 12, ... 124, 132, ...``, so the
    centres strictly inside 113 < c < 143 are 116, 124, 132, 140 -> indices 14..17. The
    box is 30x30 (sqrt area = 30) which routes it to stride 8, not 16 or 32.
    """
    per_level, pos_t = _positives((113.0, 113.0, 143.0, 143.0))
    assert per_level == [16, 0, 0], f"expected 16 positives on level 0 only, got {per_level}"

    expected = {(i, j) for i in (14, 15, 16, 17) for j in (14, 15, 16, 17)}
    got = {(int(i), int(j)) for i, j in zip(*torch.nonzero(pos_t[0][0], as_tuple=True))}
    assert got == expected

    # Level 0 grid centres, recomputed here to prove the indices above are the cells
    # whose centre is inside the box rather than a copy of the source's arithmetic.
    centres = (np.arange(32, dtype=np.float64) + 0.5) * STRIDES[0]
    inside = np.argwhere((centres > 113.0) & (centres < 143.0)).ravel()
    assert inside.tolist() == [14, 15, 16, 17]
    for i, j in got:
        assert 113.0 < centres[i] < 143.0 and 113.0 < centres[j] < 143.0


def test_num_positives_grows_with_box_size():
    """Same centre, bigger box -> strictly more positive cells on its level."""
    counts = [_positives((127.0 - s / 2, 127.0 - s / 2, 127.0 + s / 2, 127.0 + s / 2))[0][0]
              for s in (10.0, 18.0, 26.0, 30.0)]
    assert counts == sorted(counts) and len(set(counts)) == len(counts), counts
    assert counts[0] == 1 and counts[-1] == 16, counts


def test_loss_parts_are_finite_non_negative_and_weighted_as_documented(tiny):
    """total == 1.0 * obj + 2.0 * box (+ 0 * cls for a single-class model)."""
    criterion = TinyDetLoss(strides=tiny.strides, num_classes=SINGLE_CLASS)
    assert criterion.cls_weight == 0.0
    assert TinyDetLoss(strides=tiny.strides, num_classes=3).cls_weight == 1.0

    boxes, labels = _one_box(113.0, 113.0, 143.0, 143.0)
    preds = tiny(torch.zeros(1, 3, INPUT, INPUT))
    shapes = [(1, p.shape[2], p.shape[3]) for p in preds]
    parts = criterion(preds, *assign_targets(boxes, labels, shapes, tiny.strides, SINGLE_CLASS))

    assert parts.num_pos == 16
    for name, value in parts.as_dict().items():
        if name == "num_pos":
            assert value == 16
            continue
        assert np.isfinite(value), f"{name} is not finite: {value}"
        assert value >= 0.0, f"{name} is negative: {value}"
    assert float(parts.total.detach()) == pytest.approx(
        1.0 * float(parts.obj.detach()) + 2.0 * float(parts.box.detach()), abs=1e-5
    )
    assert float(parts.cls.detach()) == 0.0
    assert set(parts.as_dict()) == {"loss", "loss_obj", "loss_box", "loss_cls", "num_pos"}


def test_focal_objectness_term_is_near_zero_for_a_perfect_prediction(tiny):
    """Feed the targets back in: the focal term (and the box term) must vanish.

    With the objectness logits saturated at the target and the box channels set to the
    target parameterisation, every positive decodes to its own ground-truth box, so
    both the focal BCE and the GIoU/L1 terms are at their minimum.
    """
    criterion = TinyDetLoss(strides=tiny.strides, num_classes=SINGLE_CLASS)
    boxes, labels = _one_box(113.0, 113.0, 143.0, 143.0)
    shapes = [(1, 32, 32), (1, 16, 16), (1, 8, 8)]
    obj_t, box_t, cls_t, pos_t = assign_targets(boxes, labels, shapes, tiny.strides, SINGLE_CLASS)

    perfect = []
    for lvl in range(len(shapes)):
        obj_logits = torch.where(obj_t[lvl] > 0.5, torch.full_like(obj_t[lvl], 20.0),
                                 torch.full_like(obj_t[lvl], -20.0))
        perfect.append(torch.cat([box_t[lvl], obj_logits], dim=1))

    parts = criterion(perfect, obj_t, box_t, cls_t, pos_t)
    assert parts.num_pos == 16
    assert float(parts.obj.detach()) < 1e-3, float(parts.obj.detach())
    assert float(parts.box.detach()) < 1e-3, float(parts.box.detach())
    assert float(parts.total.detach()) < 1e-3, float(parts.total.detach())


def test_thirty_adam_steps_halve_the_loss_on_one_box(tiny, capped_threads):
    """30 Adam steps on a single synthetic box must cut the total loss by >= 50%."""
    criterion = TinyDetLoss(strides=tiny.strides, num_classes=SINGLE_CLASS)
    optimizer = torch.optim.Adam(tiny.parameters(), lr=0.02)
    blob = torch.zeros(1, 3, INPUT, INPUT)
    boxes, labels = _one_box(113.0, 113.0, 143.0, 143.0)

    history = []
    for _ in range(30):
        tiny.train()
        preds = tiny(blob)
        shapes = [(1, p.shape[2], p.shape[3]) for p in preds]
        parts = criterion(preds, *assign_targets(boxes, labels, shapes, tiny.strides, SINGLE_CLASS))
        assert parts.num_pos > 0
        optimizer.zero_grad()
        parts.total.backward()
        optimizer.step()
        history.append(float(parts.total.detach()))

    assert all(np.isfinite(h) for h in history)
    assert history[-1] <= 0.5 * history[0], f"loss fell only {history[0]:.3f} -> {history[-1]:.3f}"
    assert history[-1] < min(history[:3]), "the last step should be the best of the run"


def test_box_targets_invert_the_decoder_parameterisation():
    """The stored box targets are logits: sigmoid(target) * stride * BOX_SCALE = distance.

    This is the invariant that lets the GIoU term rebuild the ground-truth box from the
    target map instead of keeping a second copy of the geometry.
    """
    box = (113.0, 113.0, 143.0, 143.0)
    boxes, labels = _one_box(*box)
    _, box_t, _, pos_t = assign_targets(boxes, labels, LEVEL_SHAPES, STRIDES, SINGLE_CLASS)
    target = box_t[0].permute(0, 2, 3, 1)[pos_t[0]]
    assert target.shape[0] == 16
    distance = torch.sigmoid(target) * (STRIDES[0] * BOX_SCALE)
    assert torch.all(distance > 0)

    # Rebuild the box from the target distances exactly as the decoder would: the
    # parameterisation must round-trip back to the ground-truth box for every cell.
    idx = torch.nonzero(pos_t[0])
    cx = (idx[:, 2].to(torch.float32) + 0.5) * STRIDES[0]
    cy = (idx[:, 1].to(torch.float32) + 0.5) * STRIDES[0]
    rebuilt = torch.stack(
        [cx - distance[:, 0], cy - distance[:, 1], cx + distance[:, 2], cy + distance[:, 3]], dim=1
    )
    truth = torch.tensor([box], dtype=torch.float32).expand_as(rebuilt)
    assert torch.allclose(rebuilt, truth, atol=1e-3), (rebuilt - truth).abs().max()
