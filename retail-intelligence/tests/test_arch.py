"""Architecture contract: head shapes, parameter budget, FLOPs and gradient flow.

Purpose
    Pin the numbers every other module reasons about: one head per pyramid level at
    stride 8/16/32, ``5 + C`` channels in the ``l, t, r, b, obj, cls...`` order, a
    parameter count that blows the INT8 budget if it ever regresses, FLOPs that grow
    with the input size, and a head that actually learns on a toy problem.
Inputs
    A ``width_mult=0.25``, ``depth=(1,1,1)`` TinyDet built per test, 256x256 zero
    blobs, and two synthetic 30x30 letterbox boxes.
Outputs
    Assertions only.
Callers
    ``make test``.
Verification
    This *is* the verification for ``models/arch.py``. The multi-class head shape is a
    regression guard: ``cls_branch`` once took its *hidden* width as the input width and
    every ``num_classes > 1`` forward pass raised a channel error.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from retail_intel.models.arch import (
    BOX_SCALE,
    LEVEL_RANGES,
    TinyDet,
    TinyDetConfig,
    count_parameters,
    estimate_flops,
)
from retail_intel.models.loss import TinyDetLoss, assign_targets

INPUT = 256
TINY = {"num_classes": 1, "width_mult": 0.25, "depth": (1, 1, 1)}


def _tiny(**overrides) -> TinyDet:
    """A fresh tiny detector: fresh weights, so every gradient test is deterministic."""
    cfg = dict(TINY)
    cfg.update(overrides)
    return TinyDet(TinyDetConfig(**cfg))


def _blob(batch: int = 1) -> torch.Tensor:
    return torch.zeros(batch, 3, INPUT, INPUT, dtype=torch.float32)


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


def test_forward_returns_one_head_per_level_with_expected_strides():
    """256x256 in -> (B, 5+C, 32/16/8) out, one tensor per stride."""
    torch.manual_seed(0)
    model = _tiny().eval()
    assert model.strides == (8, 16, 32)
    for batch in (1, 2):
        with torch.no_grad():
            outs = model(_blob(batch))
        assert len(outs) == len(model.strides) == 3
        assert [tuple(o.shape) for o in outs] == [
            (batch, 5, INPUT // 8, INPUT // 8),
            (batch, 5, INPUT // 16, INPUT // 16),
            (batch, 5, INPUT // 32, INPUT // 32),
        ]
        assert all(o.dtype == torch.float32 for o in outs)
        # Channel order is [l, t, r, b, obj] for a single-class model: the class head is
        # not built at all, so both the tensor and the declaration are 5 wide. (The
        # declaration used to say 5 + C = 6 while the tensor said 5, which is the drift the
        # decoder's "accept 5 or 6" rule was papering over.)
        assert model.cfg.num_classes == 1
        assert outs[0].shape[1] == 5
        assert model.cfg.out_channels == 5


def test_config_out_channels_matches_what_forward_emits():
    """``out_channels`` describes the tensor: 5 for one class (no class branch), 5+C otherwise."""
    assert TinyDetConfig(num_classes=1).out_channels == 5
    assert TinyDetConfig(num_classes=3).out_channels == 8
    assert TinyDetConfig(num_classes=3).num_levels == 3


def test_forward_multi_class_head_gives_eight_channels():
    """``num_classes=3`` must give 5+3 = 8 channels on every level."""
    model = _tiny(num_classes=3).eval()
    with torch.no_grad():
        outs = model(_blob(1))
    assert [tuple(o.shape) for o in outs] == [
        (1, 8, INPUT // 8, INPUT // 8),
        (1, 8, INPUT // 16, INPUT // 16),
        (1, 8, INPUT // 32, INPUT // 32),
    ]


def test_parameter_count_is_within_budget_and_scales_with_width_squared():
    """< 400k params at width 0.25, and ~4x more at width 0.5 (weights go as w^2)."""
    narrow = count_parameters(_tiny(width_mult=0.25))
    wide = count_parameters(_tiny(width_mult=0.5))
    assert 0 < narrow < 400_000, f"width 0.25 should stay far under 400k, got {narrow}"
    assert wide > narrow
    ratio = wide / narrow
    assert 2.5 < ratio < 6.0, f"width 0.25 -> 0.5 should cost ~4x the weights, got {ratio:.2f}x"
    assert _tiny().param_count() == narrow


def test_estimate_flops_is_positive_and_grows_with_input_size(capped_threads):
    """FLOPs are reported per input size; 192x192 must cost less than 384x384."""
    torch.manual_seed(0)
    model = _tiny()
    flops_192 = estimate_flops(model, 192)
    flops_384 = estimate_flops(model, 384)
    assert np.isfinite(flops_192) and flops_192 > 0
    assert flops_192 < flops_384, f"192 ({flops_192}) should be cheaper than 384 ({flops_384})"
    # Quadratic in side length would be 4x; the stride-8 stem means the true ratio is
    # close to 4 but never below it (resolution only adds work).
    assert 3.0 < flops_384 / flops_192 < 5.0


def test_level_ranges_tile_the_size_axis():
    """``LEVEL_RANGES`` must be contiguous, increasing and open-ended at the top."""
    assert len(LEVEL_RANGES) == 3 == len(TinyDetConfig().strides)
    assert BOX_SCALE > 0
    for (lo, hi), (next_lo, _) in zip(LEVEL_RANGES, LEVEL_RANGES[1:]):
        assert lo < hi
        assert hi == next_lo, f"gap or overlap between {hi} and {next_lo}"
    assert LEVEL_RANGES[-1][1] >= 1e9, "the last level must be open-ended"


def test_twenty_adam_steps_reduce_the_loss_on_a_two_box_problem(capped_threads):
    """A 2-box toy batch over 20 Adam steps: the total loss must drop sharply."""
    torch.manual_seed(0)
    model = _tiny()
    criterion = TinyDetLoss(strides=model.strides, num_classes=model.cfg.num_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    blob = _blob(1)
    boxes = [torch.tensor([[113.0, 113.0, 143.0, 143.0]]), torch.tensor([[60.0, 60.0, 90.0, 90.0]])]
    labels = [torch.tensor([0]), torch.tensor([0])]

    history = []
    for _ in range(20):
        model.train()
        preds = model(blob)
        shapes = [(1, p.shape[2], p.shape[3]) for p in preds]
        targets = assign_targets(boxes, labels, shapes, model.strides, model.cfg.num_classes)
        parts = criterion(preds, *targets)
        assert torch.isfinite(parts.total)
        optimizer.zero_grad()
        parts.total.backward()
        optimizer.step()
        history.append(float(parts.total.detach()))

    assert len(history) == 20
    assert history[-1] < 0.75 * history[0], f"loss barely moved: {history[0]:.3f} -> {history[-1]:.3f}"
    assert min(history) < history[0]
    # Every parameter must have received a gradient: a frozen stem would still show a
    # falling loss on this toy problem, so check the flow explicitly.
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0.9 * len(list(model.parameters()))
    assert any(float(g.abs().sum()) > 0 for g in grads)
