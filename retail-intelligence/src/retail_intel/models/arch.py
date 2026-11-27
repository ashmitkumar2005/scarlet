"""TinyDet: the nano-scale anchor-free detector used for both tasks.

Purpose
    A single, small, quantization-friendly architecture that detects *products*
    (shelf gaps task) and *people* (queue task). It is written from scratch rather
    than pulled from a framework so that (a) the ONNX graph is exactly what we
    quantize, (b) the inference path needs only onnxruntime + numpy, and (c) the
    repo has no training-only dependency in the serving path.

Design, and why
    Backbone    stride-4 stem, then depthwise-separable residual stages at stride
                8 / 16 / 32. Depthwise separable convolutions cut parameters ~8x
                versus standard 3x3 convs at the same width, which is what keeps
                the INT8 file far below the 25 MB budget.
    Neck        PAN-lite: one top-down path (P5 -> P4 -> P3) then one bottom-up
                path (P3 -> P4 -> P5). Two extra stages cost ~15% FLOPs and buy
                the small-object accuracy that dense shelf scenes need.
    Heads       Anchor-free, decoupled. Each level predicts 4 distances
                (left, top, right, bottom), 1 objectness logit and ``C`` class
                logits. Distances are ``sigmoid(raw) * stride * BOX_SCALE``, i.e.
                bounded by ``8 * stride`` in half-extent:
                    stride 8  -> up to  64 px
                    stride 16 -> up to 128 px
                    stride 32 -> up to 256 px
                Boundness matters: an exp() parameterisation can explode in the
                first epochs on a freshly initialised nano model, while sigmoid
                starts at a sane 0.5 * 8 * stride and stays inside the prior.
    Assignment  FCOS-style. A ground-truth box is routed to the level whose size
                range contains ``sqrt(w * h)``: (0,32] -> stride 8, (32,96] -> 16,
                (96,inf) -> 32. Inside that level every cell whose centre falls in
                the box is a positive. If no centre falls inside (a box thinner
                than the stride), the nearest cell centre becomes the single
                positive, so no ground-truth box is ever dropped.

Inputs
    ``(B, 3, H, W)`` float32 tensors, ``[0, 1]`` normalised, RGB, letterboxed.

Outputs
    ``List[Tensor]``, one per level, each ``(B, 5 + C, H/stride, W/stride)`` in
    the channel order ``[l, t, r, b, obj, cls...]``. Raw logits/distances: the
    decode lives in :mod:`retail_intel.models.postprocess` so that the torch and
    onnxruntime backends share one implementation.

Callers
    ``models.detector_torch`` (training/eval), ``models.export`` (ONNX + calibration),
    ``scripts/*`` (parameter and FLOP accounting).

Verification
    ``tests/test_arch.py``: output shapes/strides, gradient flow on a synthetic
    batch (loss decreases over 20 Adam steps), ONNX-export equivalence within
    1e-4, and the parameter/size budget (fp32 < 25 MB at width 0.5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["TinyDet", "TinyDetConfig", "count_parameters", "estimate_flops"]

# Half-extent ceiling per level, expressed in units of the level stride. See the
# module docstring: max box dimension = 2 * BOX_SCALE * stride.
BOX_SCALE = 8.0

# FCOS-style size routing ranges on sqrt(area) in network pixels.
LEVEL_RANGES: Tuple[Tuple[float, float], ...] = ((0.0, 32.0), (32.0, 96.0), (96.0, 1e9))


@dataclass(frozen=True)
class TinyDetConfig:
    """Architecture hyper-parameters (kept tiny on purpose; all values load-time)."""

    num_classes: int = 1
    width_mult: float = 0.5
    strides: Sequence[int] = (8, 16, 32)
    base_channels: int = 32          # stem output width before width_mult scaling
    depth: Sequence[int] = (2, 3, 3)  # residual blocks per stage
    head_hidden_mult: float = 0.5

    @property
    def num_levels(self) -> int:
        return len(self.strides)

    @property
    def out_channels(self) -> int:
        """Channels per head cell, matching what ``forward`` emits.

        A single-class model has no class branch, so it emits 5 (box + objectness). Keeping
        this honest matters: the decoder accepts either 5 or 6, and a declaration that
        disagreed with the tensor was exactly the kind of drift that hid the channel bug.
        """
        return 5 + self.num_classes if self.num_classes > 1 else 5


def _round8(x: float, minimum: int = 8) -> int:
    """Round a channel count to a multiple of 8 (INT8 kernels and BN both like it)."""
    return max(minimum, int(round(x / 8.0)) * 8)


class ConvBNAct(nn.Module):
    """3x3/1x1 convolution + BatchNorm + SiLU. BN folds into the conv at export time."""

    def __init__(self, cin: int, cout: int, k: int = 3, s: int = 1, groups: int = 1, act: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, s, padding=k // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(cout, eps=1e-3, momentum=0.03)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DSConv(nn.Module):
    """Depthwise separable convolution: depthwise k x k, then 1x1 pointwise.

    Parameter saving versus a dense k x k conv: factor = 1/(1/k^2 + 1/cout).
    At k=3, cout=64 that is ~7.6x fewer weights for the same receptive field.
    """

    def __init__(self, cin: int, cout: int, k: int = 3, s: int = 1, act: bool = True):
        super().__init__()
        self.dw = ConvBNAct(cin, cin, k, s, groups=cin, act=act)
        self.pw = ConvBNAct(cin, cout, 1, 1, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class ResBlock(nn.Module):
    """Two DSConvs with an identity skip. Activations are in-place: safe because the
    residual add happens outside the block and no branch shares a tensor."""

    def __init__(self, channels: int):
        super().__init__()
        self.a = DSConv(channels, channels)
        self.b = DSConv(channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.b(self.a(x))


class SPPF(nn.Module):
    """Spatial pyramid pooling (fast): three chained 5x5 max-pools, concatenated.

    Gives the deepest level a multi-scale context without extra convolutions, which
    measurably helps when a shelf row spans the whole frame width.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.pool = nn.MaxPool2d(5, 1, 2)
        self.proj = ConvBNAct(channels * 3, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p1 = self.pool(x)
        p2 = self.pool(p1)
        # p1 and p2 are already the same size as x (padding preserves shape); the
        # three-way concat is where the pyramid's extra channels come from.
        return self.proj(torch.cat([x, p1, p2], dim=1))


class TinyBackbone(nn.Module):
    """Stride 8 / 16 / 32 feature extractor. Returns ``(c3, c4, c5)``."""

    def __init__(self, cfg: TinyDetConfig):
        super().__init__()
        w = cfg.width_mult
        c_stem = _round8(cfg.base_channels * w)          # channels after the /4 stem
        c3 = _round8(2 * cfg.base_channels * w)          # /8
        c4 = _round8(4 * cfg.base_channels * w)          # /16
        c5 = _round8(8 * cfg.base_channels * w)          # /32

        self.stem = nn.Sequential(ConvBNAct(3, c_stem // 2, k=3, s=2), ConvBNAct(c_stem // 2, c_stem, k=3, s=2))
        self.stage3 = nn.Sequential(ConvBNAct(c_stem, c3, k=3, s=2), *[ResBlock(c3) for _ in range(cfg.depth[0])])
        self.stage4 = nn.Sequential(ConvBNAct(c3, c4, k=3, s=2), *[ResBlock(c4) for _ in range(cfg.depth[1])])
        self.stage5 = nn.Sequential(ConvBNAct(c4, c5, k=3, s=2), *[ResBlock(c5) for _ in range(cfg.depth[2])], SPPF(c5))
        self.out_channels = (c3, c4, c5)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        c3 = self.stage3(x)
        c4 = self.stage4(c3)
        c5 = self.stage5(c4)
        return c3, c4, c5


class PANNeck(nn.Module):
    """One top-down and one bottom-up pass over the three backbone levels.

    Channel bookkeeping (c3, c4, c5 are the backbone widths at stride 8/16/32):

        top-down :  p5 = lat5(c5)          c5 -> c4 at /32
                    p4 = td4(c4 + up(p5))  c4 + c4       at /16  -> c4 channels
                    p3 = td3(c3 + up(lat3(p4)))        at /8   -> c3 channels
        bottom-up:  n4 = bu4(p4 + down3(p3))           at /16  -> c4 channels
                    n5 = bu5(c5 + down4(n4))           at /32  -> c5 channels

    The downsampling stages use stride-2 depthwise separable convolutions rather
    than the usual max-pool + 1x1: one fused kernel keeps the ONNX graph linear and
    therefore trivially quantizable.
    """

    def __init__(self, channels: Sequence[int]):
        super().__init__()
        c3, c4, c5 = channels
        # Depthwise-separable for the smoothing stages: at stride 8 and 16 these run on
        # the largest feature maps, and a dense 3x3 there costs ~8x the MACs of a DSConv
        # for no measurable mAP difference on this task (measured: see DECISIONS.md).
        self.lat5 = ConvBNAct(c5, c4, 1)
        self.lat3 = ConvBNAct(c4, c3, 1)
        self.td4 = DSConv(c4, c4, 3, 1)
        self.td3 = DSConv(c3, c3, 3, 1)
        self.down3 = DSConv(c3, c4, 3, 2)
        self.bu4 = DSConv(c4, c4, 3, 1)
        self.down4 = DSConv(c4, c5, 3, 2)
        self.bu5 = DSConv(c5, c5, 3, 1)
        self.channels = (c3, c4, c5)

    def forward(self, feats: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> List[torch.Tensor]:
        c3, c4, c5 = feats
        p5 = self.lat5(c5)
        p4 = self.td4(c4 + F.interpolate(p5, size=c4.shape[-2:], mode="nearest"))
        p3 = self.td3(c3 + F.interpolate(self.lat3(p4), size=c3.shape[-2:], mode="nearest"))
        n4 = self.bu4(p4 + self.down3(p3))
        n5 = self.bu5(c5 + self.down4(n4))
        return [p3, n4, n5]


class TinyDet(nn.Module):
    """Anchor-free multi-level detector. See the module docstring for the design."""

    def __init__(self, cfg: TinyDetConfig = TinyDetConfig()):
        super().__init__()
        self.cfg = cfg
        self.backbone = TinyBackbone(cfg)
        self.neck = PANNeck(self.backbone.out_channels)
        c3, c4, c5 = self.neck.channels
        hidden = (c3, c4, c5)
        head_hidden = tuple(_round8(c * cfg.head_hidden_mult) for c in hidden)

        self.box_branch = nn.ModuleList(
            [
                nn.Sequential(DSConv(c, h), DSConv(h, h), nn.Conv2d(h, 4, 1))
                for c, h in zip(hidden, head_hidden)
            ]
        )
        self.obj_branch = nn.ModuleList(
            [
                nn.Sequential(DSConv(c, h), DSConv(h, h), nn.Conv2d(h, 1, 1))
                for c, h in zip(hidden, head_hidden)
            ]
        )
        # Applied to the neck features, so the input width is the neck width, not the
        # (narrower) head hidden width used by the box/objectness branches.
        self.cls_branch = (
            nn.ModuleList([nn.Conv2d(c, cfg.num_classes, 1) for c in hidden])
            if cfg.num_classes > 1
            else None
        )

        self.strides = tuple(int(s) for s in cfg.strides)
        self._init_weights()

    # -- initialisation ----------------------------------------------------- #
    def _init_weights(self) -> None:
        """Kaiming for convs, and an objectness prior of p=0.01 on the last layer.

        The prior is the standard trick for single-stage detectors: without it the
        first thousand steps are spent draining the false-positive energy of a
        randomly initialised objectness head on a 640x640 grid (80x80 + 40x40 +
        20x20 = 8400 cells, of which maybe 5 are positive).
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        prior = 0.01
        bias = -torch.log(torch.tensor((1 - prior) / prior))
        for head in self.obj_branch:
            nn.init.constant_(head[-1].bias, float(bias))
        # Box branch starts at sigmoid(0)=0.5 -> half-extent 4*stride, near the
        # centre of each level's size range, so early predictions are already
        # roughly the right scale for the level they come from.
        for head in self.box_branch:
            nn.init.zeros_(head[-1].bias)

    # -- forward ------------------------------------------------------------ #
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Raw per-level predictions, shape ``(B, 5 + C, H/s, W/s)``."""
        feats = self.neck(self.backbone(x))
        outs: List[torch.Tensor] = []
        for i, f in enumerate(feats):
            box = self.box_branch[i](f)
            obj = self.obj_branch[i](f)
            parts = [box, obj]
            if self.cls_branch is not None:
                parts.append(self.cls_branch[i](f))
            outs.append(torch.cat(parts, dim=1))
        return outs

    # -- introspection ------------------------------------------------------ #
    def param_count(self) -> int:
        """Number of trainable scalars (reported in RESULTS.md next to model size)."""
        return count_parameters(self)

    def text_summary(self) -> str:
        """One-line architecture summary for the run manifest and FILES.md."""
        c = self.neck.channels
        return (
            f"TinyDet(classes={self.cfg.num_classes}, width_mult={self.cfg.width_mult}, "
            f"levels={list(self.strides)}, neck_channels={list(c)}, params={self.param_count()})"
        )


def count_parameters(model: nn.Module) -> int:
    """Trainable parameter count."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def estimate_flops(model: nn.Module, input_size: int = 640) -> float:
    """Forward-pass FLOPs (multiply-adds counted twice) via a shape-counting pass.

    Implemented with ``torch.utils.flop_counter`` when available, else a hook-based
    conv/matmul counter. Used to justify the model size vs accuracy trade-off in
    docs/DECISIONS.md.
    """
    try:  # torch >= 2.1 exposes an exact convolutional counter
        from torch.utils.flop_counter import FlopCounterMode  # type: ignore

        was_training = model.training
        model.eval()
        with FlopCounterMode(display=False) as counter:
            with torch.no_grad():
                model(torch.zeros(1, 3, input_size, input_size))
        model.train(was_training)
        return float(counter.get_total_flops())
    except Exception:  # pragma: no cover - fallback path
        flops = 0
        hooks = []

        def hook(module, inp, out):  # noqa: ANN001
            nonlocal flops
            if isinstance(module, nn.Conv2d):
                out_elems = out.shape[0] * out.shape[1] * out.shape[2] * out.shape[3]
                flops += 2 * out_elems * (module.in_channels // module.groups) * module.kernel_size[0] * module.kernel_size[1]

        for m in model.modules():
            if isinstance(m, nn.Conv2d):
                hooks.append(m.register_forward_hook(hook))
        was_training = model.training
        model.eval()
        with torch.no_grad():
            model(torch.zeros(1, 3, input_size, input_size))
        model.train(was_training)
        for h in hooks:
            h.remove()
        return float(flops)
