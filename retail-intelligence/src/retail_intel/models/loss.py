"""Training loss and target assignment for TinyDet.

Purpose
    Build dense per-level targets from ground-truth boxes and compute the loss. This
    is training-only code: nothing in the serving path imports this module (it
    imports torch, and ``tests/test_privacy_no_egress.py`` checks that separation).

Inputs
    ``level_preds``: the raw head tensors from :class:`TinyDet.forward`.
    ``gt_boxes``: list of ``(G_i, 4)`` tensors in *letterbox/network* pixel space.
    ``gt_labels``: list of ``(G_i,)`` long tensors.

Outputs
    ``LossParts(total, obj, box, cls, num_pos)``.

Callers
    ``models.detector_torch.TorchTrainer`` (which is driven by
    ``tasks.shelf.shelf_model`` and ``tasks.queue.queue_model``).

Verification
    ``tests/test_loss.py``: (a) a synthetic image with one box produces exactly the
    expected number of positive cells and a monotone loss decrease over 30 steps of
    Adam on a 2-box toy problem; (b) the objectness focal term is zero when the
    prediction already matches the target; (c) every GT box ends up assigned to at
    least one cell (the "no dropped box" invariant).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F

from .arch import BOX_SCALE, LEVEL_RANGES

__all__ = ["LossParts", "assign_targets", "decode_levels_torch", "TinyDetLoss"]

INF = 1e9


@dataclass
class LossParts:
    """Scalar losses plus diagnostics, all detached for logging."""

    total: torch.Tensor
    obj: torch.Tensor
    box: torch.Tensor
    cls: torch.Tensor
    num_pos: int

    def as_dict(self) -> dict:
        return {
            "loss": float(self.total.detach()),
            "loss_obj": float(self.obj.detach()),
            "loss_box": float(self.box.detach()),
            "loss_cls": float(self.cls.detach()),
            "num_pos": int(self.num_pos),
        }


def decode_levels_torch(level_preds: Sequence[torch.Tensor], strides: Sequence[int]) -> List[torch.Tensor]:
    """Torch twin of ``postprocess.decode_predictions`` for losses/metrics (no NMS).

    Kept deliberately identical in arithmetic to the numpy decoder: same
    ``sigmoid(raw) * stride * BOX_SCALE`` distances, same cell-centre convention, so
    a training-time IoU and a serving-time box cannot disagree about geometry.
    """
    out: List[torch.Tensor] = []
    for pred, stride in zip(level_preds, strides):
        b, _, h, w = pred.shape
        device, dtype = pred.device, pred.dtype
        ys = (torch.arange(h, device=device, dtype=dtype) + 0.5) * float(stride)
        xs = (torch.arange(w, device=device, dtype=dtype) + 0.5) * float(stride)
        cx = xs.view(1, 1, 1, w).expand(b, 1, h, w)
        cy = ys.view(1, 1, h, 1).expand(b, 1, h, w)
        d = torch.sigmoid(pred[:, :4]) * (float(stride) * BOX_SCALE)
        l, t, r, bo = d[:, 0:1], d[:, 1:2], d[:, 2:3], d[:, 3:4]
        out.append(torch.cat([cx - l, cy - t, cx + r, cy + bo], dim=1))
    return out


def assign_targets(
    gt_boxes: Sequence[torch.Tensor],
    gt_labels: Sequence[torch.Tensor],
    level_shapes: Sequence[Tuple[int, int, int]],
    strides: Sequence[int],
    num_classes: int,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    """FCOS-style assignment. Returns per-level ``(obj, box, cls, pos)`` target maps.

    ``level_shapes`` is a list of ``(batch, H_l, W_l)``. Targets are dense maps so
    the loss is a handful of tensor ops instead of a scatter/gather dance.

    Why dense maps: SKU-110K images carry 100-1200 boxes. Sparse (index, target)
    lists would need a per-image ragged structure and a custom collate; a dense
    ``(B, 1, H, W)`` float map is 8 x 80 x 80 = 51 KB at batch 8, which is nothing.
    """
    device = gt_boxes[0].device if len(gt_boxes) and gt_boxes[0].numel() else torch.device("cpu")
    dtype = torch.float32
    obj_t: List[torch.Tensor] = []
    box_t: List[torch.Tensor] = []
    cls_t: List[torch.Tensor] = []
    pos_t: List[torch.Tensor] = []

    for lvl, (b, h, w) in enumerate(level_shapes):
        stride = float(strides[lvl])
        lo, hi = LEVEL_RANGES[lvl]
        obj = torch.zeros((b, 1, h, w), dtype=dtype, device=device)
        box = torch.zeros((b, 4, h, w), dtype=dtype, device=device)
        cls = torch.zeros((b, num_classes, h, w), dtype=dtype, device=device)
        pos = torch.zeros((b, h, w), dtype=torch.bool, device=device)

        xs = (torch.arange(w, device=device, dtype=dtype) + 0.5) * stride
        ys = (torch.arange(h, device=device, dtype=dtype) + 0.5) * stride

        for bi in range(b):
            boxes = gt_boxes[bi]
            if boxes.numel() == 0:
                continue
            boxes = boxes.to(device=device, dtype=dtype)
            labels = gt_labels[bi].to(device=device)
            bw = (boxes[:, 2] - boxes[:, 0]).clamp(min=1e-3)
            bh = (boxes[:, 3] - boxes[:, 1]).clamp(min=1e-3)
            size = (bw * bh).sqrt()
            area = bw * bh
            # Route each box to the level whose size range contains sqrt(area).
            on_level = (size > lo) & (size <= hi)
            if not bool(on_level.any()):
                continue
            sel = on_level.nonzero(as_tuple=False).view(-1)
            bx, by1, bx2, by2 = boxes[sel, 0], boxes[sel, 1], boxes[sel, 2], boxes[sel, 3]
            ar = area[sel]
            lb = labels[sel]

            # Broadcasting: (S, 1, 1) box bounds against (1, H, W) cell centres.
            inside = (
                (xs.view(1, 1, w) > bx.view(-1, 1, 1))
                & (xs.view(1, 1, w) < bx2.view(-1, 1, 1))
                & (ys.view(1, h, 1) > by1.view(-1, 1, 1))
                & (ys.view(1, h, 1) < by2.view(-1, 1, 1))
            )
            # A box thinner than the stride can contain no cell centre at all;
            # force its nearest centre to be a positive so no GT is ever lost.
            empty = ~inside.any(dim=(1, 2))
            if bool(empty.any()):
                for k in torch.nonzero(empty, as_tuple=False).view(-1).tolist():
                    gx = float((bx[k] + bx2[k]) * 0.5)
                    gy = float((by1[k] + by2[k]) * 0.5)
                    ci = int(min(max(round(gy / stride - 0.5), 0), h - 1))
                    cj = int(min(max(round(gx / stride - 0.5), 0), w - 1))
                    inside[k, ci, cj] = True

            # Per cell keep the smallest box: standard FCOS conflict rule, and the
            # right one for shelves where a large box often spans several products.
            cost = torch.where(inside, ar.view(-1, 1, 1), torch.full((), INF, device=device, dtype=dtype))
            best = cost.argmin(dim=0)
            any_pos = cost.min(dim=0).values < INF
            pos[bi] |= any_pos
            if not bool(any_pos.any()):
                continue

            ii, jj = torch.nonzero(any_pos, as_tuple=True)
            gi = best[ii, jj]
            cx = xs[jj]
            cy = ys[ii]
            gx1, gy1, gx2, gy2 = bx[gi], by1[gi], bx2[gi], by2[gi]
            # Targets are in the *same* parameterisation the network predicts:
            # sigmoid(raw) * stride * BOX_SCALE = distance, so invert with logit.
            dist = torch.stack([cx - gx1, cy - gy1, gx2 - cx, gy2 - cy], dim=1).clamp(min=1e-3)
            norm = dist / (stride * BOX_SCALE)
            # Advanced indexing puts the channel axis first, so the (N, 4) target block is
            # transposed into the (4, N) view the index expression selects.
            box[bi][:, ii, jj] = torch.logit(norm.clamp(1e-4, 1 - 1e-4)).t()
            obj[bi, 0, ii, jj] = 1.0
            cls[bi, lb[gi], ii, jj] = 1.0

        obj_t.append(obj)
        box_t.append(box)
        cls_t.append(cls)
        pos_t.append(pos)
    return obj_t, box_t, cls_t, pos_t


class TinyDetLoss(torch.nn.Module):
    """Focal objectness + IoU/L1 box regression + optional BCE classification.

    Weights: obj 1.0, box 2.0, cls 1.0 when there is more than one class, else 0.0.
    The box term dominates on purpose: for gaps and queues the *count* and the
    *localisation* matter far more than a class label, and both tasks are
    single-class in practice.
    """

    def __init__(
        self,
        strides: Sequence[int] = (8, 16, 32),
        num_classes: int = 1,
        obj_weight: float = 1.0,
        box_weight: float = 2.0,
        cls_weight: float = 1.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ):
        super().__init__()
        self.strides = tuple(strides)
        self.num_classes = int(num_classes)
        self.obj_weight = obj_weight
        self.box_weight = box_weight
        self.cls_weight = cls_weight if num_classes > 1 else 0.0
        self.alpha = focal_alpha
        self.gamma = focal_gamma

    @staticmethod
    def _giou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Generalised IoU over ``(N, 4)`` xyxy pairs, in ``[-1, 1]``."""
        lt = torch.max(a[:, :2], b[:, :2])
        rb = torch.min(a[:, 2:], b[:, 2:])
        wh = (rb - lt).clamp(min=0)
        inter = wh[:, 0] * wh[:, 1]
        area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
        area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
        union = (area_a + area_b - inter).clamp(min=1e-6)
        iou = inter / union
        lt_c = torch.min(a[:, :2], b[:, :2])
        rb_c = torch.max(a[:, 2:], b[:, 2:])
        wh_c = (rb_c - lt_c).clamp(min=0)
        area_c = (wh_c[:, 0] * wh_c[:, 1]).clamp(min=1e-6)
        return iou - (area_c - union) / area_c

    def forward(
        self,
        level_preds: Sequence[torch.Tensor],
        obj_t: Sequence[torch.Tensor],
        box_t: Sequence[torch.Tensor],
        cls_t: Sequence[torch.Tensor],
        pos_t: Sequence[torch.Tensor],
    ) -> LossParts:
        device = level_preds[0].device
        obj_loss = torch.zeros((), device=device)
        box_loss = torch.zeros((), device=device)
        cls_loss = torch.zeros((), device=device)
        num_pos = 0

        decoded = decode_levels_torch(level_preds, self.strides)

        for lvl, pred in enumerate(level_preds):
            t_obj = obj_t[lvl]
            pos = pos_t[lvl]
            n_pos = int(pos.sum().item())
            num_pos += n_pos

            # --- objectness: focal BCE over every cell (positives and hard negatives) ---
            logits = pred[:, 4:5]
            bce = F.binary_cross_entropy_with_logits(logits, t_obj, reduction="none")
            p = torch.sigmoid(logits)
            p_t = p * t_obj + (1 - p) * (1 - t_obj)
            alpha_t = self.alpha * t_obj + (1 - self.alpha) * (1 - t_obj)
            obj_loss = obj_loss + (alpha_t * (1 - p_t) ** self.gamma * bce).sum()

            if n_pos == 0:
                continue

            # --- box regression on positives only ---
            # Two terms: a smooth-L1 on the *parameterisation* (stable early, when
            # gradients through logit are wild) and a GIoU on the decoded boxes
            # (scale-aware, which is what mAP@0.5:0.95 actually rewards).
            # Gather the positives once as (N, 5 + C): a boolean mask on (B, H, W) can
            # only index a tensor whose last three dims are those, so the channel axis
            # has to move last before masking.
            pos_pred = pred.permute(0, 2, 3, 1)[pos]
            pred_lt = pos_pred[:, 0:1]
            pred_tt = pos_pred[:, 1:2]
            pred_rt = pos_pred[:, 2:3]
            pred_bt = pos_pred[:, 3:4]
            pos_box_t = box_t[lvl].permute(0, 2, 3, 1)[pos]
            tl, tt, tr, tb = pos_box_t[:, 0:1], pos_box_t[:, 1:2], pos_box_t[:, 2:3], pos_box_t[:, 3:4]
            d = F.smooth_l1_loss(
                torch.cat([pred_lt, pred_tt, pred_rt, pred_bt]),
                torch.cat([tl, tt, tr, tb]),
                reduction="sum",
            )
            pred_boxes = decoded[lvl].permute(0, 2, 3, 1)[pos]
            stride = float(self.strides[lvl])
            # Rebuild the ground-truth boxes from the target distances: this is the
            # exact inverse of the decoder, so the GIoU term is computed against the
            # real box rather than a second, divergent copy of the geometry.
            d_target = torch.sigmoid(torch.cat([tl, tt, tr, tb], dim=1)) * (stride * BOX_SCALE)
            idx = torch.nonzero(pos)
            cx = (idx[:, 2].to(torch.float32) + 0.5) * stride
            cy = (idx[:, 1].to(torch.float32) + 0.5) * stride
            gt_boxes = torch.stack(
                [cx - d_target[:, 0], cy - d_target[:, 1], cx + d_target[:, 2], cy + d_target[:, 3]], dim=1
            )
            iou_loss = (1.0 - self._giou(pred_boxes, gt_boxes)).sum()
            box_loss = box_loss + iou_loss + d / 4.0

            if self.cls_weight > 0:
                cls_logits = pos_pred[:, 5:]
                t_cls = cls_t[lvl].permute(0, 2, 3, 1)[pos]
                cls_loss = cls_loss + F.binary_cross_entropy_with_logits(cls_logits, t_cls, reduction="sum")

        # One normalisation, at the end: the objectness term is dense (every cell)
        # and the box/class terms are per-positive, so both are divided by the same
        # number of positives to keep their relative weight input-size independent.
        norm = max(num_pos, 1)
        obj_loss = obj_loss / norm
        box_loss = box_loss / norm
        cls_loss = cls_loss / norm
        total = self.obj_weight * obj_loss + self.box_weight * box_loss + self.cls_weight * cls_loss
        return LossParts(total=total, obj=obj_loss, box=box_loss, cls=cls_loss, num_pos=num_pos)
