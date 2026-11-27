"""Shelf task: training loop wiring, validation hook and evaluation.

Purpose
    Pull the three shelf pieces together — the (gap-reduced) SKU-110K dataset, the
    TinyDet trainer, and the geometric gap detector — into the two operations the
    course assesses: train the product detector, then measure product mAP and gap mAP.

Inputs
    ``Config`` (paths, ShelfCfg training knobs, model spec) and the processed splits
    ``data/processed/sku110k/`` (original labels) and ``data/processed/sku110k_gap/``
    (held-out labels + erased pixels + gap boxes) produced by the prep scripts.

Outputs
    ``artifacts/shelf/tinydet_shelf_best.pt`` (+ ``_last.pt``, ``_history.json``) and an
    evaluation dict with ``map50`` / ``map50_95`` for products and for gaps, per-split,
    with the command that produced it.

Callers
    ``cli.py train --task shelf``, ``cli.py eval --task shelf``, ``tests`` (toy mode).

Verification
    ``docs/RESULTS.md`` records the mAP numbers and the exact command per row;
    ``tests/test_shelf_model.py`` runs 1 epoch on a 4-image synthetic split to prove
    the wiring (dataset -> trainer -> checkpoint -> eval) is complete.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

from ...config import Config
from ...logging_setup import get_logger
from ...metrics import evaluate_map
from ...models import registry
from ...models.detector_torch import TorchDetector, TorchTrainer, TrainConfig, build_model, detection_collate
from ...models.postprocess import class_wise_nms, decode_predictions
from .gap_detect import detect_gaps
from .sku110k_dataset import Sku110kDataset, load_coco, load_image_cached

log = get_logger("shelf.model")

__all__ = ["train_shelf", "evaluate_products", "evaluate_gaps", "ShelfSplitPaths"]


class ShelfSplitPaths:
    """Resolves the on-disk split directories without the caller knowing the layout."""

    def __init__(self, cfg: Config):
        root = Path(cfg.paths.processed_dir)
        self.coco = root / "sku110k"
        self.gap = root / "sku110k_gap"

    def train_coco(self) -> Path:
        """Training annotations: erased pixels, reduced product labels."""
        return self.gap / "train" / "annotations_train.json"

    def val_coco(self) -> Path:
        return self.gap / "val" / "annotations_val.json"

    def test_coco(self) -> Path:
        return self.coco / "test" / "annotations_test.json"

    def gap_test_coco(self) -> Path:
        return self.gap / "test" / "gap_annotations_test.json"

    def gap_val_coco(self) -> Path:
        return self.gap / "val" / "gap_annotations_val.json"

    def images_dir(self, which: str) -> Path:
        return self.gap / which / "images" if which in ("train", "val") else self.coco / which / "images"

    def require(self, *paths: Path) -> None:
        for p in paths:
            if not p.exists():
                raise FileNotFoundError(
                    f"missing processed split {p} — run `make data && make data-gap` first"
                )


def _loader(dataset, batch_size: int, shuffle: bool, num_workers: int):
    from torch.utils.data import DataLoader

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=detection_collate,
        drop_last=False,
        persistent_workers=False,
    )


def _val_map(model, paths: ShelfSplitPaths, cfg: Config, max_images: int = 48) -> Dict[str, float]:
    """Validation hook: product mAP@0.5 on a fixed subset of the held-out val split.

    A fixed subset (uniform stride, no shuffle) is used so the metric is comparable
    across epochs; 48 images is enough for the ranking of checkpoints and costs a few
    seconds on CPU.
    """
    ds = Sku110kDataset(
        str(paths.val_coco()),
        input_size=cfg.shelf.train_size,
        augment=False,
        max_images=max_images,
        seed=cfg.project.seed,
        cache_dir=str(Path(cfg.paths.processed_dir) / "sku110k_gap" / "_cache768"),
    )
    loader = _loader(ds, batch_size=2, shuffle=False, num_workers=0)
    import torch

    model.eval()
    preds: List[Dict[str, np.ndarray]] = []
    with torch.no_grad():
        for images, boxes, labels in loader:
            raw = [p.detach().numpy() for p in model(images)]
            for i in range(images.shape[0]):
                det = decode_predictions([r[i : i + 1] for r in raw], strides=model.strides, score_thresh=0.05,
                                         num_classes=model.cfg.num_classes)
                det = class_wise_nms(det, iou_thresh=0.60, max_dets=400)
                preds.append(
                    {
                        "boxes": det.boxes,
                        "scores": det.scores,
                        "classes": det.classes,
                        "gt_boxes": boxes[i].numpy().reshape(-1, 4),
                        "gt_labels": labels[i].numpy().reshape(-1),
                    }
                )
    model.train()
    res = evaluate_map(preds, num_classes=model.cfg.num_classes)
    return {"map50": res["map50"], "map50_95": res["map50_95"], "n_val_images": res["n_images"]}


def train_shelf(
    cfg: Config,
    epochs: Optional[int] = None,
    max_images: Optional[int] = None,
    out_dir: Optional[str] = None,
    num_workers: Optional[int] = None,
    smoke: bool = False,
) -> Dict[str, Any]:
    """Train the shelf product detector and write a self-describing checkpoint.

    ``smoke=True`` trains for one epoch on 8 images with 2 workers — the configuration
    the test-suite uses to prove the wiring without spending an hour on CPU.
    """
    paths = ShelfSplitPaths(cfg)
    paths.require(paths.train_coco())
    tcfg = cfg.model.shelf
    epochs = int(epochs if epochs is not None else (1 if smoke else cfg.shelf.epochs))
    max_images = int(max_images if max_images is not None else (8 if smoke else cfg.shelf.max_train_images))
    out_dir = str(Path(out_dir)) if out_dir else str(cfg.path(tcfg.ckpt).parent)
    workers = int(num_workers if num_workers is not None else (0 if smoke else cfg.shelf.num_workers))

    ds = Sku110kDataset(
        str(paths.train_coco()),
        input_size=cfg.shelf.train_size,
        augment=cfg.shelf.augment and not smoke,
        max_images=max_images,
        seed=cfg.project.seed,
        cache_dir=str(Path(cfg.paths.processed_dir) / "sku110k_gap" / "_cache768"),
    )
    loader = _loader(ds, batch_size=2 if smoke else cfg.shelf.batch_size, shuffle=True, num_workers=workers)
    model = build_model(num_classes=len(tcfg.classes), width_mult=tcfg.width_mult)
    trainer = TorchTrainer(
        model=model,
        train_loader=loader,
        val_loader=None,
        cfg=TrainConfig(
            epochs=epochs,
            batch_size=cfg.shelf.batch_size,
            lr=cfg.shelf.lr,
            weight_decay=cfg.shelf.weight_decay,
            warmup_epochs=min(cfg.shelf.warmup_epochs, max(1, epochs // 4)),
            num_workers=workers,
            label="tinydet_shelf",
            out_dir=out_dir,
            seed=cfg.project.seed,
            max_steps_per_epoch=4 if smoke else 0,
            log_every=20,
        ),
        val_fn=None if smoke else (lambda m: _val_map(m, paths, cfg)),
        meta={
            "task": "shelf",
            "classes": list(tcfg.classes),
            "train_coco": str(paths.train_coco()),
            "input_size": cfg.shelf.train_size,
            "dataset_images": len(ds),
        },
    )
    history = trainer.fit()
    # The trainer keeps best/last next to its history; the config names the canonical
    # artifact, so copy the best checkpoint to it (copy, not move: the run directory
    # stays a complete record of the run).
    best = Path(out_dir) / "tinydet_shelf_best.pt"
    if best.exists():
        import shutil

        canonical = cfg.path(tcfg.ckpt)
        canonical.parent.mkdir(parents=True, exist_ok=True)
        if best.resolve() != canonical.resolve():
            shutil.copy2(best, canonical)
    result = {
        "task": "shelf",
        "best_metric": history.best_metric,
        "best_epoch": history.best_epoch,
        "ckpt": str(cfg.path(tcfg.ckpt)),
        "epochs": epochs,
        "train_images": len(ds),
        "history": str(Path(out_dir) / "tinydet_shelf_history.json"),
    }
    (Path(out_dir) / "shelf_train_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #


def _iter_coco_images(
    images_dir: Path,
    images: Sequence[Dict[str, Any]],
    limit: Optional[int] = None,
    cache_dir: Optional[Path] = None,
):
    """Yield ``(entry, BGR image)`` pairs, through the same resize cache training uses.

    Evaluation reads every test image once, so the cache saves ~0.15 s per image on
    SKU-110K's 8 MP originals without changing a single prediction: the detector
    letterboxes to 640 px anyway, and 768 px is above that.
    """
    n = 0
    for entry in images:
        if limit is not None and n >= limit:
            return
        path = images_dir / str(entry["file_name"])
        img = load_image_cached(path, cache_dir)
        if img is None:
            continue
        n += 1
        # The COCO annotations are in ORIGINAL pixel coordinates while the cached copy is
        # smaller, so every consumer must scale predictions back before comparing. Yielding
        # the scale here (instead of letting a caller forget it) is what keeps gap mAP from
        # silently reading 0 because the two box sets live in different resolutions.
        ow = float(entry.get("width") or img.shape[1])
        oh = float(entry.get("height") or img.shape[0])
        yield entry, img, (img.shape[1] / ow, img.shape[0] / oh)


def evaluate_products(
    cfg: Config,
    detector,
    split: str = "test",
    limit: Optional[int] = None,
    score_thresh: float = 0.05,
) -> Dict[str, Any]:
    """Product-detection mAP on a split with FULL product labels (the original images).

    This is the number that says how well the on-device detector performs as a product
    detector, independent of the gap trick. Predictions are made at a low score
    threshold because mAP integrates the whole precision-recall curve; the serving
    threshold is a separate decision (``infer.score_thresh``).
    """
    root = Path(cfg.paths.processed_dir) / "sku110k" / split
    coco = load_coco(str(root / f"annotations_{split}.json"))
    by_image: Dict[int, List[Dict[str, Any]]] = {}
    for ann in coco["annotations"]:
        by_image.setdefault(int(ann["image_id"]), []).append(ann)

    preds: List[Dict[str, np.ndarray]] = []
    t0 = time.time()
    image_cache = Path(cfg.paths.processed_dir) / "sku110k" / "_cache768"
    for entry, img, (sx, sy) in _iter_coco_images(root / "images", coco["images"], limit, image_cache):
        det, _ = detector.infer_frame(img)
        if (sx, sy) != (1.0, 1.0):
            det.boxes[:, [0, 2]] /= sx
            det.boxes[:, [1, 3]] /= sy
        det = class_wise_nms(det, iou_thresh=0.60, max_dets=400)
        anns = by_image.get(int(entry["id"]), [])
        xywh = np.array([a["bbox"] for a in anns], dtype=np.float32).reshape(-1, 4)
        gt = np.stack([xywh[:, 0], xywh[:, 1], xywh[:, 0] + xywh[:, 2], xywh[:, 1] + xywh[:, 3]], axis=1) if len(anns) else np.zeros((0, 4), np.float32)
        preds.append(
            {
                "boxes": det.boxes,
                "scores": det.scores,
                "classes": det.classes,
                "gt_boxes": gt,
                "gt_labels": np.zeros((gt.shape[0],), np.int64),
            }
        )
    res = evaluate_map(preds, num_classes=1)
    res.update({"split": split, "sec": round(time.time() - t0, 1), "detector": detector.info()})
    log.info("product mAP", extra={"stage": "eval", **{k: res[k] for k in ("map50", "map50_95", "n_images")}})
    return res


def evaluate_gaps(
    cfg: Config,
    detector,
    split: str = "test",
    limit: Optional[int] = None,
    gap_score_thresh: float = 0.0,
) -> Dict[str, Any]:
    """Gap mAP on the synthesised gap split: detector -> rows -> occupancy -> gaps -> mAP.

    The ground truth is the set of union boxes the hold-out created (each is a real
    contiguous empty slot in the erased image). Predictions below
    ``gap_score_thresh`` are dropped before the metric; the default keeps everything
    because the gap scorer is a heuristic ranking, and mAP is designed to consume it.
    """
    root = Path(cfg.paths.processed_dir) / "sku110k_gap" / split
    coco = load_coco(str(root / f"gap_annotations_{split}.json"))
    by_image: Dict[int, List[Dict[str, Any]]] = {}
    for ann in coco["annotations"]:
        by_image.setdefault(int(ann["image_id"]), []).append(ann)

    preds: List[Dict[str, np.ndarray]] = []
    n_gap_pred = 0
    t0 = time.time()
    gap_cache = Path(cfg.paths.processed_dir) / "sku110k_gap" / "_cache768"
    for entry, img, (sx, sy) in _iter_coco_images(root / "images", coco["images"], limit, gap_cache):
        det, _ = detector.infer_frame(img)
        # Gap detection runs in the resolution the detector actually saw (its thresholds are
        # in pixels), then the resulting gap boxes are mapped back to annotation space.
        gaps = detect_gaps(det.boxes, det.scores, img.shape[1], img.shape[0], cfg.shelf)
        if (sx, sy) != (1.0, 1.0):
            from dataclasses import replace as _replace

            gaps = [
                _replace(g, x1=g.x1 / sx, x2=g.x2 / sx, y1=g.y1 / sy, y2=g.y2 / sy,
                         width=g.width / sx, local_median_width=g.local_median_width / sx)
                for g in gaps
            ]
        gaps = [g for g in gaps if g.score >= gap_score_thresh]
        n_gap_pred += len(gaps)
        anns = by_image.get(int(entry["id"]), [])
        xywh = np.array([a["bbox"] for a in anns], dtype=np.float32).reshape(-1, 4)
        gt = np.stack([xywh[:, 0], xywh[:, 1], xywh[:, 0] + xywh[:, 2], xywh[:, 1] + xywh[:, 3]], axis=1) if len(anns) else np.zeros((0, 4), np.float32)
        gb = np.array([g.box for g in gaps], dtype=np.float32) if gaps else np.zeros((0, 4), np.float32)
        gs = np.array([g.score for g in gaps], dtype=np.float32) if gaps else np.zeros((0,), np.float32)
        preds.append(
            {
                "boxes": gb,
                "scores": gs,
                "classes": np.zeros((gb.shape[0],), np.int64),
                "gt_boxes": gt,
                "gt_labels": np.zeros((gt.shape[0],), np.int64),
            }
        )
    res = evaluate_map(preds, num_classes=1)
    res.update(
        {
            "split": split,
            "sec": round(time.time() - t0, 1),
            "mean_predicted_gaps": round(n_gap_pred / max(len(preds), 1), 2),
            "detector": detector.info(),
        }
    )
    log.info("gap mAP", extra={"stage": "eval", **{k: res[k] for k in ("map50", "map50_95", "n_images")}})
    return res


def evaluate_shelf(cfg: Config, split: str = "test", limit: Optional[int] = None, backend: str = "auto",
                   precision: Optional[str] = None, weights: Optional[str] = None) -> Dict[str, Any]:
    """Both shelf numbers in one call: product mAP and gap mAP, on the same detector."""
    detector = registry.build_detector("shelf", cfg, backend=backend, precision=precision, weights=weights)
    try:
        products = evaluate_products(cfg, detector, split=split, limit=limit)
        gaps = evaluate_gaps(cfg, detector, split=split, limit=limit)
    finally:
        detector.close()
    return {
        "task": "shelf",
        "split": split,
        "precision": precision or cfg.infer.precision,
        "products": products,
        "gaps": gaps,
        "command": f"python -m retail_intel.cli eval --task shelf --config configs/device_{cfg.project.device_profile}.yaml --split {split}",
    }