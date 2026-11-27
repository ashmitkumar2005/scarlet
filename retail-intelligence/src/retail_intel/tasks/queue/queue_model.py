"""Queue task: person-detector training and queue-count MAE/RMSE evaluation.

Purpose
    Wire the MOT17 person data, the TinyDet trainer and the ROI/tracker/counter chain
    into the two operations the assessment asks for: train the person detector, then
    measure queue-count error on a held-out clip set with real ground-truth counts.

Inputs
    ``data/processed/mot17/det_train.json`` / ``det_val.json`` (person-box indices
    built by ``scripts/make_queue_labels.py``) and the clip descriptions in
    ``data/processed/queue_clips/*.json``.

Outputs
    ``artifacts/queue/tinydet_queue.pt`` and an evaluation dict with per-clip and
    pooled ``mae`` / ``rmse`` / ``bias``, plus a comparison against the no-tracking
    baseline so the value of the tracker is visible.

Callers
    ``cli.py train --task queue``, ``cli.py eval --task queue``, ``tests`` (smoke mode).

Verification
    docs/RESULTS.md records MAE/RMSE per clip with the reproducing command;
    ``tests/test_queue_model.py`` runs the whole chain on a 4-frame synthetic clip
    with a stub detector and checks the reported numbers equal the hand-computed ones.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

from ...config import Config
from ...logging_setup import get_logger
from ...metrics import count_errors, evaluate_map
from ...models import registry
from ...models.detector_torch import TorchTrainer, TrainConfig, build_model, detection_collate
from ...models.postprocess import class_wise_nms, decode_predictions
from .counter import QueueCounter
from .crowd_dataset import ClipEvalSet, PersonFramesDataset, load_clip, load_person_index
from .roi import ROI

log = get_logger("queue.model")

__all__ = ["train_queue", "evaluate_clip", "evaluate_queue", "QueuePaths"]


class QueuePaths:
    """Resolves the person-detector indices and the held-out clip directory."""

    def __init__(self, cfg: Config):
        root = Path(cfg.paths.processed_dir)
        self.mot = root / "mot17"
        self.clips = root / "queue_clips"

    def train_index(self) -> Path:
        return self.mot / "det_train.json"

    def val_index(self) -> Path:
        return self.mot / "det_val.json"

    def clip_files(self) -> List[Path]:
        """Clip descriptions only.

        The directory also holds ``summary.json`` and one ``<clip>_roi.json`` per clip (the
        ROI editor's output). Globbing ``*.json`` used to feed those into ``load_clip`` and
        fail with a confusing ``KeyError: 'frames'``, so the filter is explicit here.
        """
        return sorted(
            p for p in self.clips.glob("*.json")
            if p.name != "summary.json" and not p.stem.endswith("_roi")
        )

    def require(self, *paths: Path) -> None:
        for p in paths:
            if not p.exists():
                raise FileNotFoundError(f"missing {p} — run `make data && make data-queue` first")


def _loader(ds, batch_size: int, shuffle: bool, num_workers: int):
    from torch.utils.data import DataLoader

    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        collate_fn=detection_collate, drop_last=False, persistent_workers=False,
    )


def _val_map(model, index_path: Path, input_size: int, max_images: int = 64) -> Dict[str, float]:
    """Person-detection mAP@0.5 on held-out frames (checkpoint selection hook)."""
    import torch

    items = load_person_index(index_path)[:max_images]
    ds = PersonFramesDataset(items, input_size=input_size, augment=False)
    loader = _loader(ds, batch_size=2, shuffle=False, num_workers=0)
    model.eval()
    preds: List[Dict[str, np.ndarray]] = []
    with torch.no_grad():
        for images, boxes, labels in loader:
            raw = [p.detach().numpy() for p in model(images)]
            for i in range(images.shape[0]):
                det = decode_predictions([r[i : i + 1] for r in raw], strides=model.strides,
                                         score_thresh=0.05, num_classes=model.cfg.num_classes)
                det = class_wise_nms(det, iou_thresh=0.60, max_dets=300)
                preds.append(
                    {
                        "boxes": det.boxes, "scores": det.scores, "classes": det.classes,
                        "gt_boxes": boxes[i].numpy().reshape(-1, 4),
                        "gt_labels": labels[i].numpy().reshape(-1),
                    }
                )
    model.train()
    res = evaluate_map(preds, num_classes=model.cfg.num_classes)
    return {"map50": res["map50"], "map50_95": res["map50_95"], "n_val_images": res["n_images"]}


def train_queue(
    cfg: Config,
    epochs: Optional[int] = None,
    max_images: Optional[int] = None,
    out_dir: Optional[str] = None,
    num_workers: Optional[int] = None,
    smoke: bool = False,
) -> Dict[str, Any]:
    """Train the person detector on MOT17 train-sequence frames."""
    paths = QueuePaths(cfg)
    paths.require(paths.train_index())
    tcfg = cfg.model.queue
    epochs = int(epochs if epochs is not None else (1 if smoke else cfg.queue.epochs))
    max_images = int(max_images if max_images is not None else (8 if smoke else cfg.queue.max_train_images))
    out_dir = str(Path(out_dir)) if out_dir else str(cfg.path(tcfg.ckpt).parent)
    workers = int(num_workers if num_workers is not None else (0 if smoke else cfg.queue.num_workers))

    items = load_person_index(paths.train_index())[:max_images]
    ds = PersonFramesDataset(items, input_size=cfg.queue.train_size, augment=cfg.queue.augment and not smoke,
                             seed=cfg.project.seed)
    loader = _loader(ds, batch_size=2 if smoke else cfg.queue.batch_size, shuffle=True, num_workers=workers)
    model = build_model(num_classes=len(tcfg.classes), width_mult=tcfg.width_mult)
    trainer = TorchTrainer(
        model=model,
        train_loader=loader,
        val_loader=None,
        cfg=TrainConfig(
            epochs=epochs,
            batch_size=cfg.queue.batch_size,
            lr=cfg.queue.lr,
            weight_decay=cfg.queue.weight_decay,
            warmup_epochs=min(cfg.queue.warmup_epochs, max(1, epochs // 4)),
            num_workers=workers,
            label="tinydet_queue",
            out_dir=out_dir,
            seed=cfg.project.seed,
            max_steps_per_epoch=4 if smoke else 0,
            log_every=20,
        ),
        val_fn=None if smoke else (lambda m: _val_map(m, paths.val_index(), cfg.queue.train_size)),
        meta={"task": "queue", "classes": list(tcfg.classes), "train_index": str(paths.train_index()),
              "input_size": cfg.queue.train_size, "dataset_frames": len(ds)},
    )
    history = trainer.fit()
    best = Path(out_dir) / "tinydet_queue_best.pt"
    if best.exists():
        import shutil

        canonical = cfg.path(tcfg.ckpt)
        canonical.parent.mkdir(parents=True, exist_ok=True)
        if best.resolve() != canonical.resolve():
            shutil.copy2(best, canonical)
    result = {
        "task": "queue",
        "best_metric": history.best_metric,
        "best_epoch": history.best_epoch,
        "ckpt": str(cfg.path(tcfg.ckpt)),
        "epochs": epochs,
        "train_frames": len(ds),
        "history": str(Path(out_dir) / "tinydet_queue_history.json"),
    }
    (Path(out_dir) / "queue_train_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #


def evaluate_clip(
    cfg: Config,
    detector,
    clip: ClipEvalSet,
    limit: Optional[int] = None,
    smooth: Optional[bool] = None,
) -> Dict[str, Any]:
    """Run the queue pipeline over one clip and compare with the ground-truth counts.

    Two predictors are measured on the same frames:

    * ``tracked`` — tracker + ROI + median smoothing (what the product ships).
    * ``detector`` — raw ROI-filtered detection count, no tracking, no smoothing. This
      is the baseline that shows whether the tracker earns its complexity, and it is
      reported in RESULTS.md rather than hidden.
    """
    roi = ROI.from_config(clip.roi_polygon, anchor=cfg.queue.anchor)
    counter = QueueCounter(cfg.queue, roi)
    w, h = clip.frame_size
    gt: List[int] = []
    pred_tracked: List[int] = []
    pred_detector: List[int] = []
    n_frames = 0
    t0 = time.time()

    for i, frame_path in enumerate(clip.frames):
        if limit is not None and n_frames >= limit:
            break
        img = cv2.imread(frame_path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        hh, ww = img.shape[:2]
        det, _ = detector.infer_frame(img)
        state = counter.update(det.boxes, det.scores, frame_id=i, frame_w=ww, frame_h=hh,
                               ts=i / max(clip.fps, 1.0))
        gt.append(int(clip.gt_counts[i]) if i < len(clip.gt_counts) else 0)
        pred_tracked.append(int(state.count))
        pred_detector.append(int(state.count_raw))
        n_frames += 1

    tracked = count_errors(gt, pred_tracked)
    raw = count_errors(gt, pred_detector)
    res = {
        "clip": clip.name,
        "n_frames": n_frames,
        "fps_of_clip": clip.fps,
        "tracked": tracked,
        "detector_only": raw,
        "mae": tracked["mae"],
        "rmse": tracked["rmse"],
        "sec": round(time.time() - t0, 1),
        "label_provenance": "MOT17 human annotations (per-frame boxes), counted inside the clip ROI",
    }
    log.info(
        f"queue clip {clip.name}",
        extra={"stage": "eval", "clip": clip.name, "frames": n_frames, "mae": tracked["mae"], "rmse": tracked["rmse"]},
    )
    return res


def evaluate_queue(
    cfg: Config,
    limit: Optional[int] = None,
    backend: str = "auto",
    precision: Optional[str] = None,
    weights: Optional[str] = None,
    clip_limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate every held-out clip and pool the per-frame errors into one MAE/RMSE.

    Pooling (rather than averaging per-clip MAEs) is the right aggregate: it weights
    each frame equally across the clip set, which is what "average queue-count error"
    means to a store manager looking at a whole day of footage.
    """
    paths = QueuePaths(cfg)
    clips = [load_clip(p) for p in paths.clip_files()]
    if not clips:
        raise FileNotFoundError(f"no clip descriptions in {paths.clips}; run `make data-queue`")
    if clip_limit:
        clips = clips[:clip_limit]
    detector = registry.build_detector("queue", cfg, backend=backend, precision=precision, weights=weights)
    try:
        per_clip = [evaluate_clip(cfg, detector, clip, limit=limit) for clip in clips]
    finally:
        detector.close()
    pooled_frames = sum(r["n_frames"] for r in per_clip)
    # Per-clip errors are pooled by frame count (each frame weighs equally across the
    # clip set); RMSE is pooled on squared error, which is what makes it a real RMSE.
    mae_pooled = float(np.average([r["mae"] for r in per_clip], weights=[r["n_frames"] for r in per_clip])) if per_clip else float("nan")
    rmse_pooled = float(np.sqrt(np.average([r["rmse"] ** 2 for r in per_clip], weights=[r["n_frames"] for r in per_clip]))) if per_clip else float("nan")
    raw_mae = float(np.average([r["detector_only"]["mae"] for r in per_clip], weights=[r["n_frames"] for r in per_clip])) if per_clip else float("nan")
    out = {
        "task": "queue",
        "precision": precision or cfg.infer.precision,
        "clips": per_clip,
        "pooled": {
            "mae": round(mae_pooled, 4),
            "rmse": round(rmse_pooled, 4),
            "detector_only_mae": round(raw_mae, 4),
            "n_frames": pooled_frames,
            "n_clips": len(per_clip),
        },
        "detector": detector.info() if detector is not None else {},
        "command": f"python -m retail_intel.cli eval --task queue --config configs/device_{cfg.project.device_profile}.yaml",
    }
    log.info("queue eval", extra={"stage": "eval", **out["pooled"]})
    return out