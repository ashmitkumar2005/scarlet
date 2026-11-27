#!/usr/bin/env python3
"""Train the cloud-scale accuracy baseline (same task, same data, much bigger model).

Purpose
    The assessment asks for a cloud-scale model as an *accuracy reference*: what does a
    model 4x the size buy on the same test split, before any quantisation? This script
    trains exactly that — the same TinyDet family at ``model.cloud.width_mult`` (1.0x
    instead of 0.5x: 4x the parameters and ~4x the FLOPs, a YOLO-m-class budget) on the
    same gap-split training images with the same loss and schedule. It is accuracy-only:
    it is never quantised, never benchmarked for throughput, and never imported by the
    serving path.

    Why not a pretrained COCO YOLO-m / RT-DETR: those detect COCO classes, so on
    SKU-110K products they would score ~0 mAP and the comparison would be meaningless. A
    pretrained-on-SKU-110K large checkpoint with a verifiable provenance was not found,
    and inventing one is not an option. The honest comparison is "same recipe, bigger
    model", and that is what this produces. See docs/DECISIONS.md#cloud-baseline.

Inputs
    ``data/processed/sku110k_gap/train`` (images + reduced product labels).

Outputs
    ``artifacts/cloud/tinydet_cloud_best.pt``, ``artifacts/cloud/tinydet_cloud_history.json``,
    ``artifacts/cloud/cloud_train_summary.json``.

Callers
    docs/RUNBOOK.md (``make train-cloud``), the RESULTS table's cloud row.

Verification
    ``python -m retail_intel.cli eval --task shelf --weights artifacts/cloud/tinydet_cloud_best.pt``
    reports its product mAP next to the on-device model's on the same test split.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from retail_intel.config import load_config  # noqa: E402
from retail_intel.logging_setup import setup_logging  # noqa: E402
from retail_intel.models.detector_torch import TorchTrainer, TrainConfig, build_model, detection_collate  # noqa: E402
from retail_intel.tasks.shelf.shelf_model import ShelfSplitPaths, _val_map  # noqa: E402
from retail_intel.tasks.shelf.sku110k_dataset import Sku110kDataset  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/device_dev.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-images", dest="max_images", type=int, default=None)
    ap.add_argument("--batch-size", dest="batch_size", type=int, default=4)
    ap.add_argument("--out-dir", default="artifacts/cloud")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(level=cfg.logging.level, json_mode=False, log_file="results/cloud_train.log", force=True)
    paths = ShelfSplitPaths(cfg)
    paths.require(paths.train_coco())
    cloud = cfg.model.cloud
    # Budget, not ambition: a 4x-wide model at 512 px costs ~4x the nano model per image
    # on a 12-core CPU, so the cloud run gets fewer epochs and a subset of the split. It is
    # an accuracy reference, and the row in RESULTS.md states exactly this budget.
    epochs = int(args.epochs if args.epochs is not None else max(1, cfg.shelf.epochs // 4))
    max_images = int(args.max_images if args.max_images is not None else min(900, cfg.shelf.max_train_images))
    out_dir = str(cfg.path(args.out_dir))
    input_size = int(cloud.input_size or cfg.shelf.train_size)

    ds = Sku110kDataset(str(paths.train_coco()), input_size=input_size, augment=True,
                        max_images=max_images, seed=cfg.project.seed)
    from torch.utils.data import DataLoader

    loader = DataLoader(ds, batch_size=int(args.batch_size), shuffle=True, num_workers=3,
                        collate_fn=detection_collate, drop_last=False)
    model = build_model(num_classes=len(cloud.classes), width_mult=cloud.width_mult)
    print(f"[cloud] width_mult={cloud.width_mult} input={input_size} params={model.param_count():,} "
          f"images={len(ds)} epochs={epochs} batch={args.batch_size}")

    trainer = TorchTrainer(
        model=model,
        train_loader=loader,
        val_loader=None,
        cfg=TrainConfig(
            epochs=epochs,
            batch_size=int(args.batch_size),
            lr=cfg.shelf.lr,
            weight_decay=cfg.shelf.weight_decay,
            warmup_epochs=1,
            num_workers=3,
            label="tinydet_cloud",
            out_dir=out_dir,
            seed=cfg.project.seed,
            log_every=20,
        ),
        # Validation uses the SAME metric code as the on-device model, at the cloud
        # model's own input size, so the two numbers are comparable by construction.
        val_fn=lambda m: _val_map(m, paths, cfg, max_images=32),
        meta={"task": "cloud-baseline", "classes": list(cloud.classes), "width_mult": cloud.width_mult,
              "input_size": input_size, "dataset_images": len(ds), "accuracy_only": True},
    )
    history = trainer.fit()
    best = Path(out_dir) / "tinydet_cloud_best.pt"
    target = cfg.path(cloud.ckpt)
    target.parent.mkdir(parents=True, exist_ok=True)
    if best.exists() and best.resolve() != target.resolve():
        import shutil

        shutil.copy2(best, target)
    summary = {
        "task": "cloud-baseline",
        "params": model.param_count(),
        "width_mult": cloud.width_mult,
        "input_size": input_size,
        "epochs": epochs,
        "images": len(ds),
        "best_metric": history.best_metric,
        "best_epoch": history.best_epoch,
        "ckpt": str(target),
    }
    Path(out_dir, "cloud_train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())