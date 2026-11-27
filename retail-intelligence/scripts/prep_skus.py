#!/usr/bin/env python3
"""Convert the SKU-110K parquet mirror into the repo's COCO layout.

Purpose
    One conversion pass, run once, producing the splits every later stage reads:
    ``data/processed/sku110k/{train,val,test}/{images, annotations_<split>.json}``.
    Splits are the dataset's own shard groups, so no shelf image can appear in two
    splits (the property the whole mAP number depends on).

Inputs
    ``data/raw/sku110k/{train,validation,test}-*.parquet`` (see scripts/download_data.py).

Outputs
    JPEG images + COCO JSON per split, and a printed summary (images, boxes, boxes per
    image, image size percentiles) that docs/DATASETS.md quotes.

Callers
    ``make data-gap`` (which runs this first), ``python -m retail_intel.cli prep --which skus``.

Verification
    Idempotent via a ``.done`` marker per split; rerunning prints "already done" and
    does not touch the files. ``scripts/make_gap_labels.py`` validates the JSON it reads
    and will fail loudly if a split is missing or empty.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from retail_intel.tasks.shelf.sku110k_dataset import convert_shards_to_coco, load_coco  # noqa: E402

SPLITS = {"train": "train", "val": "validation", "test": "test"}


def find_shards(raw_dir: Path, split: str) -> List[str]:
    """All shards for one split, sorted by shard index."""
    prefix = SPLITS[split]
    shards = sorted(raw_dir.glob(f"{prefix}-*.parquet"))
    return [str(s) for s in shards]


def summarise(coco_path: str) -> Dict[str, object]:
    """Images, boxes and per-image statistics for the summary printout."""
    coco = load_coco(coco_path)
    per_image: Dict[int, int] = {}
    areas: List[float] = []
    widths: List[int] = []
    heights: List[int] = []
    for ann in coco["annotations"]:
        per_image[int(ann["image_id"])] = per_image.get(int(ann["image_id"]), 0) + 1
        areas.append(float(ann["area"]))
    for img in coco["images"]:
        widths.append(int(img["width"]))
        heights.append(int(img["height"]))
    counts = np.array(list(per_image.values()), dtype=np.float32) if per_image else np.array([0.0])
    return {
        "images": len(coco["images"]),
        "boxes": len(coco["annotations"]),
        "boxes_per_image_mean": round(float(counts.mean()), 1),
        "boxes_per_image_p50": int(np.percentile(counts, 50)),
        "boxes_per_image_max": int(counts.max()),
        "box_area_p50_px2": int(np.percentile(areas, 50)) if areas else 0,
        "image_width_p50": int(np.percentile(widths, 50)) if widths else 0,
        "image_height_p50": int(np.percentile(heights, 50)) if heights else 0,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/device_dev.yaml")
    ap.add_argument("--raw", default=str(REPO_ROOT / "data" / "raw" / "sku110k"))
    ap.add_argument("--out", default=str(REPO_ROOT / "data" / "processed" / "sku110k"))
    ap.add_argument("--limit-per-split", type=int, default=None, help="debug: cap images per split")
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"],
                    help="which splits to convert (several processes can run one split each)")
    args = ap.parse_args(argv)

    raw_dir = Path(args.raw)
    if not raw_dir.exists():
        print(f"raw dir missing: {raw_dir} — run scripts/download_data.py --dataset sku110k", file=sys.stderr)
        return 2

    t0 = time.time()
    for split in [s for s in ("train", "val", "test") if s in args.splits]:
        shards = find_shards(raw_dir, split)
        if not shards:
            print(f"[prep_skus] no shards for split {split}; skipping", file=sys.stderr)
            continue
        print(f"[prep_skus] {split}: {len(shards)} shard(s)")
        coco_path = convert_shards_to_coco(shards, args.out, split, limit=args.limit_per_split,
                                           jpeg_quality=args.quality)
        print(f"[prep_skus]   -> {coco_path}")
        print(f"[prep_skus]   {summarise(coco_path)}")
    print(f"[prep_skus] done in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
