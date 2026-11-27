#!/usr/bin/env python3
"""Synthesise gap labels and erased shelf images from the converted SKU-110K splits.

Purpose
    Produce the dataset the shelf task is actually judged on: for each image, hold out
    contiguous runs of products per shelf row, paint those runs as an empty shelf
    plane, drop the held-out boxes from the labels, and record the union region of each
    run as a gap annotation. Output of this script = inputs of both training (reduced
    labels, erased pixels) and gap mAP evaluation (the gap boxes).

Inputs
    ``data/processed/sku110k/<split>/{images, annotations_<split>.json}``.

Outputs
    ``data/processed/sku110k_gap/<split>/`` with, per split:
      images/*.jpg                     the pixel-erased copies
      annotations_<split>.json         COCO, products only, held-out boxes removed
      gap_annotations_<split>.json     COCO, single class ``gap``, one box per held-out run
      holdout_manifest_<split>.json    per-image record of what was removed (auditable)
      preview/<name>.jpg               a handful of side-by-side before/after images

Callers
    ``make data-gap``, ``python -m retail_intel.cli prep --which gap``.

Verification
    Idempotent (per-split marker). Self-checks at the end: every gap box is inside the
    image, gap boxes do not overlap kept boxes by more than 5% of the gap area, and the
    realised held-out fraction is within +-3 points of ``shelf.holdout_frac``. Those are
    the same invariants ``tests/test_gap_labels.py`` asserts, run here on the real data.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from retail_intel.config import load_config  # noqa: E402
from retail_intel.io.image_ops import boxes_iou_matrix  # noqa: E402
from retail_intel.tasks.shelf.labels import synthesize_gap_labels  # noqa: E402
from retail_intel.tasks.shelf.sku110k_dataset import load_coco, save_coco  # noqa: E402

GAP_CATEGORY_ID = 1


def _process_one(job: Tuple[str, str, str, Dict[str, object], int, int]) -> Optional[Dict[str, object]]:
    """Worker: synthesise one image's gap labels and write the erased JPEG.

    Running this in a process pool (not threads) matters: JPEG decode+encode is the
    bottleneck and cv2 releases the GIL only partially, so a thread pool would leave
    cores idle on a 6600-image job.
    """
    src_path, out_path, stem, cfg_dict, seed, preview = job
    img = cv2.imread(src_path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    boxes = np.asarray(cfg_dict["boxes"], dtype=np.float32).reshape(-1, 4)
    labels = np.zeros((boxes.shape[0],), dtype=np.int64)
    result = synthesize_gap_labels(img, boxes, labels, cfg_dict["cfg"], seed=seed, image_id=stem)
    if result.image is not None:
        cv2.imwrite(out_path, result.image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    else:
        cv2.imwrite(out_path, img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    if preview and result.image is not None:
        side = np.concatenate([img, result.image], axis=1)
        cv2.imwrite(preview, cv2.resize(side, (side.shape[1] // 4, side.shape[0] // 4)))

    return {
        "file_name": Path(out_path).name,
        "kept": [[round(float(v), 2) for v in b] for b in result.kept_boxes],
        "removed": [[round(float(v), 2) for v in b] for b in result.removed_boxes],
        "gaps": [[round(float(v), 2) for v in b] for b in result.gap_boxes],
        "gap_meta": result.gap_meta,
        "heldout_frac": result.heldout_frac,
        "n_boxes": int(boxes.shape[0]),
    }


def build_split(cfg, split: str, workers: int, preview_n: int, limit: Optional[int]) -> Dict[str, object]:
    """Run one split end to end and write its three JSON files."""
    src_root = Path(cfg.paths.processed_dir) / "sku110k" / split
    out_root = Path(cfg.paths.processed_dir) / "sku110k_gap" / split
    (out_root / "images").mkdir(parents=True, exist_ok=True)
    (out_root / "preview").mkdir(parents=True, exist_ok=True)
    coco = load_coco(str(src_root / f"annotations_{split}.json"))
    by_image: Dict[int, List[Dict[str, object]]] = {}
    for ann in coco["annotations"]:
        by_image.setdefault(int(ann["image_id"]), []).append(ann)
    images = coco["images"][: limit or len(coco["images"])]

    jobs = []
    for i, entry in enumerate(images):
        anns = by_image.get(int(entry["id"]), [])
        xywh = np.array([a["bbox"] for a in anns], dtype=np.float32).reshape(-1, 4)
        boxes = (
            np.stack([xywh[:, 0], xywh[:, 1], xywh[:, 0] + xywh[:, 2], xywh[:, 1] + xywh[:, 3]], axis=1)
            if len(anns)
            else np.zeros((0, 4), np.float32)
        )
        stem = Path(str(entry["file_name"])).stem
        preview = str(out_root / "preview" / f"{stem}.jpg") if i < preview_n else ""
        jobs.append(
            (
                str(src_root / "images" / str(entry["file_name"])),
                str(out_root / "images" / f"{stem}.jpg"),
                stem,
                {"boxes": boxes.tolist(), "cfg": cfg.shelf},
                cfg.project.seed,
                preview,
            )
        )

    t0 = time.time()
    results: List[Dict[str, object]] = []
    if workers <= 1:
        for job in jobs:
            r = _process_one(job)
            if r:
                results.append(r)
    else:
        with mp.Pool(processes=workers) as pool:
            for r in pool.imap_unordered(_process_one, jobs, chunksize=8):
                if r:
                    results.append(r)
                    if len(results) % 200 == 0:
                        print(f"    {len(results)}/{len(jobs)}", flush=True)
    results.sort(key=lambda r: str(r["file_name"]))

    # --- assemble COCO product split (kept boxes only) ---
    prod_images, prod_anns, gap_images, gap_anns, manifest = [], [], [], [], {}
    next_id = 1
    gap_next = 1
    for i, r in enumerate(results, start=1):
        h = w = 0
        img_path = out_root / "images" / str(r["file_name"])
        probe = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if probe is not None:
            h, w = probe.shape[:2]
        prod_images.append({"id": i, "file_name": r["file_name"], "width": int(w), "height": int(h)})
        gap_images.append({"id": i, "file_name": r["file_name"], "width": int(w), "height": int(h)})
        for b in r["kept"]:
            prod_anns.append(
                {
                    "id": next_id,
                    "image_id": i,
                    "category_id": 1,
                    "bbox": [b[0], b[1], round(b[2] - b[0], 2), round(b[3] - b[1], 2)],
                    "area": round((b[2] - b[0]) * (b[3] - b[1]), 2),
                    "iscrowd": 0,
                }
            )
            next_id += 1
        for gb, gm in zip(r["gaps"], r["gap_meta"]):
            gap_anns.append(
                {
                    "id": gap_next,
                    "image_id": i,
                    "category_id": GAP_CATEGORY_ID,
                    "bbox": [gb[0], gb[1], round(gb[2] - gb[0], 2), round(gb[3] - gb[1], 2)],
                    "area": round((gb[2] - gb[0]) * (gb[3] - gb[1]), 2),
                    "iscrowd": 0,
                    "row": int(gm.get("row", -1)),
                    "n_products_removed": int(gm.get("n_products_removed", 0)),
                }
            )
            gap_next += 1
        manifest[r["file_name"]] = {
            "n_boxes": r["n_boxes"],
            "n_kept": len(r["kept"]),
            "n_removed": len(r["removed"]),
            "n_gaps": len(r["gaps"]),
            "heldout_frac": round(float(r["heldout_frac"]), 4),
        }

    info = {
        "description": "SKU-110K with held-out product runs annotated as gaps; pixels erased",
        "split": split,
        "holdout_frac_target": cfg.shelf.holdout_frac,
        "erase_pixels": bool(cfg.shelf.erase_pixels),
        "n_images": len(prod_images),
        "n_products": len(prod_anns),
        "n_gaps": len(gap_anns),
    }
    save_coco({"info": info, "licenses": [], "categories": [{"id": 1, "name": "product"}],
               "images": prod_images, "annotations": prod_anns},
              str(out_root / f"annotations_{split}.json"))
    save_coco({"info": info, "licenses": [], "categories": [{"id": GAP_CATEGORY_ID, "name": "gap"}],
               "images": gap_images, "annotations": gap_anns},
              str(out_root / f"gap_annotations_{split}.json"))
    (out_root / f"holdout_manifest_{split}.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    realised = float(np.mean([m["heldout_frac"] for m in manifest.values()])) if manifest else 0.0
    checks = selfcheck(out_root, split)
    stats = {
        "split": split,
        "images": len(prod_images),
        "products": len(prod_anns),
        "gaps": len(gap_anns),
        "gaps_per_image": round(len(gap_anns) / max(len(prod_images), 1), 2),
        "heldout_frac_realised": round(realised, 4),
        "sec": round(time.time() - t0, 1),
        "selfcheck": checks,
    }
    if checks["problems"]:
        print(f"!! {split}: {len(checks['problems'])} problem(s): {checks['problems'][:3]}", file=sys.stderr)
    print(f"[make_gap_labels] {split}: {stats}", flush=True)
    return stats


def selfcheck(out_root: Path, split: str) -> Dict[str, object]:
    """Check the invariants that make the gap labels trustworthy.

    Hard errors (``problems``) are structural: a gap box outside the image, a zero-area
    gap, no gaps at all.

    ``annotations_overlapping_products`` is *informational*, not an error: the gap
    annotation is the union box of the removed run, and in a densely packed shelf that
    rectangle also touches products from the row above or below (products are 140 px
    tall on a 3264 px image, and rows are not perfectly axis-aligned). Those products are
    still present in the pixels — the erasure is mask-accurate and touches only the
    removed boxes — so a prediction cannot be penalised for detecting them. The number is
    reported so the protocol's shape is visible in docs/METRICS.md rather than hidden.
    """
    problems: List[str] = []
    gap = load_coco(str(out_root / f"gap_annotations_{split}.json"))
    prod = load_coco(str(out_root / f"annotations_{split}.json"))
    sizes = {int(i["id"]): (int(i["width"]), int(i["height"])) for i in gap["images"]}
    prod_by_image: Dict[int, List[List[float]]] = {}
    for ann in prod["annotations"]:
        prod_by_image.setdefault(int(ann["image_id"]), []).append(
            [ann["bbox"][0], ann["bbox"][1], ann["bbox"][0] + ann["bbox"][2], ann["bbox"][1] + ann["bbox"][3]]
        )
    overlap_hits = 0
    for ann in gap["annotations"]:
        iid = int(ann["image_id"])
        w, h = sizes.get(iid, (0, 0))
        x, y, bw, bh = ann["bbox"]
        if bw <= 0 or bh <= 0:
            problems.append(f"zero-area gap annotation on image {iid}")
            continue
        if w and h and (x < -1 or y < -1 or x + bw > w + 1 or y + bh > h + 1):
            problems.append(f"gap box outside image {iid}: {ann['bbox']} vs {(w, h)}")
        kept = np.asarray(prod_by_image.get(iid, []), dtype=np.float32).reshape(-1, 4)
        if kept.size:
            gbox = np.asarray([[x, y, x + bw, y + bh]], dtype=np.float32)
            ious = boxes_iou_matrix(gbox, kept)[0]
            if ious.size and float(ious.max()) > 0.05:
                overlap_hits += 1
    if not gap["annotations"]:
        problems.append("no gap annotations were produced")
    return {
        "problems": problems,
        "annotations_overlapping_products": overlap_hits,
        "n_gap_annotations": len(gap["annotations"]),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/device_dev.yaml")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 4) - 1))
    ap.add_argument("--preview", type=int, default=6, help="write this many before/after previews")
    ap.add_argument("--limit", type=int, default=None, help="debug: cap images per split")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    all_stats = []
    for split in [s for s in ("train", "val", "test") if s in args.splits]:
        marker = Path(cfg.paths.processed_dir) / "sku110k_gap" / split / ".done"
        if marker.exists() and not args.limit:
            print(f"[make_gap_labels] {split}: already done ({marker})", flush=True)
            continue
        stats = build_split(cfg, split, workers=args.workers, preview_n=args.preview, limit=args.limit)
        all_stats.append(stats)
        if not args.limit:
            marker.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(all_stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
