#!/usr/bin/env python3
"""Build the bundled offline sample clips used by the demo and the tests.

Purpose
    The demo must run with no internet and must exercise BOTH panels live. No single
    public clip contains a shelf and a checkout lane, so this script composes one out of
    two real, cited sources and states that plainly:

      * left region  : a real SKU-110K shelf crop (real products, two real erased gaps)
      * right region : a real MOT17-05 street crop (real pedestrians, real motion)

    The composite is used ONLY for the live dashboard demo and the smoke tests. Every
    number in docs/RESULTS.md is measured on the unaltered datasets, never on this clip.

Inputs
    ``data/processed/sku110k/test/images/*.jpg`` (+ its COCO annotations) and
    ``data/raw/mot17/val/MOT17-05-FRCNN/img1/*.jpg``.

Outputs
    ``data/samples/shelf_queue_sample.mp4``   the default ``video.source`` for the demo
    ``data/samples/shelf_only_sample.mp4``    shelf region only (shelf unit tests)
    ``data/samples/queue_only_sample.mp4``    street clip only (queue unit tests)
    ``data/samples/sample_manifest.json``     what went into the composite, with sources

Callers
    ``make demo`` (via scripts/run_e2e_demo.sh), ``cli.py prep --which sample``,
    ``tests/test_pipeline_smoke.py``.

Verification
    Re-running is idempotent (skips existing files unless ``--force``). The script prints
    the frame count, resolution and size of each clip; the demo prints the same numbers
    from the decoding side, so an encoder/decoder mismatch shows up immediately.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from retail_intel.config import load_config  # noqa: E402
from retail_intel.io.video_source import make_sample_clip  # noqa: E402
from retail_intel.tasks.shelf.labels import erase_region  # noqa: E402
from retail_intel.tasks.shelf.sku110k_dataset import load_coco  # noqa: E402

SHELF_W, SHELF_H = 384, 480     # left region of the 640x480 composite
QUEUE_W, QUEUE_H = 254, 480     # right region (384 + 2 px separator + 254 = 640)


def pick_shelf_crop(cfg) -> Tuple[np.ndarray, List[List[float]], str]:
    """Choose the SKU image region with the densest product layout and crop it.

    Density is measured from the ground-truth boxes, not from looking at the image: the
    densest window is the one where the gap logic has the most to work with, which makes
    the demo a real test rather than a pretty picture.
    """
    root = Path(cfg.paths.processed_dir) / "sku110k" / "test"
    coco = load_coco(str(root / "annotations_test.json"))
    by_image: Dict[int, List[Dict[str, object]]] = {}
    for ann in coco["annotations"]:
        by_image.setdefault(int(ann["image_id"]), []).append(ann)
    best = None
    for entry in coco["images"][:60]:
        anns = by_image.get(int(entry["id"]), [])
        if len(anns) < 40:
            continue
        xys = np.array([[a["bbox"][0], a["bbox"][1], a["bbox"][2], a["bbox"][3]] for a in anns], dtype=np.float32)
        # Score every product as the centre of a candidate crop; keep the crop with the
        # most products whose centres fall inside a shelf-shaped window.
        cx, cy = xys[:, 0] + xys[:, 2] / 2, xys[:, 1] + xys[:, 3] / 2
        win_w, win_h = SHELF_W * 4, SHELF_H * 3
        counts = np.array([
            int(((np.abs(cx - x) < win_w / 2) & (np.abs(cy - y) < win_h / 2)).sum()) for x, y in zip(cx, cy)
        ])
        i = int(np.argmax(counts))
        if best is None or counts[i] > best[0]:
            best = (int(counts[i]), entry, (cx[i], cy[i]), win_w, win_h, len(anns))
    if best is None:
        raise SystemExit("no suitable SKU-110K test image found; run `make data` first")
    _, entry, (cx, cy), win_w, win_h, n_boxes = best
    img = cv2.imread(str(root / "images" / str(entry["file_name"])), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"could not read {entry['file_name']}")
    H, W = img.shape[:2]
    x1 = int(np.clip(cx - win_w / 2, 0, max(0, W - win_w)))
    y1 = int(np.clip(cy - win_h / 2, 0, max(0, H - win_h)))
    crop = img[y1 : y1 + win_h, x1 : x1 + win_w].copy()
    # The boxes that survive the crop, shifted into crop coordinates.
    anns = by_image.get(int(entry["id"]), [])
    boxes = np.array(
        [
            [a["bbox"][0] - x1, a["bbox"][1] - y1, a["bbox"][0] - x1 + a["bbox"][2], a["bbox"][1] - y1 + a["bbox"][3]]
            for a in anns
            if a["bbox"][0] >= x1 - 5 and a["bbox"][1] >= y1 - 5
            and a["bbox"][0] + a["bbox"][2] <= x1 + win_w + 5
            and a["bbox"][1] + a["bbox"][3] <= y1 + win_h + 5
        ],
        dtype=np.float32,
    ).reshape(-1, 4)
    print(f"[make_sample_clip] shelf source {entry['file_name']}: {len(boxes)} products in the crop "
          f"(image has {n_boxes} total)")
    return crop, boxes.tolist(), str(entry["file_name"])


def make_gaps_in_crop(crop: np.ndarray, boxes: List[List[float]], count: int = 2) -> np.ndarray:
    """Erase ``count`` horizontal runs of products so the demo shelf has visible gaps."""
    if not boxes:
        return crop
    arr = np.asarray(boxes, dtype=np.float32)
    order = arr[np.argsort(arr[:, 1])]                      # top-to-bottom
    rows: List[np.ndarray] = []
    bands = np.array_split(order, max(1, count))             # crude rows: top / bottom bands
    out = crop.copy()
    for band in bands:
        if band.shape[0] < 3:
            continue
        band = band[np.argsort(band[:, 0])]
        mid = band.shape[0] // 2
        # Four adjacent products out of ~77 per band: at the 384 px shelf width of the
        # composite that is a ~40-80 px hole, which is what makes the demo's gap panel live
        # rather than a theoretical capability. The size is a property of the demo clip only.
        run = band[max(0, mid - 2) : mid + 2]
        rows.append(run)
    for run in rows:
        x1, y1 = float(run[:, 0].min()), float(run[:, 1].min())
        x2, y2 = float(run[:, 2].max()), float(run[:, 3].max())
        erase_region(out, x1, y1, x2, y2)
    print(f"[make_sample_clip] erased {len(rows)} product run(s) to create visible shelf gaps")
    return out


def pick_queue_crop(cfg) -> Tuple[Tuple[int, int, int, int], str]:
    """Pick the window of MOT17-05 that contains the most people at a usable scale."""
    root = Path(cfg.paths.raw_dir) / "mot17" / "val" / "MOT17-05-FRCNN"
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from retail_intel.tasks.queue.crowd_dataset import load_mot_sequence

    seq = load_mot_sequence(root)
    best = (0, (0, 0, QUEUE_W, QUEUE_H))
    for frame in sorted(seq.gt)[:60]:
        boxes = seq.gt[frame]
        if boxes.shape[0] < 3:
            continue
        cx = (boxes[:, 0] + boxes[:, 2]) / 2
        cy = (boxes[:, 1] + boxes[:, 3]) / 2
        for x, y in zip(cx, cy):
            x1 = int(np.clip(x - QUEUE_W / 2, 0, seq.width - QUEUE_W))
            y1 = int(np.clip(y - QUEUE_H * 0.6, 0, seq.height - QUEUE_H))
            inside = ((cx > x1) & (cx < x1 + QUEUE_W) & (cy > y1) & (cy < y1 + QUEUE_H)).sum()
            if inside > best[0]:
                best = (int(inside), (x1, y1, QUEUE_W, QUEUE_H))
    print(f"[make_sample_clip] queue crop {best[1]} holds {best[0]} pedestrians in the densest frame")
    return best[1], str(root)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/device_dev.yaml")
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    samples = Path(cfg.paths.samples_dir)
    samples.mkdir(parents=True, exist_ok=True)
    out_video = samples / "shelf_queue_sample.mp4"
    shelf_video = samples / "shelf_only_sample.mp4"
    queue_video = samples / "queue_only_sample.mp4"
    if out_video.exists() and not args.force:
        print(f"[make_sample_clip] {out_video} exists (use --force to rebuild)")
        return 0

    crop, boxes, sku_name = pick_shelf_crop(cfg)
    crop = make_gaps_in_crop(crop, boxes, count=2)
    shelf_region = cv2.resize(crop, (SHELF_W, SHELF_H), interpolation=cv2.INTER_AREA)

    (qx1, qy1, qw, qh), seq_root = pick_queue_crop(cfg)
    seq = Path(seq_root) / "img1"
    frame_files = sorted(seq.glob("*.jpg"))
    if not frame_files:
        raise SystemExit(f"no MOT17-05 frames under {seq}; run `make data`")

    composite: List[np.ndarray] = []
    queue_only: List[np.ndarray] = []
    shelf_frames: List[np.ndarray] = []
    for i in range(args.frames):
        src = frame_files[i % len(frame_files)]
        frame = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        H, W = frame.shape[:2]
        y1 = min(qy1, max(0, H - qh))
        x1 = min(qx1, max(0, W - qw))
        qcrop = frame[y1 : y1 + qh, x1 : x1 + qw]
        if qcrop.shape[0] != qh or qcrop.shape[1] != qw:
            qcrop = cv2.resize(qcrop, (qw, qh))
        canvas = np.full((480, 640, 3), 22, dtype=np.uint8)
        canvas[:SHELF_H, :SHELF_W] = shelf_region
        canvas[:QUEUE_H, SHELF_W + 2 : SHELF_W + 2 + QUEUE_W] = qcrop
        composite.append(canvas)
        queue_only.append(cv2.resize(qcrop, (640, 480)))
        shelf_frames.append(cv2.resize(shelf_region, (640, 480)))

    make_sample_clip(np.stack(composite), str(out_video), fps=args.fps)
    make_sample_clip(np.stack(shelf_frames), str(shelf_video), fps=args.fps)
    make_sample_clip(np.stack(queue_only), str(queue_video), fps=args.fps)

    manifest = {
        "composite": str(out_video),
        "frames": len(composite),
        "fps": args.fps,
        "size": [640, 480],
        "regions": {
            "shelf": {"rect": [0, 0, SHELF_W, SHELF_H], "source": f"SKU-110K test image {sku_name} (crop, 2 runs erased)"},
            "queue": {"rect": [SHELF_W + 2, 0, QUEUE_W, QUEUE_H], "source": f"MOT17-05 crop {[qx1, qy1, qw, qh]}"},
        },
        "warning": (
            "Synthetic composite of two real public datasets, built because no single public clip "
            "contains both a shelf and a checkout lane. Used for the live demo and smoke tests only; "
            "no reported metric is measured on it."
        ),
        "roi": {
            "shelf": [[0.01, 0.01], [0.59, 0.01], [0.59, 0.98], [0.01, 0.98]],
            "queue": [[0.62, 0.30], [0.99, 0.30], [0.99, 0.98], [0.62, 0.98]],
        },
    }
    (samples / "sample_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("composite", "frames", "fps", "size")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
