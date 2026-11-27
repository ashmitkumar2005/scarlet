#!/usr/bin/env python3
"""Build the queue dataset: person-detection indices, held-out clips with GT counts.

Purpose
    Produce everything the queue task needs from the raw MOT17/MOT20 frames:
    (a) a person-box index for training the detector, (b) a disjoint index for
    checkpoint selection, and (c) held-out clips with per-frame ground-truth counts
    computed from human annotations inside a fixed ROI polygon.

Inputs
    ``data/raw/mot17/<train|val>/MOT17-XX-FRCNN/{img1,gt/gt.txt,seqinfo.ini}`` and
    ``data/raw/mot20/train/MOT20-01/...``.

Outputs
    ``data/processed/mot17/det_train.json``, ``det_val.json`` (person boxes per frame),
    ``data/processed/queue_clips/<name>.json`` (frame list, ROI polygon, GT counts),
    ``data/processed/queue_clips/summary.json``.

Callers
    ``make data-queue``, ``python -m retail_intel.cli prep --which queue``.

Verification
    The script prints, per clip, the GT count distribution (mean/std/min/max/zero
    fraction) so an empty or degenerate ROI is caught immediately instead of surfacing
    as a suspiciously good MAE. It also asserts the training and validation frame sets
    are disjoint, which is the leak that would otherwise inflate the detector's mAP.

Scene notes (why these ROIs)
    MOT17-05 (640x480, ~6 people/frame, big near-camera pedestrians) gets a central
    band that keeps the count in a queue-like 0-9 range with real variation.
    MOT20-01 (1920x1080, ~30 people/frame, dense crowd) gets a narrower central band and
    is used as a cross-dataset stress clip: a detector trained on MOT17 was never shown
    a crowd this dense, and reporting that number is the honest thing to do.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from retail_intel.config import load_config  # noqa: E402
from retail_intel.tasks.queue.crowd_dataset import (  # noqa: E402
    build_person_index,
    discover_sequences,
    load_mot_sequence,
)
from retail_intel.tasks.queue.roi import ROI, save_roi  # noqa: E402

# Person detector training sequences. MOT17-05 is deliberately absent: it is the
# held-out queue clip, so the queue MAE is measured on a scene the detector never saw.
TRAIN_SEQS = ["MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-09-FRCNN", "MOT17-10-FRCNN", "MOT17-11-FRCNN"]
VAL_SEQ = "MOT17-13-FRCNN"
VAL_FRACTION = 0.30          # last 30% of MOT17-13 is the detector's validation slice

CLIPS = {
    "mot17_05": {
        "root": "mot17/val/MOT17-05-FRCNN",
        "max_frames": None,
        "max_stride": 1,
        "roi": [[0.10, 0.25], [0.70, 0.25], [0.70, 0.95], [0.10, 0.95]],
        "note": "held-out MOT17-05 scene, central-band ROI, human GT boxes per frame",
    },
    "mot20_01": {
        "root": "mot20/train/MOT20-01",
        "max_frames": 200,
        "max_stride": 1,
        "roi": [[0.30, 0.45], [0.72, 0.45], [0.72, 0.98], [0.30, 0.98]],
        "note": "cross-dataset MOT20-01 stress clip (much denser crowd than MOT17)",
    },
}


def _frames_on_disk(seq) -> List[int]:
    """Frame numbers actually present in ``img1`` (the download uses a stride).

    Reading the directory instead of assuming ``1..seqLength`` matters: the download
    script fetches every 2nd MOT17 frame to keep the dataset light, so a validation
    slice computed as ``range(start, length, 2)`` would silently select only the frames
    that were never downloaded — which is exactly the bug this helper exists to prevent.
    """
    return sorted(int(p.stem) for p in seq.root.joinpath("img1").glob("*.jpg") if p.stem.isdigit())


def build_indices(cfg, frame_stride: int) -> Dict[str, object]:
    """Write the train and validation person-box indices with a guaranteed gap."""
    raw = Path(cfg.paths.raw_dir) / "mot17"
    train_root = raw / "train"
    seqs = [s for s in discover_sequences(train_root) if s.name in TRAIN_SEQS]
    if not seqs:
        raise SystemExit(f"no MOT17 train sequences under {train_root}; run scripts/download_data.py --dataset mot17")

    train_items: List[List[object]] = []
    for seq in seqs:
        frames = _frames_on_disk(seq)[:: max(1, frame_stride)]
        for frame in frames:
            boxes = seq.gt.get(frame, np.zeros((0, 4), np.float32))
            if boxes.size == 0:
                continue
            train_items.append([str(seq.frame_path(frame)), [[round(float(v), 2) for v in b] for b in boxes]])

    val_items: List[List[object]] = []
    val_seq = next((s for s in discover_sequences(train_root) if s.name == VAL_SEQ), None)
    if val_seq is not None:
        cutoff = int(val_seq.length * (1 - VAL_FRACTION))
        for frame in _frames_on_disk(val_seq):
            if frame <= cutoff:
                continue
            boxes = val_seq.gt.get(frame, np.zeros((0, 4), np.float32))
            if boxes.size == 0:
                continue
            val_items.append([str(val_seq.frame_path(frame)), [[round(float(v), 2) for v in b] for b in boxes]])

    # Disjointness is the property that makes the detector's val mAP meaningful; assert
    # it here rather than discovering the leak in the final table.
    train_paths = {it[0] for it in train_items}
    val_paths = {it[0] for it in val_items}
    overlap = train_paths & val_paths
    if overlap:
        raise SystemExit(f"train/val frame overlap: {len(overlap)} frames (check VAL_FRACTION)")

    out_dir = Path(cfg.paths.processed_dir) / "mot17"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "det_train.json").write_text(json.dumps({"n": len(train_items), "items": train_items}), encoding="utf-8")
    (out_dir / "det_val.json").write_text(json.dumps({"n": len(val_items), "items": val_items}), encoding="utf-8")
    stats = {
        "train_frames": len(train_items),
        "train_boxes": int(sum(len(it[1]) for it in train_items)),
        "val_frames": len(val_items),
        "val_boxes": int(sum(len(it[1]) for it in val_items)),
        "train_sequences": [s.name for s in seqs],
        "val_sequence": VAL_SEQ,
    }
    print(f"[make_queue_labels] person indices: {stats}", flush=True)
    return stats


def build_clip(cfg, name: str, spec: Dict[str, object], clips_dir: Path, stride: int) -> Dict[str, object]:
    """Write one held-out clip description with GT counts inside its ROI."""
    root = Path(cfg.paths.raw_dir) / str(spec["root"])
    if not root.exists():
        print(f"[make_queue_labels] {name}: missing {root}, skipped", file=sys.stderr)
        return {"name": name, "skipped": True}
    # MOT20 sequences are named MOT20-01 (no detector suffix), MOT17-05-FRCNN likewise;
    # load_mot_sequence reads seqinfo.ini for the real name/size either way.
    seq = load_mot_sequence(root)
    w, h = (seq.width or 0), (seq.height or 0)
    if not w or not h:
        raise SystemExit(f"{name}: could not determine frame size from {root}")
    roi = ROI.from_config(spec["roi"], anchor=cfg.queue.anchor, name=f"{name}_roi")
    counts = seq.count_in_roi(roi.to_pixels(w, h), anchor=cfg.queue.anchor)

    frames: List[str] = []
    gt_counts: List[int] = []
    max_frames = spec.get("max_frames")
    step = max(1, int(spec.get("max_stride", 1))) * max(1, stride)
    for frame in range(1, seq.length + 1, step):
        path = seq.frame_path(frame)
        if not path.exists():
            continue
        frames.append(str(path))
        gt_counts.append(int(counts.get(frame, 0)))
        if max_frames and len(frames) >= int(max_frames):
            break
    if not frames:
        raise SystemExit(f"{name}: no frames found under {root / 'img1'}")

    vals = np.asarray(gt_counts, dtype=np.float64)
    payload = {
        "name": name,
        "source": str(root),
        "note": spec["note"],
        "roi_polygon": [list(map(float, p)) for p in spec["roi"]],
        "anchor": cfg.queue.anchor,
        "frame_size": [int(w), int(h)],
        "fps": float(seq.fps or 30.0),
        "frames": frames,
        "gt_counts": gt_counts,
        "gt_stats": {
            "mean": round(float(vals.mean()), 3),
            "std": round(float(vals.std()), 3),
            "min": int(vals.min()),
            "max": int(vals.max()),
            "zero_fraction": round(float((vals == 0).mean()), 3),
            "n_frames": int(vals.size),
        },
        "label_provenance": (
            "Per-frame human-annotated person boxes from MOTChallenge; the count is the "
            "number of box bottom-centres inside the ROI polygon (visibility >= 0.25). "
            "No silver labels and no model in the loop."
        ),
    }
    clips_dir.mkdir(parents=True, exist_ok=True)
    out = clips_dir / f"{name}.json"
    out.write_text(json.dumps(payload), encoding="utf-8")
    save_roi(roi, clips_dir / f"{name}_roi.json", image_size=(w, h), notes=str(spec["note"]))
    print(f"[make_queue_labels] clip {name}: {len(frames)} frames, stats {payload['gt_stats']}", flush=True)
    return {"name": name, "file": str(out), **payload["gt_stats"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/device_dev.yaml")
    ap.add_argument("--frame-stride", type=int, default=2, help="train frames are sampled at this stride")
    ap.add_argument("--clip-stride", type=int, default=1, help="held-out clip frame stride")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    t0 = time.time()
    index_stats = build_indices(cfg, frame_stride=args.frame_stride)
    clips_dir = Path(cfg.paths.processed_dir) / "queue_clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    clip_stats = [build_clip(cfg, name, spec, clips_dir, args.clip_stride) for name, spec in CLIPS.items()]
    summary = {"indices": index_stats, "clips": clip_stats, "sec": round(time.time() - t0, 1)}
    (clips_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
