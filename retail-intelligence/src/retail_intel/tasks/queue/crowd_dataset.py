"""MOT17 person data: ground-truth parsing, frame datasets, and held-out clip sets.

Purpose
    Give the queue task the same three things the shelf task has: a training set of
    person boxes, a validation split for checkpoint selection, and a *held-out clip
    set with per-frame ground-truth counts* to measure MAE/RMSE against. MOT17 ships
    human-annotated boxes for every frame, so the counts are real annotations, not
    silver labels produced by a big model.

Inputs
    ``data/raw/mot17/<train|val>/MOT17-XX-FRCNN/{img1,gt/gt.txt,seqinfo.ini}`` and
    ``data/raw/mot20/train/MOT20-01/...`` (from ``scripts/download_data.py``).

Outputs
    ``MotSequence`` objects and torch ``Dataset`` items ``(image CHW, boxes (G,4),
    labels (G,))`` with boxes already letterboxed to network space; plus the
    per-frame ground-truth counts used by the evaluation (``frames_counts``).

Callers
    ``scripts/make_queue_labels.py`` (index building), ``tasks.queue.queue_model``
    (train/eval), ``cli.py eval --task queue``.

Verification
    ``tests/test_crowd_dataset.py`` parses a hand-written ``gt.txt`` fixture and
    checks the visibility filter, the person-class filter and the box conversion; the
    real-data numbers are reproduced in docs/RESULTS.md with the exact command.

Annotation format (MOTChallenge)
    ``frame, id, x, y, w, h, conf, class, visibility`` with 1-based frames and
    top-left pixel coordinates. We keep ``class == 1`` (pedestrian) and
    ``visibility >= 0.25`` (the MOT convention: boxes that are mostly occluded are
    not a fair detection target), and we ignore ``conf`` for ground truth (it is 0
    there; it matters only for the public detection files we do not use).
"""

from __future__ import annotations

import configparser
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ...io.image_ops import letterbox
from ...logging_setup import get_logger

log = get_logger("queue.crowd")

__all__ = [
    "MotSequence",
    "load_mot_sequence",
    "discover_sequences",
    "parse_mot_gt",
    "PersonFramesDataset",
    "build_person_index",
    "load_person_index",
    "ClipEvalSet",
    "load_clip",
]

MIN_VISIBILITY = 0.25
PERSON_CLASS = 1


def parse_mot_gt(
    path: str | Path,
    min_visibility: float = MIN_VISIBILITY,
    person_class: int = PERSON_CLASS,
) -> Dict[int, np.ndarray]:
    """Parse a MOTChallenge ``gt.txt`` into ``{frame_index: (N, 4) xyxy boxes}``.

    Frames with no surviving box are absent from the dict (callers use ``.get(f, ...)``),
    which keeps a 1000-frame sequence's dict small when the scene is mostly empty.
    """
    out: Dict[int, List[List[float]]] = {}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"MOT gt file not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip().rstrip(",")
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 7:
                continue
            frame = int(float(parts[0]))
            x, y, w, h = (float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]))
            conf = float(parts[6]) if len(parts) > 6 else 1.0
            cls = int(float(parts[7])) if len(parts) > 7 else PERSON_CLASS
            vis = float(parts[8]) if len(parts) > 8 else 1.0
            if cls != person_class or vis < min_visibility or conf <= 0:
                continue
            if w <= 1 or h <= 1:
                continue
            out.setdefault(frame, []).append([x, y, x + w, y + h])
    return {f: np.asarray(v, dtype=np.float32) for f, v in out.items()}


@dataclass
class MotSequence:
    """One MOT sequence on disk: its frames, its ground truth and its metadata."""

    name: str
    root: Path
    fps: float
    length: int
    width: int
    height: int
    gt: Dict[int, np.ndarray]

    @property
    def frames(self) -> List[Path]:
        """Frame paths in order (1-based frame numbers on disk)."""
        img_dir = self.root / "img1"
        return sorted(img_dir.glob("*.jpg"))

    def frame_path(self, frame: int) -> Path:
        return self.root / "img1" / f"{int(frame):06d}.jpg"

    def count_in_roi(self, polygon_px: np.ndarray, anchor: str = "bottom_center") -> Dict[int, int]:
        """Ground-truth count of people whose anchor lies inside ``polygon_px`` per frame."""
        from ..queue.roi import _points_in_polygon  # local import: avoids a cycle at import time

        counts: Dict[int, int] = {}
        for frame, boxes in self.gt.items():
            if boxes.size == 0:
                counts[frame] = 0
                continue
            if anchor == "top_center":
                pts = np.stack([(boxes[:, 0] + boxes[:, 2]) * 0.5, boxes[:, 1]], axis=1)
            elif anchor == "center":
                pts = np.stack([(boxes[:, 0] + boxes[:, 2]) * 0.5, (boxes[:, 1] + boxes[:, 3]) * 0.5], axis=1)
            else:
                pts = np.stack([(boxes[:, 0] + boxes[:, 2]) * 0.5, boxes[:, 3]], axis=1)
            counts[frame] = int(_points_in_polygon(pts, polygon_px).sum())
        return counts


def load_mot_sequence(root: str | Path) -> MotSequence:
    """Load one MOT sequence directory (``seqinfo.ini`` + ``gt/gt.txt`` + ``img1/``)."""
    root = Path(root)
    seqinfo = root / "seqinfo.ini"
    name = root.name
    fps, length, w, h = 30.0, 0, 0, 0
    if seqinfo.exists():
        cp = configparser.ConfigParser()
        cp.read(seqinfo)
        if cp.has_section("Sequence"):
            name = cp.get("Sequence", "name", fallback=name)
            fps = cp.getfloat("Sequence", "frameRate", fallback=30.0)
            length = cp.getint("Sequence", "seqLength", fallback=0)
            w = cp.getint("Sequence", "imWidth", fallback=0)
            h = cp.getint("Sequence", "imHeight", fallback=0)
    gt_path = root / "gt" / "gt.txt"
    gt = parse_mot_gt(gt_path) if gt_path.exists() else {}
    if not length:
        length = len(list((root / "img1").glob("*.jpg")))
    if not w or not h:
        first = root / "img1" / "000001.jpg"
        if first.exists():
            img = cv2.imread(str(first))
            if img is not None:
                h, w = img.shape[:2]
    return MotSequence(name=name, root=root, fps=fps, length=length, width=w, height=h, gt=gt)


def discover_sequences(base: str | Path, pattern: str = "MOT17-*") -> List[MotSequence]:
    """Load every sequence directory under ``base`` matching ``pattern`` (sorted)."""
    base = Path(base)
    out: List[MotSequence] = []
    for d in sorted(base.glob(pattern)):
        if d.is_dir() and (d / "img1").exists():
            out.append(load_mot_sequence(d))
    return out


class PersonFramesDataset(Dataset):
    """Person-box dataset over a list of ``(image_path, boxes)`` items.

    Frames are decoded on demand: MOT17 at 1920x1080 is ~250 KB per JPEG, and caching
    a few thousand of them decoded would cost gigabytes for no throughput gain (the
    CPU bottleneck is the network, not the decoder).
    """

    def __init__(
        self,
        items: Sequence[Tuple[str, np.ndarray]],
        input_size: int = 640,
        augment: bool = True,
        flip_prob: float = 0.5,
        scale_jitter: float = 0.10,
        seed: int = 1337,
    ):
        self.items = list(items)
        self.input_size = int(input_size)
        self.augment = bool(augment)
        self.flip_prob = float(flip_prob)
        self.scale_jitter = float(scale_jitter)
        self.rng = np.random.default_rng(seed)
        log.info("person dataset ready", extra={"stage": "data", "frames": len(self.items), "augment": self.augment})

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, boxes = self.items[idx]
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            # A missing frame must not abort a 2000-frame epoch; skip to the neighbour.
            return self.__getitem__((idx + 1) % len(self.items))
        h, w = img.shape[:2]
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
        if self.augment and self.rng.random() < self.flip_prob:
            img = img[:, ::-1].copy()
            if boxes.size:
                x1 = boxes[:, 0].copy()
                boxes[:, 0] = w - boxes[:, 2]
                boxes[:, 2] = w - x1
        if self.augment and self.scale_jitter > 0 and boxes.size and self.rng.random() < 0.5:
            # Scale about the frame centre and pad back to the original canvas, so the
            # letterbox geometry stays constant across the batch.
            s = float(self.rng.uniform(1 - self.scale_jitter, 1 + self.scale_jitter))
            nw, nh = int(round(w * s)), int(round(h * s))
            resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
            canvas = np.full_like(img, 114)
            ox, oy = max(0, (nw - w) // 2), max(0, (nh - h) // 2)
            crop = resized[oy : oy + h, ox : ox + w]
            canvas[: crop.shape[0], : crop.shape[1]] = crop
            boxes = boxes * s
            boxes[:, [0, 2]] -= ox
            boxes[:, [1, 3]] -= oy
            keep = (boxes[:, 2] > 0) & (boxes[:, 3] > 0) & (boxes[:, 0] < w) & (boxes[:, 1] < h)
            img, boxes = canvas, boxes[keep]

        padded, meta = letterbox(img, (self.input_size, self.input_size))
        if boxes.shape[0]:
            boxes = meta.to_network(boxes)
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, self.input_size)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, self.input_size)
            keep = (boxes[:, 2] - boxes[:, 0] > 2.0) & (boxes[:, 3] - boxes[:, 1] > 2.0)
            boxes = boxes[keep]
        chw = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0
        labels = np.zeros((boxes.shape[0],), dtype=np.int64)
        return torch.from_numpy(chw), torch.from_numpy(boxes.astype(np.float32)), torch.from_numpy(labels)


def build_person_index(
    sequences: Sequence[MotSequence],
    out_path: str | Path,
    frame_stride: int = 1,
    limit: Optional[int] = None,
) -> str:
    """Write ``{"items": [[image_path, [[x1,y1,x2,y2], ...]], ...]}`` for a set of sequences."""
    items: List[List[object]] = []
    for seq in sequences:
        for frame in range(1, seq.length + 1, max(1, frame_stride)):
            path = seq.frame_path(frame)
            if not path.exists():
                continue
            boxes = seq.gt.get(frame, np.zeros((0, 4), np.float32))
            if boxes.size == 0:
                continue
            items.append([str(path), [[round(float(v), 2) for v in b] for b in boxes]])
            if limit and len(items) >= limit:
                break
        if limit and len(items) >= limit:
            break
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"n": len(items), "items": items}), encoding="utf-8")
    log.info("person index written", extra={"stage": "prep", "path": str(p), "frames": len(items)})
    return str(p)


def load_person_index(path: str | Path) -> List[Tuple[str, np.ndarray]]:
    """Read an index written by :func:`build_person_index`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [(str(it[0]), np.asarray(it[1], dtype=np.float32).reshape(-1, 4)) for it in data["items"]]


@dataclass
class ClipEvalSet:
    """A held-out clip with per-frame ground-truth counts (real MOT annotations)."""

    name: str
    frames: List[str]                 # image paths, in order
    gt_counts: List[int]              # GT number of people inside the ROI, per frame
    roi_polygon: List[List[float]]    # normalised polygon used for those counts
    frame_size: Tuple[int, int]       # (w, h)
    fps: float
    source: str = ""

    def __len__(self) -> int:
        return len(self.frames)

    def as_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "n_frames": len(self.frames),
            "source": self.source,
            "roi_polygon": self.roi_polygon,
            "frame_size": list(self.frame_size),
            "fps": self.fps,
            "gt_mean_count": round(float(np.mean(self.gt_counts)) if self.gt_counts else 0.0, 3),
            "gt_max_count": int(max(self.gt_counts)) if self.gt_counts else 0,
        }


def load_clip(path: str | Path) -> ClipEvalSet:
    """Load a clip description written by ``scripts/make_queue_labels.py``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return ClipEvalSet(
        name=data["name"],
        frames=[str(p) for p in data["frames"]],
        gt_counts=[int(c) for c in data["gt_counts"]],
        roi_polygon=data["roi_polygon"],
        frame_size=tuple(data.get("frame_size", [0, 0])),  # type: ignore[arg-type]
        fps=float(data.get("fps", 30.0)),
        source=data.get("source", ""),
    )