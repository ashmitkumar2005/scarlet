"""SKU-110K dataset reader, COCO conversion and torch Dataset.

Purpose
    Read the SKU-110K mirror (parquet shards holding JPEG bytes + boxes), convert each
    shard to the repo's COCO layout exactly once, and expose a torch ``Dataset`` that
    letterboxes, augments and returns network-space boxes.

Inputs
    ``data/raw/sku110k/*.parquet`` (from ``scripts/download_data.py``) or an already
    converted ``data/processed/sku110k/<split>/`` directory.

Outputs
    ``data/processed/sku110k/{split}/images/*.jpg`` +
    ``data/processed/sku110k/{split}/annotations_{split}.json`` (COCO), and dataset
    items ``(image CHW float32 [0,1], boxes (G,4) xyxy in network space, labels (G,))``.

Callers
    ``scripts/prep_skus.py`` (conversion), ``tasks.shelf.shelf_model`` (train/eval),
    ``cli.py eval``, ``scripts/make_gap_labels.py`` (source boxes for the hold-out).

Verification
    ``tests/test_sku110k_dataset.py`` runs the conversion on a two-row synthetic
    parquet, asserts the COCO round-trip (box count, area, category id), that the
    dataset's boxes land inside the letterboxed canvas, and that ``augment=False`` is
    deterministic.

Split integrity
    The mirror's own train/validation/test shards are used as-is. SKU-110K is split by
    *image* (each image is one shelf), so using the shard split guarantees that no
    shelf appears in two splits — which is the requirement for a trustworthy mAP on
    this task.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ...io.image_ops import letterbox
from ...logging_setup import get_logger

log = get_logger("shelf.sku110k")

__all__ = [
    "iter_parquet",
    "convert_shards_to_coco",
    "load_coco",
    "save_coco",
    "Sku110kDataset",
    "coco_split_boxes",
]

CATEGORY_ID = 1
CATEGORY_NAME = "product"

# SKU-110K images are ~2448x3264 (8 MP). Decoding one costs ~0.2 s of CPU, and the model
# never sees more than 512-640 px of it, so every training/eval image goes through a
# downsized cache on first use. 768 px keeps the aspect ratio and still leaves the
# augmentation room to scale up by 15% without visible softness.
DEFAULT_CACHE_MAX_SIDE = 768


def cached_image_path(cache_dir: str | Path, file_name: str) -> Path:
    """Where the downsized copy of ``file_name`` lives inside ``cache_dir``."""
    return Path(cache_dir) / file_name


def load_image_cached(
    path: str | Path,
    cache_dir: Optional[str | Path] = None,
    max_side: int = DEFAULT_CACHE_MAX_SIDE,
    quality: int = 92,
) -> Optional[np.ndarray]:
    """Read an image through a resize cache; returns BGR uint8 or ``None``.

    First call for a file decodes the original, downsizes so the long side is
    ``max_side``, and writes the copy next to the others (atomic rename, so two workers
    racing on the same file cannot leave a truncated JPEG). Later calls just decode the
    small file, which is ~10x cheaper.
    """
    src = Path(path)
    if cache_dir is None:
        return cv2.imread(str(src), cv2.IMREAD_COLOR)
    cache = cached_image_path(cache_dir, src.name)
    if cache.exists():
        img = cv2.imread(str(cache), cv2.IMREAD_COLOR)
        if img is not None:
            return img
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale < 1.0:
        img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        # cv2 picks the encoder from the *extension*, so the temporary file must keep
        # .jpg or imwrite fails with "could not find a writer for the specified extension".
        tmp = cache.with_name(cache.stem + ".tmp.jpg")
        cv2.imwrite(str(tmp), img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        tmp.replace(cache)
    except OSError:
        # A read-only data dir must not break training; the downsized array is already
        # in memory and correct, the cache is only an optimisation.
        pass
    return img


# --------------------------------------------------------------------------- #
# Parquet -> COCO
# --------------------------------------------------------------------------- #


def iter_parquet(shards: Sequence[str], batch_size: int = 16) -> Iterator[Dict[str, object]]:
    """Stream ``(jpeg_bytes, path, boxes_xywh, categories)`` rows out of parquet shards.

    Streamed by row group so a 450 MB shard never has to be materialised: the largest
    SKU-110K images are ~2 MB JPEGs and a full shard held in memory would be 8 GB of
    decoded arrays.
    """
    import pyarrow.parquet as pq

    for shard in shards:
        pf = pq.ParquetFile(shard)
        for batch in pf.iter_batches(batch_size=batch_size, columns=["image", "objects"]):
            cols = batch.to_pylist()
            for row in cols:
                img = row.get("image") or {}
                objs = row.get("objects") or {}
                yield {
                    "jpeg": img.get("bytes") or b"",
                    "path": img.get("path") or "",
                    "bbox": objs.get("bbox") or [],
                    "category": objs.get("category") or [],
                }


def convert_shards_to_coco(
    shards: Sequence[str],
    out_dir: str,
    split: str,
    limit: Optional[int] = None,
    jpeg_quality: int = 95,
) -> str:
    """Convert parquet shards into ``<out_dir>/<split>/{images, annotations_<split>.json}``.

    Idempotent: an existing ``.done`` marker with the same shard list short-circuits.
    Writes the COCO file atomically at the end so a killed run cannot leave a
    half-written annotation file that later looks valid.
    """
    out = Path(out_dir) / split
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_path = out / f"annotations_{split}.json"
    marker = out / ".done"
    signature = {"shards": [Path(s).name for s in shards], "limit": limit}
    if marker.exists() and ann_path.exists():
        try:
            if json.loads(marker.read_text()) == signature:
                log.info("conversion already done", extra={"stage": "prep", "split": split})
                return str(ann_path)
        except json.JSONDecodeError:
            pass

    images: List[Dict[str, object]] = []
    annotations: List[Dict[str, object]] = []
    next_ann = 1
    kept = 0
    for idx, row in enumerate(iter_parquet(shards)):
        if limit is not None and kept >= limit:
            break
        jpeg = row["jpeg"]
        if not jpeg:
            continue
        arr = np.frombuffer(jpeg, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            log.warning("undecodable image skipped", extra={"stage": "prep", "split": split, "row": idx})
            continue
        h, w = img.shape[:2]
        stem = f"{split}_{idx:06d}"
        fname = f"{stem}.jpg"
        cv2.imwrite(str(img_dir / fname), img, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        image_id = kept + 1
        images.append({"id": image_id, "file_name": fname, "width": int(w), "height": int(h), "sku_path": row["path"]})
        for bb in row["bbox"]:
            x, y, bw, bh = [float(v) for v in bb]
            # SKU-110K boxes are (x, y, w, h) with x/y at the top-left in 0-based
            # pixels; clamp to the image because a handful of source boxes overhang
            # the border by a pixel or two.
            x = max(0.0, min(x, w - 1.0))
            y = max(0.0, min(y, h - 1.0))
            bw = max(1.0, min(bw, w - x))
            bh = max(1.0, min(bh, h - y))
            annotations.append(
                {
                    "id": next_ann,
                    "image_id": image_id,
                    "category_id": CATEGORY_ID,
                    "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                    "area": round(bw * bh, 2),
                    "iscrowd": 0,
                }
            )
            next_ann += 1
        kept += 1

    coco = {
        "info": {
            "description": "SKU-110K (mirror benjamintli/sku110k) converted to COCO",
            "split": split,
            "n_images": len(images),
            "n_boxes": len(annotations),
        },
        "licenses": [],
        "categories": [{"id": CATEGORY_ID, "name": CATEGORY_NAME, "supercategory": "object"}],
        "images": images,
        "annotations": annotations,
    }
    save_coco(coco, str(ann_path))
    marker.write_text(json.dumps(signature))
    log.info(
        "converted split",
        extra={"stage": "prep", "split": split, "images": len(images), "boxes": len(annotations), "out": str(ann_path)},
    )
    return str(ann_path)


def save_coco(coco: Dict[str, object], path: str) -> str:
    """Atomically write a COCO dict."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(coco), encoding="utf-8")
    tmp.replace(p)
    return str(p)


def load_coco(path: str) -> Dict[str, object]:
    """Read a COCO annotation file (``boxes`` kept as xywh lists, as on disk)."""
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def coco_split_boxes(coco: Dict[str, object]) -> Tuple[List[Dict[str, object]], Dict[int, List[int]]]:
    """Group annotation indices by ``image_id`` for fast per-image access."""
    by_image: Dict[int, List[int]] = {}
    for i, ann in enumerate(coco["annotations"]):
        by_image.setdefault(int(ann["image_id"]), []).append(i)
    return coco["images"], by_image


# --------------------------------------------------------------------------- #
# torch Dataset
# --------------------------------------------------------------------------- #


@dataclass
class AugmentCfg:
    """Photometric + geometric augmentation knobs (geometric ones scale the boxes)."""

    hflip: bool = True
    scale_jitter: float = 0.15      # +-15% random scale about the image centre
    brightness: float = 0.20
    contrast: float = 0.20
    saturation: float = 0.20


class Sku110kDataset(Dataset):
    """Yields letterboxed images and network-space boxes for detector training.

    Geometric augmentations are applied *before* the letterbox so that the boxes and
    the pixels go through exactly one resize. Applying a flip after letterboxing would
    work too, but it would also flip the padding, and the padding is part of what the
    objectness head learns to treat as background.
    """

    def __init__(
        self,
        coco_json: str,
        input_size: int = 640,
        augment: bool = True,
        max_images: Optional[int] = None,
        seed: int = 1337,
        load_labels: bool = True,
        images_dir: Optional[str] = None,
        cache_dir: Optional[str] = None,
        cache_max_side: int = DEFAULT_CACHE_MAX_SIDE,
    ):
        self.coco_path = str(coco_json)
        self.coco = load_coco(self.coco_path)
        self.images_dir = Path(images_dir or Path(self.coco_path).parent / "images")
        self.input_size = int(input_size)
        self.augment = bool(augment)
        self.aug = AugmentCfg()
        self.rng = np.random.default_rng(seed)
        self.images, self.by_image = coco_split_boxes(self.coco)
        if max_images is not None and max_images > 0:
            # Deterministic subset (uniform stride, not the first N) so a capped run
            # still sees the wide variety of shelf types in the split.
            step = max(1, len(self.images) // int(max_images))
            self.images = self.images[::step][: int(max_images)]
        self.load_labels = load_labels
        # Training reads each image several times per epoch across epochs, so the resize
        # cache pays for itself after the first pass. Callers that want the untouched
        # pixels (the label-synthesis script) simply pass cache_dir=None.
        self.cache_dir = str(cache_dir) if cache_dir else None
        self.cache_max_side = int(cache_max_side)
        log.info(
            "sku110k dataset ready",
            extra={"stage": "data", "split": self.coco.get("info", {}).get("split", "?"),
                   "images": len(self.images), "input_size": self.input_size, "augment": self.augment},
        )

    def __len__(self) -> int:
        return len(self.images)

    def _boxes_for(self, image_id: int) -> Tuple[np.ndarray, np.ndarray]:
        idxs = self.by_image.get(image_id, [])
        if not idxs:
            return np.zeros((0, 4), np.float32), np.zeros((0,), np.int64)
        anns = [self.coco["annotations"][i] for i in idxs]
        xywh = np.array([a["bbox"] for a in anns], dtype=np.float32).reshape(-1, 4)
        boxes = np.stack([xywh[:, 0], xywh[:, 1], xywh[:, 0] + xywh[:, 2], xywh[:, 1] + xywh[:, 3]], axis=1)
        labels = np.zeros((boxes.shape[0],), dtype=np.int64)  # single class: index 0
        return boxes, labels

    def __getitem__(self, idx: int):
        entry = self.images[idx]
        path = self.images_dir / str(entry["file_name"])
        img = load_image_cached(path, self.cache_dir, self.cache_max_side)
        if img is None:
            raise FileNotFoundError(f"image not found or unreadable: {path}")
        h, w = img.shape[:2]
        boxes, labels = self._boxes_for(int(entry["id"])) if self.load_labels else (
            np.zeros((0, 4), np.float32),
            np.zeros((0,), np.int64),
        )
        # Annotations are in ORIGINAL pixel coordinates; a cached (downsized) image needs
        # the boxes scaled into its own frame, otherwise every box would sit outside the
        # picture and the assignment step would silently produce no positives.
        ow, oh = float(entry.get("width") or w), float(entry.get("height") or h)
        if boxes.size and (abs(w - ow) > 1 or abs(h - oh) > 1):
            boxes[:, [0, 2]] *= w / ow
            boxes[:, [1, 3]] *= h / oh

        if self.augment:
            img, boxes, labels = self._geometric(img, boxes, labels, w, h)
            img = self._photometric(img)

        padded, meta = letterbox(img, (self.input_size, self.input_size))
        if boxes.shape[0]:
            boxes = meta.to_network(boxes)
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, self.input_size)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, self.input_size)
            keep = (boxes[:, 2] - boxes[:, 0] > 1.0) & (boxes[:, 3] - boxes[:, 1] > 1.0)
            boxes, labels = boxes[keep], labels[keep]
        chw = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0
        return torch.from_numpy(chw), torch.from_numpy(boxes), torch.from_numpy(labels)

    # -- augmentation helpers ---------------------------------------------- #
    def _geometric(
        self, img: np.ndarray, boxes: np.ndarray, labels: np.ndarray, w: int, h: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Horizontal flip + random scale about the centre, applied to pixels, boxes, labels.

        Labels travel with the boxes through every geometric step; dropping a box without
        dropping its label (the bug this signature exists to prevent) silently shifts
        every subsequent label onto the wrong product.
        """
        if self.aug.hflip and self.rng.random() < 0.5:
            img = img[:, ::-1].copy()
            if boxes.size:
                x1 = boxes[:, 0].copy()
                boxes[:, 0] = w - boxes[:, 2]
                boxes[:, 2] = w - x1
        if self.aug.scale_jitter > 0 and boxes.size:
            s = 1.0 + float(self.rng.uniform(-self.aug.scale_jitter, self.aug.scale_jitter))
            if abs(s - 1.0) > 0.02:
                new_w, new_h = int(round(w * s)), int(round(h * s))
                img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR if s > 1 else cv2.INTER_AREA)
                boxes = boxes * s
                # Crop/pad back to the original canvas so the letterbox geometry is
                # unchanged across the batch (which keeps the collate trivial).
                canvas = np.full((h, w, 3), 114, dtype=np.uint8)
                ox = max(0, (new_w - w) // 2)
                oy = max(0, (new_h - h) // 2)
                src = img[oy : oy + h, ox : ox + w] if s > 1 else img
                canvas[: src.shape[0], : src.shape[1]] = src
                boxes[:, [0, 2]] -= (ox if s > 1 else 0)
                boxes[:, [1, 3]] -= (oy if s > 1 else 0)
                img = canvas
                keep = (boxes[:, 2] > 0) & (boxes[:, 3] > 0) & (boxes[:, 0] < w) & (boxes[:, 1] < h)
                boxes, labels = boxes[keep], labels[keep]
        return img, boxes, labels

    def _photometric(self, img: np.ndarray) -> np.ndarray:
        """Brightness/contrast/saturation jitter. Cheap, and shelves vary in lighting.

        Each transform is applied with probability 0.5 and a uniform factor, so the
        expected effect is identity: augmentation must widen the training distribution,
        not shift it (a systematic brightness offset would bias every prediction towards
        over- or under-exposed shelves).
        """
        aug = self.aug
        if aug.contrast > 0 and self.rng.random() < 0.5:
            img = np.clip(img.astype(np.float32) * float(self.rng.uniform(1 - aug.contrast, 1 + aug.contrast)), 0, 255).astype(np.uint8)
        if aug.saturation > 0 and self.rng.random() < 0.5:
            mean = float(img.mean())
            img = np.clip(
                (img.astype(np.float32) - mean) * float(self.rng.uniform(1 - aug.saturation, 1 + aug.saturation)) + mean,
                0, 255,
            ).astype(np.uint8)
        if aug.brightness > 0 and self.rng.random() < 0.3:
            img = np.clip(img.astype(np.float32) + float(self.rng.uniform(-aug.brightness, aug.brightness)) * 255.0, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(img)