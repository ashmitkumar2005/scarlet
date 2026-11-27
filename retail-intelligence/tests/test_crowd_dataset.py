"""MOT17 person ground truth: parsing, sequence loading, ROI counting, indices.

Purpose
    Pin the annotation rules the queue task's labels and ground-truth counts rest on:
    which rows of a MOT ``gt.txt`` survive the filters, how a sequence directory is
    read, how the GT count inside a polygon is produced, and how a person index
    round-trips through JSON.
Inputs
    Hand-written ``gt.txt``/``seqinfo.ini`` fixtures and tiny synthetic JPEGs in
    ``tmp_path``; no MOT17 download and no network.
Outputs
    Assertions only.
Callers
    ``make test``.
Verification
    This is the verification for ``tasks/queue/crowd_dataset.py``; the filters are
    checked against a fixture that contains one offending row per documented rule.
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
import torch

from retail_intel.tasks.queue.crowd_dataset import (
    ClipEvalSet,
    MotSequence,
    PersonFramesDataset,
    build_person_index,
    discover_sequences,
    load_clip,
    load_mot_sequence,
    load_person_index,
    parse_mot_gt,
)

FRAME_W, FRAME_H = 160, 120


# --------------------------------------------------------------------------- #
# gt.txt parsing
# --------------------------------------------------------------------------- #


def _write_gt(path, lines) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_parse_mot_gt_keeps_only_valid_rows(tmp_path):
    """One offending row per documented rule; exactly the valid rows survive.

    ``frame, id, x, y, w, h, conf, class, visibility``:
    a valid pedestrian, a 0.10-visibility box, a class-2 box, a conf-0 box and a
    1x1 px box all appear on frame 1, plus one valid box on frame 2.
    """
    gt_path = tmp_path / "gt" / "gt.txt"
    _write_gt(
        gt_path,
        [
            "1,1,10,20,30,60,1,1,0.90",     # kept
            "1,2,10,20,30,60,1,1,0.10",     # dropped: visibility below 0.25
            "1,3,10,20,30,60,1,2,0.90",     # dropped: not the person class
            "1,4,10,20,30,60,0,1,0.90",     # dropped: conf == 0
            "1,5,10,20,1,1,1,1,0.90",       # dropped: 1-pixel box
            "2,6,40,30,20,50,1,1,0.80",     # kept
        ],
    )
    frames = parse_mot_gt(gt_path)

    assert sorted(frames) == [1, 2], "frame numbers are 1-based keys and 0 is never present"
    assert frames[1].tolist() == [[10.0, 20.0, 40.0, 80.0]], "xywh -> xyxy conversion"
    assert frames[2].tolist() == [[40.0, 30.0, 60.0, 80.0]]
    assert frames[1].dtype == np.float32

    # A frame with no surviving box is absent rather than present-and-empty.
    assert 3 not in frames
    assert sum(len(v) for v in frames.values()) == 2


def test_parse_mot_gt_thresholds_are_inclusive_at_the_boundary(tmp_path):
    """Visibility exactly 0.25 is kept: the documented cut is ``vis < min``."""
    gt_path = tmp_path / "gt.txt"
    _write_gt(
        gt_path,
        [
            "1,1,0,0,10,10,1,1,0.25",       # kept (boundary)
            "1,2,0,0,10,10,1,1,0.249999",   # dropped
            "1,3,0,0,2,2,1,1,1.0",          # kept: 2x2 is above the 1-px cut
        ],
    )
    frames = parse_mot_gt(gt_path)
    assert frames[1].shape == (2, 4)


def test_parse_mot_gt_rejects_a_missing_file(tmp_path):
    """A missing annotation file is an error, not an empty sequence."""
    with pytest.raises(FileNotFoundError):
        parse_mot_gt(tmp_path / "nope.txt")


def test_parse_mot_gt_tolerates_short_and_blank_lines(tmp_path):
    """Header-less files with stray blanks/trailing commas parse without a crash."""
    gt_path = tmp_path / "gt.txt"
    gt_path.write_text("\n1,1,10,20,30,60,1,1,0.9,\n\n1,2,10\n", encoding="utf-8")
    frames = parse_mot_gt(gt_path)
    assert frames[1].tolist() == [[10.0, 20.0, 40.0, 80.0]]
    assert parse_mot_gt(gt_path).keys() == {1}


# --------------------------------------------------------------------------- #
# Sequence directory
# --------------------------------------------------------------------------- #


def _write_sequence(root, name="MOT17-99-FRCNN", frames=(1, 2, 3)) -> "MotSequence":
    """A minimal MOT sequence: seqinfo.ini + gt/gt.txt + img1/00000N.jpg."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "seqinfo.ini").write_text(
        "[Sequence]\n"
        f"name={name}\n"
        "imDir=img1\n"
        "frameRate=25\n"
        f"seqLength={len(frames)}\n"
        f"imWidth={FRAME_W}\n"
        f"imHeight={FRAME_H}\n",
        encoding="utf-8",
    )
    _write_gt(root / "gt" / "gt.txt", ["1,1,10,20,30,60,1,1,0.90", "2,2,40,30,20,50,1,1,0.80"])
    img_dir = root / "img1"
    img_dir.mkdir(exist_ok=True)
    for f in frames:
        cv2.imwrite(str(img_dir / f"{f:06d}.jpg"), np.full((FRAME_H, FRAME_W, 3), 70, np.uint8))
    return load_mot_sequence(root)


def test_load_mot_sequence_reads_name_fps_and_size(tmp_path):
    """seqinfo.ini drives fps/length/size; the frames come from ``img1/``."""
    seq = _write_sequence(tmp_path / "MOT17-99-FRCNN")
    assert seq.name == "MOT17-99-FRCNN"
    assert seq.fps == 25.0
    assert (seq.length, seq.width, seq.height) == (3, FRAME_W, FRAME_H)
    assert len(seq.frames) == 3
    assert [p.name for p in seq.frames] == ["000001.jpg", "000002.jpg", "000003.jpg"]
    assert seq.frame_path(2).name == "000002.jpg"
    assert sorted(seq.gt) == [1, 2]


def test_load_mot_sequence_falls_back_without_seqinfo(tmp_path):
    """No seqinfo.ini: the directory name, frame count and first image fill in."""
    root = tmp_path / "MOT17-01"
    (_write_sequence(root)).name  # write the fixture, then delete its metadata
    (root / "seqinfo.ini").unlink()
    seq = load_mot_sequence(root)
    assert seq.name == "MOT17-01"
    assert seq.fps == 30.0
    assert seq.length == 3
    assert (seq.width, seq.height) == (FRAME_W, FRAME_H)


def test_discover_sequences_sorts_and_requires_img1(tmp_path):
    """Only directories that look like sequences are returned, in sorted order."""
    _write_sequence(tmp_path / "MOT17-02-FRCNN", name="MOT17-02-FRCNN")
    _write_sequence(tmp_path / "MOT17-01-FRCNN", name="MOT17-01-FRCNN")
    (tmp_path / "MOT17-03-empty").mkdir()          # no img1/ -> not a sequence
    seqs = discover_sequences(tmp_path)
    assert [s.name for s in seqs] == ["MOT17-01-FRCNN", "MOT17-02-FRCNN"]


def test_count_in_roi_counts_bottom_centre_inside_a_polygon(tmp_path):
    """The GT count is the number of feet inside the polygon, per frame."""
    seq = _write_sequence(tmp_path / "MOT17-99-FRCNN")
    # GT feet: frame 1 -> (25, 80), frame 2 -> (50, 80).
    whole = np.asarray([[0.0, 0.0], [FRAME_W, 0.0], [FRAME_W, FRAME_H], [0.0, FRAME_H]], dtype=np.float32)
    right = np.asarray([[40.0, 0.0], [FRAME_W, 0.0], [FRAME_W, FRAME_H], [40.0, FRAME_H]], dtype=np.float32)

    assert seq.count_in_roi(whole) == {1: 1, 2: 1}
    assert seq.count_in_roi(right) == {1: 0, 2: 1}

    # The anchor decides the answer, and the counting is the same geometry as the ROI.
    centre_anchor = seq.count_in_roi(whole, anchor="center")
    assert centre_anchor == {1: 1, 2: 1}
    top_anchor = seq.count_in_roi(whole, anchor="top_center")
    assert top_anchor == {1: 1, 2: 1}
    tight = np.asarray([[0.0, 0.0], [FRAME_W, 0.0], [FRAME_W, 40.0], [0.0, 40.0]], dtype=np.float32)
    assert seq.count_in_roi(tight) == {1: 0, 2: 0}          # only heads are inside that band


# --------------------------------------------------------------------------- #
# Person index + frame dataset
# --------------------------------------------------------------------------- #


def test_build_and_load_person_index_round_trip(tmp_path):
    """The index is JSON with absolute frame paths and xyxy boxes, and reloads."""
    seq = _write_sequence(tmp_path / "MOT17-99-FRCNN")
    out = tmp_path / "index" / "det_train.json"
    path = build_person_index([seq], out)
    assert path == str(out)
    raw = json.loads(out.read_text(encoding="utf-8"))
    assert raw["n"] == 2
    assert raw["items"][0][0].endswith("000001.jpg")
    assert raw["items"][0][1] == [[10.0, 20.0, 40.0, 80.0]]

    items = load_person_index(path)
    assert len(items) == 2
    assert items[0][0] == raw["items"][0][0]
    assert items[0][1].tolist() == [[10.0, 20.0, 40.0, 80.0]]
    assert items[0][1].dtype == np.float32

    # A stride skips frames; a limit caps the number of items.
    strided = load_person_index(build_person_index([seq], tmp_path / "s.json", frame_stride=2))
    assert [p for p, _ in strided] == [items[0][0]]
    assert strided[0][1].tolist() == items[0][1].tolist()
    assert len(load_person_index(build_person_index([seq], tmp_path / "l.json", limit=1))) == 1

    # Frames without GT boxes contribute nothing to the index.
    assert len(items) == len(seq.gt)


def test_person_frames_dataset_returns_chw_image_and_network_boxes(tmp_path):
    """(3, H, W) float32 plus letterboxed boxes, with augmentation off."""
    seq = _write_sequence(tmp_path / "MOT17-99-FRCNN")
    items = load_person_index(build_person_index([seq], tmp_path / "idx.json"))
    ds = PersonFramesDataset(items, input_size=320, augment=False)
    assert len(ds) == 2

    image, boxes, labels = ds[0]
    assert image.shape == (3, 320, 320) and image.dtype == torch.float32
    assert float(image.min()) >= 0.0 and float(image.max()) <= 1.0
    assert boxes.shape == (1, 4) and boxes.dtype == torch.float32
    assert labels.tolist() == [0]
    arr = boxes.numpy()
    assert arr.min() >= 0.0 and arr.max() <= 320.0
    # 160x120 letterboxed into 320x320: scale 2.0, 40 px of vertical padding.
    assert arr[0, 0] == pytest.approx(20.0, abs=1.0)
    assert arr[0, 1] == pytest.approx(80.0, abs=1.0)

    # Deterministic without augmentation.
    image2, boxes2, labels2 = ds[0]
    assert torch.equal(image, image2) and torch.equal(boxes, boxes2) and torch.equal(labels, labels2)


def test_person_frames_dataset_survives_a_missing_frame(tmp_path):
    """A frame that cannot be decoded falls through to its neighbour, not to a crash."""
    seq = _write_sequence(tmp_path / "MOT17-99-FRCNN")
    items = load_person_index(build_person_index([seq], tmp_path / "idx.json"))
    missing = tmp_path / "gone.jpg"
    ds = PersonFramesDataset([(str(missing), np.zeros((0, 4), np.float32))] + items, input_size=320, augment=False)
    image, boxes, _ = ds[0]
    assert image.shape == (3, 320, 320)
    assert boxes.shape == (1, 4)


def test_person_frames_dataset_augmentation_is_seeded(tmp_path):
    """augment=True changes pixels, but the same seed reproduces them exactly."""
    seq = _write_sequence(tmp_path / "MOT17-99-FRCNN")
    items = load_person_index(build_person_index([seq], tmp_path / "idx.json"))
    a = PersonFramesDataset(items, input_size=320, augment=True, seed=5)
    b = PersonFramesDataset(items, input_size=320, augment=True, seed=5)
    assert torch.equal(a[0][0], b[0][0])
    assert torch.equal(a[1][0], b[1][0])
    boxes = a[1][1].numpy()
    assert boxes.size == 0 or (boxes.min() >= 0.0 and boxes.max() <= 320.0)


# --------------------------------------------------------------------------- #
# Clip descriptions
# --------------------------------------------------------------------------- #


def test_clip_eval_set_and_load_clip(tmp_path):
    """A clip description round-trips and reports its summary numbers."""
    frames = [str(tmp_path / f"{i:06d}.jpg") for i in range(1, 4)]
    payload = {
        "name": "clip_a",
        "frames": frames,
        "gt_counts": [1, 2, 3],
        "roi_polygon": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
        "frame_size": [FRAME_W, FRAME_H],
        "fps": 12.5,
        "source": "unit-test",
    }
    path = tmp_path / "clip.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    clip = load_clip(path)

    assert isinstance(clip, ClipEvalSet)
    assert clip.name == "clip_a" and clip.frames == frames
    assert clip.gt_counts == [1, 2, 3]
    assert clip.frame_size == (FRAME_W, FRAME_H)
    assert clip.fps == 12.5 and clip.source == "unit-test"
    assert len(clip) == 3
    summary = clip.as_dict()
    assert summary["n_frames"] == 3 and summary["gt_mean_count"] == 2.0 and summary["gt_max_count"] == 3
