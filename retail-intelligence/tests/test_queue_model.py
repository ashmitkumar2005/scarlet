"""Queue evaluation: per-clip MAE/RMSE and the frame-weighted pooling.

Purpose
    Prove ``evaluate_clip`` turns detections + ROI + tracker into the documented error
    dict, and that ``evaluate_queue`` pools per-clip errors by frame count rather than
    averaging per-clip means.
Inputs
    Two synthetic clips (a clip json plus tiny JPEG frames) in ``tmp_path`` and stub
    detectors that place an exact number of people inside the clip ROI.
Outputs
    Assertions only.
Callers
    ``make test``.
Verification
    This is the verification for the evaluation half of ``tasks/queue/queue_model.py``.
    The counts are exact by construction, so MAE is hand-checkable rather than fitted.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Sequence, Tuple

import cv2
import numpy as np
import pytest

from retail_intel.io.image_ops import LetterboxMeta
from retail_intel.models import registry
from retail_intel.models.base import Detector, DetectorSpec
from retail_intel.models.postprocess import Detections
from retail_intel.tasks.queue.queue_model import evaluate_clip, evaluate_queue

FRAME_W, FRAME_H = 160, 120
# A lane occupying the middle of the frame; every synthetic person stands inside it.
ROI_POLYGON = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]
FEET_Y = 100.0


class ScriptedDetector(Detector):
    """Deterministic detector replaying one scripted person-box set per call."""

    def __init__(self, script: Sequence[Tuple[np.ndarray, np.ndarray]], classes=("person",)):
        spec = DetectorSpec(
            name="scripted_queue",
            weights="",
            input_size=320,
            classes=tuple(classes),
            score_thresh=0.3,
            max_dets=64,
        )
        super().__init__(spec)
        self.script = list(script)
        self.calls = 0

    def _run(self, blob: np.ndarray):  # noqa: D401 - unused, see infer_frame
        raise NotImplementedError("scripted detector overrides infer_frame")

    def infer_frame(self, frame_bgr: np.ndarray):
        """Return the next scripted boxes in original frame pixels."""
        boxes, scores = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        h, w = frame_bgr.shape[:2]
        meta = LetterboxMeta(
            orig_w=w, orig_h=h, net_w=self.input_size, net_h=self.input_size, ratio=1.0, pad_x=0.0, pad_y=0.0
        )
        return Detections(boxes=boxes.copy(), scores=scores.copy(), classes=np.zeros(len(boxes), np.int64)), meta

    def close(self) -> None:
        """Nothing to release."""
        return None


def _people(n: int) -> np.ndarray:
    """``n`` non-overlapping standing people whose feet are inside the ROI."""
    centres = (40.0, 70.0, 100.0, 130.0)
    return np.asarray([[x - 10.0, FEET_Y - 50.0, x + 10.0, FEET_Y] for x in centres[:n]], dtype=np.float32)


def _write_clip(root: Path, name: str, n_frames: int, gt_counts: Sequence[int]) -> Path:
    """Write a clip description plus its JPEG frames; returns the clip json path."""
    frame_dir = root / name
    frame_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for i in range(n_frames):
        path = frame_dir / f"{i + 1:06d}.jpg"
        cv2.imwrite(str(path), np.full((FRAME_H, FRAME_W, 3), 60 + i, dtype=np.uint8))
        frames.append(str(path))
    payload = {
        "name": name,
        "frames": frames,
        "gt_counts": list(gt_counts),
        "roi_polygon": ROI_POLYGON,
        "frame_size": [FRAME_W, FRAME_H],
        "fps": 10.0,
        "source": "unit-test",
    }
    path = root / f"{name}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.fixture()
def queue_cfg_fast(queue_cfg):
    """Queue config that confirms a track on its first hit.

    With ``min_hits > 1`` the tracker confirms a person one frame late, so the smoothed
    count trails the true count during the warm-up and a *correct* detector would score
    MAE > 0. Confirmation warm-up is a separate, already-covered behaviour (see
    ``tests/test_tracker.py``); this file measures the error maths, so it is turned off.
    """
    return replace(queue_cfg, min_hits=1)


# --------------------------------------------------------------------------- #
# Per-clip evaluation
# --------------------------------------------------------------------------- #


def test_evaluate_clip_with_exact_counts_gives_zero_error(tmp_path, cfg, queue_cfg_fast):
    """A stub placing exactly the GT number of people inside the ROI scores MAE 0."""
    cfg = replace(cfg, queue=queue_cfg_fast)
    clip_path = _write_clip(tmp_path, "clip_exact", 6, [2] * 6)

    from retail_intel.tasks.queue.crowd_dataset import load_clip

    clip = load_clip(clip_path)
    detector = ScriptedDetector([(_people(2), np.full(2, 0.9, dtype=np.float32))])
    try:
        result = evaluate_clip(cfg, detector, clip)
    finally:
        detector.close()

    assert {"tracked", "detector_only", "mae", "rmse", "n_frames"} <= set(result)
    assert result["clip"] == "clip_exact"
    assert result["n_frames"] == 6 and detector.calls == 6
    assert result["mae"] == 0.0 and result["rmse"] == 0.0
    assert result["tracked"]["n"] == 6
    assert result["tracked"]["max_abs_err"] == 0.0
    assert result["detector_only"]["mae"] == 0.0
    assert result["fps_of_clip"] == 10.0
    assert "MOT17" in result["label_provenance"]


def test_evaluate_clip_off_by_one_raises_the_error(tmp_path, cfg, queue_cfg_fast):
    """One extra person in every frame is exactly MAE 1.0 and RMSE 1.0."""
    cfg = replace(cfg, queue=queue_cfg_fast)
    from retail_intel.tasks.queue.crowd_dataset import load_clip

    clip = load_clip(_write_clip(tmp_path, "clip_offbyone", 6, [2] * 6))
    detector = ScriptedDetector([(_people(3), np.full(3, 0.9, dtype=np.float32))])
    try:
        result = evaluate_clip(cfg, detector, clip)
    finally:
        detector.close()

    assert result["mae"] == 1.0
    assert result["rmse"] == 1.0
    assert result["tracked"]["bias"] == 1.0
    assert result["tracked"]["max_abs_err"] == 1.0
    assert result["detector_only"]["mae"] == 1.0


def test_evaluate_clip_counts_only_people_inside_the_roi(tmp_path, cfg, queue_cfg_fast):
    """A person standing outside the polygon is not counted, so the MAE stays right."""
    cfg = replace(cfg, queue=queue_cfg_fast)
    from retail_intel.tasks.queue.crowd_dataset import load_clip

    clip = load_clip(_write_clip(tmp_path, "clip_roi", 4, [1] * 4))
    inside = _people(1)
    outside = np.asarray([[2.0, 40.0, 20.0, 90.0]], dtype=np.float32)     # feet x=11, left of the ROI
    boxes = np.vstack([inside, outside])
    detector = ScriptedDetector([(boxes, np.asarray([0.9, 0.9], dtype=np.float32))])
    try:
        result = evaluate_clip(cfg, detector, clip)
    finally:
        detector.close()

    assert result["mae"] == 0.0
    assert result["detector_only"]["mae"] == 0.0
    assert result["n_frames"] == 4


def test_evaluate_clip_honours_the_frame_limit(tmp_path, cfg, queue_cfg_fast):
    """``limit`` stops after N decoded frames and reports that many."""
    cfg = replace(cfg, queue=queue_cfg_fast)
    from retail_intel.tasks.queue.crowd_dataset import load_clip

    clip = load_clip(_write_clip(tmp_path, "clip_limit", 6, [2] * 6))
    detector = ScriptedDetector([(_people(2), np.full(2, 0.9, dtype=np.float32))])
    try:
        result = evaluate_clip(cfg, detector, clip, limit=3)
    finally:
        detector.close()
    assert result["n_frames"] == 3
    assert detector.calls == 3
    assert result["mae"] == 0.0


# --------------------------------------------------------------------------- #
# Cross-clip pooling
# --------------------------------------------------------------------------- #


def test_evaluate_queue_pools_errors_by_frame_count(tmp_path, cfg, queue_cfg_fast, monkeypatch):
    """Pooled MAE is the frame-weighted mean of the per-clip MAEs, not their average.

    Clip A: 4 frames, GT 2, detector 2 -> MAE 0. Clip B: 6 frames, GT 4, detector 2
    -> MAE 2. The unweighted mean would be 1.0; the frame-weighted mean is
    (0*4 + 2*6) / 10 = 1.2.
    """
    cfg = replace(cfg, queue=queue_cfg_fast, paths=replace(cfg.paths, processed_dir=str(tmp_path)))
    clips_dir = tmp_path / "queue_clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    _write_clip(clips_dir, "clip_a", 4, [2] * 4)
    _write_clip(clips_dir, "clip_b", 6, [4] * 6)

    detector = ScriptedDetector([(_people(2), np.full(2, 0.9, dtype=np.float32))])
    monkeypatch.setattr(registry, "build_detector", lambda *a, **k: detector)

    result = evaluate_queue(cfg)

    assert {"clips", "pooled", "detector"} <= set(result)
    assert [c["clip"] for c in result["clips"]] == ["clip_a", "clip_b"]
    assert [c["mae"] for c in result["clips"]] == [0.0, 2.0]
    assert [c["n_frames"] for c in result["clips"]] == [4, 6]

    pooled = result["pooled"]
    assert pooled["n_clips"] == 2 and pooled["n_frames"] == 10
    assert pooled["mae"] == pytest.approx(1.2)
    assert pooled["mae"] != pytest.approx(1.0), "pooling must not be a per-clip mean"
    assert pooled["detector_only_mae"] == pytest.approx(1.2)

    weights = np.asarray([c["n_frames"] for c in result["clips"]], dtype=np.float64)
    expect = float(np.average([c["mae"] for c in result["clips"]], weights=weights))
    assert pooled["mae"] == pytest.approx(round(expect, 4))
    expect_rmse = float(np.sqrt(np.average([c["rmse"] ** 2 for c in result["clips"]], weights=weights)))
    assert pooled["rmse"] == pytest.approx(round(expect_rmse, 4))


def test_evaluate_queue_without_any_clip_is_an_explicit_error(tmp_path, cfg, monkeypatch):
    """No clip descriptions: a FileNotFoundError naming the directory, not a silent 0."""
    cfg = replace(cfg, paths=replace(cfg.paths, processed_dir=str(tmp_path)))
    monkeypatch.setattr(registry, "build_detector", lambda *a, **k: ScriptedDetector([]))
    with pytest.raises(FileNotFoundError):
        evaluate_queue(cfg)