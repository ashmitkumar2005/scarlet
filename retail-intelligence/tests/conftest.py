"""Shared pytest fixtures.

Purpose
    Keep every test hermetic and fast: synthetic images instead of dataset files, tiny
    models instead of trained checkpoints, temp directories instead of the repo's
    data/. Tests that genuinely need the real artefacts (the trained ONNX models, the
    sample clip) request them explicitly and skip when they are absent.

Inputs
    none (pytest discovery).

Outputs
    Fixtures: ``repo_root``, ``cfg``, ``shelf_cfg``, ``queue_cfg``, ``blank_frame``,
    ``shelf_frame``, ``synthetic_boxes``, ``tiny_model``, ``tiny_onnx_path``,
    ``stub_shelf_detector``, ``stub_queue_detector``, ``sample_clip``.

Callers
    every test module in tests/.

Verification
    ``pytest --collect-only`` lists them; a missing dataset makes the dependent tests
    skip with an explicit reason rather than fail.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from retail_intel.config import Config, QueueCfg, ShelfCfg, load_config  # noqa: E402
from retail_intel.models.base import Detector, DetectorSpec  # noqa: E402
from retail_intel.models.postprocess import Detections  # noqa: E402


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Absolute path to the repository root."""
    return REPO_ROOT


@pytest.fixture(scope="session")
def cfg() -> Config:
    """The dev config, loaded from the real file (so tests catch config drift)."""
    return load_config(str(REPO_ROOT / "configs" / "device_dev.yaml"))


@pytest.fixture()
def shelf_cfg() -> ShelfCfg:
    """Shelf thresholds with a small min-row size so tiny synthetic frames work."""
    return ShelfCfg(
        row_band_frac=0.55,
        min_row_boxes=3,
        occupancy_pad_px=2,
        gap_min_width_frac=0.75,
        gap_max_width_frac=6.0,
        min_gap_height_frac=0.25,
        gap_nms_iou=0.45,
        max_gaps=24,
        holdout_frac=0.2,
        holdout_min_cluster_boxes=1,
        holdout_dilate_px=3,
        erase_pixels=True,
        gap_min_area_frac=0.35,
    )


@pytest.fixture()
def queue_cfg() -> QueueCfg:
    """Queue config with a 3-frame window so smoothing maths is hand-checkable."""
    return QueueCfg(
        smooth_window=3,
        min_hits=2,
        max_age=5,
        iou_match_thresh=0.3,
        anchor="bottom_center",
        service_rate_per_min=4.0,
        arrival_window_s=10,
        min_lambda_samples=2,
        wait_cap_min=45.0,
    )


@pytest.fixture()
def blank_frame() -> np.ndarray:
    """A 240x320 plain grey BGR frame."""
    return np.full((240, 320, 3), 128, dtype=np.uint8)


@pytest.fixture()
def shelf_frame() -> np.ndarray:
    """A synthetic shelf: two rows of coloured product blocks, one obvious hole."""
    img = np.full((240, 320, 3), 40, dtype=np.uint8)
    rng = np.random.default_rng(0)
    boxes: List[Tuple[int, int, int, int]] = []
    for row, y in enumerate((40, 140)):
        x = 20
        for slot in range(8):
            if row == 0 and slot in (3, 4):     # the hole
                x += 34
                continue
            w, h = 30, 60
            colour = tuple(int(c) for c in rng.integers(60, 240, size=3))
            img[y : y + h, x : x + w] = colour
            boxes.append((x, y, x + w, y + h))
            x += 34
    return img


@pytest.fixture()
def synthetic_boxes() -> np.ndarray:
    """Two rows of eight boxes on a 320x240 canvas with a two-slot hole in row 0."""
    out: List[List[float]] = []
    for row, y in enumerate((40.0, 140.0)):
        x = 20.0
        for slot in range(8):
            if row == 0 and slot in (3, 4):
                x += 34.0
                continue
            out.append([x, y, x + 30.0, y + 60.0])
            x += 34.0
    return np.asarray(out, dtype=np.float32)


class StubDetector(Detector):
    """Deterministic detector that returns a scripted set of boxes per call.

    Used by the pipeline/API tests so they exercise the real pipeline code (ROI, gap
    detection, tracking, scheduling, JSON schema) without depending on a trained
    checkpoint. Each call returns the next script from ``script``, repeating the last.
    """

    def __init__(self, spec: DetectorSpec, script: List[Tuple[np.ndarray, np.ndarray]]):
        super().__init__(spec)
        self.script = script
        self.calls = 0

    def _run(self, blob: np.ndarray):  # noqa: D401 - see Detector._run
        raise NotImplementedError("stub detector overrides infer_frame directly")

    def infer_frame(self, frame_bgr: np.ndarray):
        """Return scripted boxes in the frame's own pixel space."""
        from retail_intel.io.image_ops import LetterboxMeta

        boxes, scores = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        h, w = frame_bgr.shape[:2]
        meta = LetterboxMeta(orig_w=w, orig_h=h, net_w=self.input_size, net_h=self.input_size, ratio=1.0, pad_x=0.0, pad_y=0.0)
        return Detections(boxes=boxes.copy(), scores=scores.copy(), classes=np.zeros(len(boxes), np.int64)), meta

    def close(self) -> None:
        """No resources held."""
        return None


@pytest.fixture()
def stub_shelf_detector(shelf_frame: np.ndarray) -> StubDetector:
    """Shelf detector stub scripted with the boxes of the synthetic shelf."""
    boxes = np.asarray(
        [
            [20, 40, 50, 100], [54, 40, 84, 100], [88, 40, 118, 100],
            [156, 40, 186, 100], [190, 40, 220, 100], [224, 40, 254, 100], [258, 40, 288, 100],
            [20, 140, 50, 200], [54, 140, 84, 200], [88, 140, 118, 200], [122, 140, 152, 200],
            [156, 140, 186, 200], [190, 140, 220, 200], [224, 140, 254, 200], [258, 140, 288, 200],
        ],
        dtype=np.float32,
    )
    spec = DetectorSpec(name="stub_shelf", weights="", input_size=320, classes=("product",),
                        score_thresh=0.3, max_dets=100)
    return StubDetector(spec, [(boxes, np.full(len(boxes), 0.9, dtype=np.float32))])


@pytest.fixture()
def blind_queue_detector() -> StubDetector:
    """A queue detector that never detects anyone: 'no people' -> count 0, not garbage."""
    spec = DetectorSpec(name="stub_blind", weights="", input_size=320, classes=("person",),
                        score_thresh=0.3, max_dets=10)
    empty = (np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32))
    return StubDetector(spec, [empty])


@pytest.fixture()
def stub_queue_detector() -> StubDetector:
    """Queue detector stub: one person walking into the ROI, then a second one."""
    frames = []
    for step in range(40):
        x = 30 + step * 8.0
        boxes = np.asarray([[x, 60, x + 30, 180], [200 - step * 2.0, 70, 230 - step * 2.0, 190]], dtype=np.float32)
        frames.append((boxes, np.asarray([0.9, 0.85], dtype=np.float32)))
    spec = DetectorSpec(name="stub_queue", weights="", input_size=320, classes=("person",),
                        score_thresh=0.3, max_dets=50)
    return StubDetector(spec, frames)


@pytest.fixture(scope="session")
def tiny_model():
    """A 3-level TinyDet at width 0.25 for architecture/export tests."""
    from retail_intel.models.arch import TinyDet, TinyDetConfig

    return TinyDet(TinyDetConfig(num_classes=1, width_mult=0.25, depth=(1, 1, 1)))


@pytest.fixture(scope="session")
def tiny_onnx(tmp_path_factory, tiny_model) -> str:
    """Exported FP32 ONNX of ``tiny_model`` at 320x320 (skips if onnx is unavailable)."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from retail_intel.models.export import export_onnx

    out = tmp_path_factory.mktemp("onnx") / "tiny.fp32.onnx"
    return export_onnx(tiny_model, str(out), input_size=320)


@pytest.fixture(scope="session")
def sample_clip(repo_root: Path) -> Path:
    """The bundled offline sample clip (skips the test if it has not been built)."""
    path = repo_root / "data" / "samples" / "shelf_queue_sample.mp4"
    if not path.exists():
        pytest.skip("sample clip missing; run `python scripts/make_sample_clip.py` or `make demo`")
    return path


@pytest.fixture()
def any_clip(tmp_path: Path, shelf_frame: np.ndarray) -> Path:
    """A short clip: the bundled sample when it exists, else a synthetic 24-frame mp4.

    The fallback keeps the pipeline, API and privacy tests runnable on a fresh checkout
    that has not built the sample clip yet — those tests are about the code path, not
    about the dataset.
    """
    bundled = REPO_ROOT / "data" / "samples" / "shelf_queue_sample.mp4"
    if bundled.exists():
        return bundled
    from retail_intel.io.video_source import make_sample_clip

    frames = []
    for i in range(24):
        frame = shelf_frame.copy()
        frame[:, : min(frame.shape[1], i * 8)] //= 2      # a moving front so frames differ
        frames.append(frame)
    out = tmp_path / "synthetic_clip.mp4"
    make_sample_clip(np.stack(frames), str(out), fps=12.0)
    return out


@pytest.fixture(scope="session")
def has_models(repo_root: Path) -> bool:
    """True when both exported model families exist (enables the integration tests)."""
    return all(
        (repo_root / rel).exists()
        for rel in ("artifacts/shelf/tinydet_shelf.int8.onnx", "artifacts/queue/tinydet_queue.int8.onnx")
    )
