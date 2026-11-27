"""The one contract both detector backends must satisfy.

Purpose
    The pipeline, the tasks and the benchmarks only ever talk to :class:`Detector`, so
    the guarantee "torch today, onnxruntime on the device, same boxes" has to be
    executable: same head outputs and same detections from both backends on the same
    blob, an idempotent ``warmup``, a ``close`` that survives being called twice, the
    letterbox inverse mapping in ``infer_frame``, class-wise suppression of duplicates,
    and the decode arithmetic itself against a hand-computed number.
Inputs
    The session ``tiny_model`` exported to FP32 ONNX at 192x192 (see ``PARITY_SIZE``), a
    random blob of the same size, a 320x240 grey frame, and a scripted in-memory
    :class:`Detector` for the geometry and decode checks.
Outputs
    Assertions only.
Callers
    ``make test``.
Verification
    This *is* the verification for ``models/base.py`` and the parity half of
    ``models/detector_torch.py`` / ``models/detector_onnx.py``.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from retail_intel.models.arch import BOX_SCALE
from retail_intel.models.base import Detector, DetectorSpec
from retail_intel.models.detector_torch import TorchDetector, build_model, detection_collate
from retail_intel.models.postprocess import Detections, class_wise_nms, decode_predictions, sigmoid

INPUT = 256
#: Size used by the two-backend parity tests. A 192x192 input gives a 24x24 stride-8
#: grid, i.e. 576 cells, below the decoder's per-level top-k of 1000. At 256 the grid is
#: 1024 cells, the decoder keeps the best 1000 by objectness score, and an untrained
#: model's objectness scores are a 1e-4-wide plateau around the 0.01 prior - so which
#: 24 cells get cut is decided by float noise, not by the numerics under test.
PARITY_SIZE = 192
STRIDES = (8, 16, 32)


def _spec(weights: str = "", **overrides) -> DetectorSpec:
    """Spec used by the contract tests: the single-class shape every configured task has.

    ``num_classes`` is ``len(classes)`` = 1, which is what the registry builds from
    ``model.<task>.classes``; the decoder must accept the 5-channel head that
    ``TinyDet`` emits for it (see ``test_single_class_spec_decodes_a_five_channel_head``).
    """
    fields = {
        "name": "tiny",
        "weights": weights,
        "input_size": INPUT,
        "classes": ("product",),
        "num_threads": 2,
        "score_thresh": 0.3,
        "iou_thresh": 1.0,
        "max_dets": 10_000,
        "strides": STRIDES,
    }
    fields.update(overrides)
    return DetectorSpec(**fields)


@pytest.fixture()
def capped_threads():
    """Pin intra-op threads to 2 for the heavy loops and restore them afterwards.

    Torch defaults to ``cpu_count - 1`` threads. On a box that is also running a dozen
    other test suites that oversubscribes hard: the same 10 training steps measured
    0.64 s with 2 threads and 53.8 s with 12.
    """
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


class ScriptedDetector(Detector):
    """Detector whose ``_run`` returns fixed head tensors: exact geometry, no model."""

    def __init__(self, spec: DetectorSpec, levels):
        super().__init__(spec)
        self.levels = levels
        self.calls = 0

    def _run(self, blob: np.ndarray):
        self.calls += 1
        return self.levels

    def close(self) -> None:
        """Nothing to release."""
        return None


def _logit(probability: float) -> float:
    """Inverse sigmoid, clamped the way the decoder clamps its own parameterisation."""
    p = min(max(probability, 1e-4), 1.0 - 1e-4)
    return float(np.log(p / (1.0 - p)))


def _single_cell_heads(cell=(15, 15), centre=(128.0, 128.0)):
    """Heads with exactly one confident cell, whose box centre is ``centre`` in net space.

    Cell ``(i, j)`` of level 0 sits at ``((j + 0.5) * 8, (i + 0.5) * 8)``; a half-extent
    is ``sigmoid(raw) * stride * BOX_SCALE = sigmoid(raw) * 64`` px. The box centre is
    ``cell_centre + (right - left) / 2``, so a 32 px left distance (logit 0) and a
    slightly larger right distance re-centre the box on ``centre``.
    """
    i, j = cell
    cx, cy = (j + 0.5) * 8.0, (i + 0.5) * 8.0
    half = 0.5 * (8 * BOX_SCALE)                       # sigmoid(0) * 64 = 32 px
    right = half + 2.0 * (centre[0] - cx)
    bottom = half + 2.0 * (centre[1] - cy)

    head = np.full((1, 5, 32, 32), -10.0, dtype=np.float32)
    head[0, 4, i, j] = 10.0
    head[0, 0, i, j] = _logit(half / (8 * BOX_SCALE))   # left
    head[0, 1, i, j] = _logit(half / (8 * BOX_SCALE))   # top
    head[0, 2, i, j] = _logit(right / (8 * BOX_SCALE))  # right
    head[0, 3, i, j] = _logit(bottom / (8 * BOX_SCALE))  # bottom
    return [
        head,
        np.full((1, 5, 16, 16), -10.0, dtype=np.float32),
        np.full((1, 5, 8, 8), -10.0, dtype=np.float32),
    ]


@pytest.fixture(scope="module")
def onnx_path(tmp_path_factory, tiny_model) -> str:
    """FP32 graph of the session tiny model, exported once at 256x256."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from retail_intel.models.export import export_onnx

    return export_onnx(tiny_model, str(tmp_path_factory.mktemp("contract") / "tiny.onnx"), input_size=PARITY_SIZE)


@pytest.fixture(scope="module")
def backends(onnx_path, tiny_model):
    """``(torch_detector, onnx_detector, blob)``: one model, one graph, one input.

    ``score_thresh=0.0`` keeps every cell (576 + 144 + 36 candidates) so the candidate
    count is a property of the graph rather than of the weights: the session model is not
    seeded, and any threshold inside the weight-dependent score distribution would make
    the comparison flaky.
    """
    from retail_intel.models.detector_onnx import OnnxDetector

    blob = np.random.default_rng(7).random((1, 3, PARITY_SIZE, PARITY_SIZE)).astype(np.float32)
    spec = dict(input_size=PARITY_SIZE, score_thresh=0.0, iou_thresh=1.0, max_dets=10_000)
    torch_detector = TorchDetector(_spec(weights=onnx_path, **spec), model=tiny_model)
    onnx_detector = OnnxDetector(_spec(weights=onnx_path, **spec))
    yield torch_detector, onnx_detector, blob
    onnx_detector.close()
    torch_detector.close()


def test_backends_return_the_same_detections_within_1e_3(backends, capped_threads):
    """FP32 ONNX vs torch: identical head tensors and identical decoded detections.

    Suppression is disabled (``iou_thresh=1.0``) and ``max_dets`` is raised so the
    comparison covers the whole candidate set, and the sets are matched
    order-independently: with an untrained model every stride-8 box is the same
    prior-sized square on an 8-px lattice, so dozens of them share a corner to within
    1e-6 and any sort is decided by the tie-break rather than by the numerics.
    """
    torch_detector, onnx_detector, blob = backends

    torch_heads = torch_detector._run(blob)
    onnx_heads = onnx_detector._run(blob)
    assert len(torch_heads) == len(onnx_heads) == 3
    for t, o in zip(torch_heads, onnx_heads):
        assert t.shape == o.shape
        assert np.abs(t - o).max() < 1e-3

    det_torch = torch_detector.infer(blob)
    det_onnx = onnx_detector.infer(blob)
    assert det_torch.raw_count == det_onnx.raw_count > 0
    assert len(det_torch) == len(det_onnx), (len(det_torch), len(det_onnx))

    # Equal counts plus "every box has a partner within 1e-3 in both directions" is the
    # order-independent form of "the same detections".
    gap = np.abs(det_torch.boxes[:, None, :] - det_onnx.boxes[None, :, :]).max(axis=2)
    assert gap.min(axis=1).max() < 1e-3, f"unmatched torch box, deviation {gap.min(axis=1).max():.2e}"
    assert gap.min(axis=0).max() < 1e-3, f"unmatched onnx box, deviation {gap.min(axis=0).max():.2e}"
    assert np.allclose(np.sort(det_torch.scores), np.sort(det_onnx.scores), atol=1e-3)
    assert np.array_equal(det_torch.classes, det_onnx.classes)
    assert det_torch.meta["precision"] == det_onnx.meta["precision"] == "fp32"


def test_warmup_is_idempotent_and_sets_the_flag(backends, capped_threads):
    """``warmup`` may be called any number of times and only ever sets ``_warmed``."""
    torch_detector, onnx_detector, blob = backends
    for detector in (torch_detector, onnx_detector):
        detector._warmed = False
        assert detector.info()["warmed"] is False
        detector.warmup(1)
        assert detector._warmed is True
        detector.warmup(1)
        assert detector._warmed is True
        assert detector.info()["warmed"] is True

    scripted = ScriptedDetector(_spec(), _single_cell_heads())
    assert scripted._warmed is False
    scripted.warmup(2)
    scripted.warmup(2)
    assert scripted.calls == 4, "warmup must run the graph once per iteration, both times"
    assert scripted._warmed is True


def test_infer_frame_maps_a_centre_box_back_to_the_frame_centre(blank_frame):
    """A box at the letterbox centre lands on the original image centre within 1 px."""
    detector = ScriptedDetector(_spec(), _single_cell_heads())
    det, meta = detector.infer_frame(blank_frame)

    # 320x240 -> 256x256: scale 0.8, 256x192 content, 32 px of padding top and bottom.
    assert meta.ratio == pytest.approx(0.8)
    assert meta.pad_y == pytest.approx(32.0)
    assert meta.pad_x == pytest.approx(0.0)
    assert len(det) == 1

    centre_x = float(det.boxes[0, [0, 2]].mean())
    centre_y = float(det.boxes[0, [1, 3]].mean())
    assert centre_x == pytest.approx(blank_frame.shape[1] / 2, abs=1.0)
    assert centre_y == pytest.approx(blank_frame.shape[0] / 2, abs=1.0)
    assert det.boxes[0].tolist() == pytest.approx([115.0, 75.0, 205.0, 165.0], abs=1.0)

    # Everything stays inside the frame, not the padding.
    assert det.boxes[0, 0] >= 0.0 and det.boxes[0, 1] >= 0.0
    assert det.boxes[0, 2] <= blank_frame.shape[1] and det.boxes[0, 3] <= blank_frame.shape[0]


def test_class_wise_nms_removes_a_duplicate_box():
    """Two identical boxes of one class collapse to the higher-scoring one."""
    det = Detections(
        boxes=np.asarray([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0], [40.0, 40.0, 50.0, 50.0]], dtype=np.float32),
        scores=np.asarray([0.9, 0.5, 0.4], dtype=np.float32),
        classes=np.asarray([0, 0, 0], dtype=np.int64),
        raw_count=3,
    )
    kept = class_wise_nms(det, iou_thresh=0.5)
    assert len(kept) == 2
    assert kept.scores == pytest.approx(np.asarray([0.9, 0.4], dtype=np.float32), abs=1e-6)
    assert kept.boxes[0].tolist() == [0.0, 0.0, 10.0, 10.0]
    assert kept.raw_count == 3
    assert len(class_wise_nms(Detections())) == 0


def test_decode_predictions_matches_the_hand_computed_box():
    """One confident cell: box = cx/cy +- sigmoid(raw) * stride * BOX_SCALE, by hand."""
    head = np.full((1, 5, 4, 4), -10.0, dtype=np.float32)
    head[0, 4, 1, 2] = 8.0                      # objectness logit
    head[0, 0, 1, 2] = -1.0                     # left
    head[0, 1, 1, 2] = -2.0                     # top
    head[0, 2, 1, 2] = 0.5                      # right
    head[0, 3, 1, 2] = 1.5                      # bottom

    stride = 8
    cx = (2 + 0.5) * stride                     # cell (i=1, j=2)
    cy = (1 + 0.5) * stride
    scale = stride * BOX_SCALE
    expected = np.asarray(
        [
            cx - float(sigmoid(np.float32(-1.0))) * scale,
            cy - float(sigmoid(np.float32(-2.0))) * scale,
            cx + float(sigmoid(np.float32(0.5))) * scale,
            cy + float(sigmoid(np.float32(1.5))) * scale,
        ],
        dtype=np.float32,
    )

    det = decode_predictions([head], [stride], score_thresh=0.3, num_classes=None)
    assert len(det) == 1
    assert det.boxes[0] == pytest.approx(expected, abs=1e-3)
    assert float(det.scores[0]) == pytest.approx(float(sigmoid(np.float32(8.0))), abs=1e-3)
    assert det.classes.tolist() == [0]
    assert det.raw_count == 1

    # The single-class declaration must decode a 5-channel head to the same numbers.
    single = decode_predictions([head], [stride], score_thresh=0.3, num_classes=1)
    assert single.boxes == pytest.approx(det.boxes, abs=1e-6)
    assert single.scores == pytest.approx(det.scores, abs=1e-6)


def test_single_class_spec_decodes_a_five_channel_head():
    """``num_classes=1`` must decode a 5-channel head, not demand 5+1 channels.

    Regression guard: the decoder once computed ``c_expected = (num_classes or (c - 5))
    + 5``, i.e. 6 channels for a single-class model, while ``TinyDet`` skips the class
    branch entirely and emits 5. ``Detector.postprocess`` passes ``spec.num_classes``
    (= ``len(classes)`` = 1 for every configured task), so every ``infer()`` raised a
    channel mismatch.
    """
    spec = DetectorSpec(name="single", weights="", input_size=INPUT, classes=("product",),
                        score_thresh=0.3)
    assert spec.num_classes == 1
    det, meta = ScriptedDetector(spec, _single_cell_heads()).infer_frame(
        np.full((240, 320, 3), 128, dtype=np.uint8)
    )
    assert len(det) == 1
    assert meta.net_w == INPUT
    assert det.classes.tolist() == [0]


def test_close_can_be_called_twice(onnx_path, tiny_model):
    """Teardown paths (context manager + pytest finaliser) must not raise on a repeat."""
    from retail_intel.models.detector_onnx import OnnxDetector

    parity_spec = dict(weights=onnx_path, input_size=PARITY_SIZE)
    for detector in (TorchDetector(_spec(**parity_spec), model=tiny_model), OnnxDetector(_spec(**parity_spec))):
        detector.close()
        detector.close()
        assert detector._warmed is False


def test_timing_and_info_fields_are_reported(backends, capped_threads):
    """``infer`` fills the timing split and ``info`` names the backend."""
    torch_detector, _, blob = backends
    torch_detector.infer(blob)
    timing = torch_detector.last_timing.as_dict()
    assert set(timing) == {"preprocess_ms", "inference_ms", "postprocess_ms", "total_ms"}
    assert timing["inference_ms"] > 0.0
    assert timing["total_ms"] == pytest.approx(
        timing["preprocess_ms"] + timing["inference_ms"] + timing["postprocess_ms"], abs=1e-2
    )
    info = torch_detector.info()
    assert info["backend"] == "torch"
    assert info["input_size"] == PARITY_SIZE
    assert info["strides"] == list(STRIDES)


def test_detection_collate_keeps_boxes_and_labels_ragged():
    """Images stack; boxes and labels stay per-image lists of tensors."""
    batch = [
        (np.zeros((3, 8, 8), dtype=np.float32), np.asarray([[0, 0, 4, 4]], dtype=np.float32), np.asarray([0])),
        (
            np.ones((3, 8, 8), dtype=np.float32),
            np.asarray([[1, 1, 5, 5], [2, 2, 6, 6]], dtype=np.float32),
            np.asarray([0, 1]),
        ),
    ]
    images, boxes, labels = detection_collate(batch)
    assert tuple(images.shape) == (2, 3, 8, 8)
    assert [tuple(b.shape) for b in boxes] == [(1, 4), (2, 4)]
    assert [tuple(l.shape) for l in labels] == [(1,), (2,)]
    assert labels[1].dtype == torch.long
    assert boxes[1].dtype == torch.float32
    assert boxes[1][1].tolist() == [2.0, 2.0, 6.0, 6.0]
    assert build_model(num_classes=1, width_mult=0.25, depth=(1, 1, 1)).strides == STRIDES