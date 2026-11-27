"""ONNX export, INT8 quantization and the parity check that guards both.

Purpose
    Exercise the torch -> FP32 ONNX -> INT8 ONNX chain end to end on a toy model, so
    the serving artifact is verified in CI rather than on the device: graph names and
    shapes, the calibration tensor's rank (an extra axis here is the
    "Invalid rank for input: images Got: 5 Expected: 4" failure), FP32 parity against
    torch within 1e-3, a finite INT8 deviation, and a genuinely smaller INT8 file.
Inputs
    The session ``tiny_model`` (width 0.25, depth (1,1,1)) and four synthetic frames;
    the quantization test uses width 0.5 for the size comparison, see its docstring.
Outputs
    Assertions only; ONNX artifacts are written to ``tmp_path_factory`` directories.
Callers
    ``make test``.
Verification
    This *is* the verification for ``models/export.py``.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from retail_intel.models.arch import TinyDet, TinyDetConfig
from retail_intel.models.export import (
    ExportReport,
    build_calibration_set,
    export_onnx,
    graph_summary,
    model_size_mb,
    quantize_int8,
    verify_onnx,
)

INPUT = 256
N_CALIB = 4


@pytest.fixture(scope="module")
def calib(tmp_path_factory) -> np.ndarray:
    """A 4-frame calibration set at 256x256 (the ONNX graph's declared input rank)."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    frames = [np.full((240, 320, 3), (i * 61) % 255, dtype=np.uint8) for i in range(N_CALIB)]
    arr, _ = build_calibration_set(frames, input_size=INPUT, limit=N_CALIB)
    return arr


@pytest.fixture(scope="module")
def fp32_path(tmp_path_factory, tiny_model) -> str:
    """FP32 export of the session tiny model at 256x256."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    out = tmp_path_factory.mktemp("export") / "tiny.fp32.onnx"
    return export_onnx(tiny_model, str(out), input_size=INPUT)


def test_exported_graph_has_one_input_and_three_named_outputs(fp32_path):
    """Input is ``images``; outputs are ``head8``/``head16``/``head32``, NCHW, 5+C."""
    onnx = pytest.importorskip("onnx")
    model = onnx.load(fp32_path)
    onnx.checker.check_model(model)

    assert [i.name for i in model.graph.input] == ["images"]
    assert [o.name for o in model.graph.output] == ["head8", "head16", "head32"]

    summary = graph_summary(fp32_path)
    assert summary["total_nodes"] > 0
    assert sum(summary["ops"].values()) == summary["total_nodes"]
    assert summary["ops"]["Conv"] > 0, "a detector graph with no convolution is not this model"
    assert summary["inputs"][0]["name"] == "images"
    assert list(summary["inputs"][0]["shape"]) == [1, 3, INPUT, INPUT]
    assert [o["name"] for o in summary["outputs"]] == ["head8", "head16", "head32"]
    assert [list(o["shape"]) for o in summary["outputs"]] == [
        [1, 5, INPUT // 8, INPUT // 8],
        [1, 5, INPUT // 16, INPUT // 16],
        [1, 5, INPUT // 32, INPUT // 32],
    ]
    assert summary["size_mb"] == pytest.approx(model_size_mb(fp32_path), abs=1e-3)


def test_build_calibration_set_returns_n3ss_float32(tmp_path):
    """The calibration tensor is (N, 3, S, S) float32 — not (N, 1, 3, S, S).

    The quantizer's calibration reader feeds one item of this array straight in as the
    ``images`` input, so a stray batch axis becomes an onnxruntime rank error.
    """
    pytest.importorskip("onnxruntime")
    frames = [np.full((240, 320, 3), v, dtype=np.uint8) for v in (0, 80, 160, 240)]

    arr, npy_path = build_calibration_set(frames, input_size=INPUT, limit=N_CALIB, out_dir=str(tmp_path))
    assert arr.shape == (N_CALIB, 3, INPUT, INPUT)
    assert arr.dtype == np.float32
    assert arr.ndim == 4
    assert arr.min() >= 0.0 and arr.max() <= 1.0
    assert npy_path is not None and np.load(npy_path).shape == arr.shape

    single, _ = build_calibration_set(frames[:1], input_size=INPUT)
    assert single.shape == (1, 3, INPUT, INPUT)

    limited, _ = build_calibration_set(frames, input_size=INPUT, limit=2)
    assert limited.shape == (2, 3, INPUT, INPUT)

    with pytest.raises(ValueError):
        build_calibration_set([], input_size=INPUT)


def test_fp32_export_matches_torch_within_1e_3(tiny_model, fp32_path, calib):
    """max_abs_dev < 1e-3 against the torch model on real letterboxed blobs."""
    pytest.importorskip("onnxruntime")
    dev = verify_onnx(tiny_model, fp32_path, calib)
    assert set(dev) >= {"head8", "head16", "head32", "max_abs_dev"}
    assert dev["max_abs_dev"] < 1e-3, dev
    assert all(np.isfinite(v) for v in dev.values())


def test_verify_onnx_needs_no_reference_model(fp32_path, calib):
    """With ``torch_model=None`` verify_onnx degrades to a magnitude smoke test."""
    pytest.importorskip("onnxruntime")
    dev = verify_onnx(None, fp32_path, calib)
    assert dev, "a reference-free check must still report something"
    assert all(np.isfinite(v) for v in dev.values())
    assert any(name.endswith("_mean_abs") for name in dev)


@pytest.fixture(scope="module")
def int8_paths(tmp_path_factory, calib):
    """Export + quantize a width-0.5 model: the size comparison needs the weights to
    dominate the QDQ bookkeeping (at width 0.25 the INT8 file is *larger* than FP32)."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    torch.manual_seed(0)
    model = TinyDet(TinyDetConfig(num_classes=1, width_mult=0.5, depth=(1, 1, 1)))
    out_dir = tmp_path_factory.mktemp("quant")
    fp32 = export_onnx(model, str(out_dir / "wide.fp32.onnx"), input_size=INPUT)
    int8 = quantize_int8(fp32, str(out_dir / "wide.int8.onnx"), calib)
    return model, fp32, int8


def test_int8_deviation_is_finite_and_the_file_is_smaller(int8_paths, calib):
    """Quantization trades a small, finite deviation for a smaller file."""
    pytest.importorskip("onnxruntime")
    model, fp32, int8 = int8_paths

    dev = verify_onnx(model, int8, calib)
    assert np.isfinite(dev["max_abs_dev"])
    assert dev["max_abs_dev"] > 0.0, "an exactly-equal INT8 graph means nothing was quantized"
    assert dev["max_abs_dev"] < 1.0

    fp32_mb, int8_mb = model_size_mb(fp32), model_size_mb(int8)
    assert int8_mb < fp32_mb, f"int8 {int8_mb:.4f} MB is not smaller than fp32 {fp32_mb:.4f} MB"
    assert graph_summary(int8)["total_nodes"] > graph_summary(fp32)["total_nodes"]


def test_export_report_round_trips_through_json():
    """``ExportReport.as_dict`` is JSON-serialisable and survives a reload unchanged."""
    report = ExportReport(
        name="shelf",
        onnx_fp32="/tmp/shelf.fp32.onnx",
        onnx_int8="/tmp/shelf.int8.onnx",
        size_fp32_mb=3.4567,
        size_int8_mb=0.9876,
        compression=3.5,
        nodes_fp32=259,
        nodes_int8=693,
        calibration={"method": "Entropy", "n_images": 128},
        parity={"max_abs_dev": 1.2e-3, "fp32_max_abs_dev": 2e-6},
        sec=12.345,
    )
    payload = json.dumps(report.as_dict())
    loaded = json.loads(payload)
    assert loaded == report.as_dict()
    assert loaded["size_fp32_mb"] == 3.457      # rounded to 3 dp by as_dict
    assert loaded["compression"] == 3.5
    assert loaded["calibration"]["method"] == "Entropy"
    assert loaded["parity"]["max_abs_dev"] == 1.2e-3
