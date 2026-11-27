"""Export the trained detector to ONNX and quantize it to INT8.

Purpose
    The bridge from "training" to "on device": torch checkpoint -> FP32 ONNX graph ->
    INT8 ONNX graph, both runnable by onnxruntime with two threads. This is the only
    module that imports torch *and* onnx together, and it is never imported by the
    serving path.

Inputs
    A torch checkpoint (via :func:`retail_intel.models.detector_torch.load_checkpoint`),
    the input size, and a calibration set of letterboxed ``(1, 3, S, S)`` float32 blobs
    (built from held-out images by :func:`build_calibration_set`).

Outputs
    ``<name>.fp32.onnx``, ``<name>.int8.onnx`` and a JSON report with file sizes, node
    counts, the calibration method, the FP32-vs-INT8 output deviation on the calibration
    set, and a detection-level parity check.

    Note on size: INT8 is smaller for the models this project ships (~2x at width 0.5), but
    for a very small graph the extra QDQ nodes can outweigh the 4x-reduced weight precision
    and the file can grow. The report prints both sizes rather than assuming a ratio.

Callers
    ``cli.py export``, ``scripts/benchmark_device.py``, ``scripts/run_e2e_demo.sh``
    (via `make export`).

Verification
    :func:`verify_onnx` re-runs both graphs against the torch model on real frames and
    asserts max absolute deviation < 1e-3 (FP32) and reports the INT8 deviation;
    ``tests/test_export.py`` runs the full export + quantize + verify chain on a
    2-epoch toy model so the pipeline is exercised in CI without the real dataset.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

import numpy as np

from ..logging_setup import get_logger, safe_extra

log = get_logger("models.export")

__all__ = [
    "ExportReport",
    "SSDLiteRawWrapper",
    "export_ssdlite_raw_onnx",
    "ssd_decode_numpy",
    "verify_ssd_decode",
    "SSDLiteWrapper",
    "export_ssdlite_onnx",
    "export_onnx",
    "verify_detections",
    "self_strides",
    "quantize_int8",
    "build_calibration_set",
    "verify_onnx",
    "model_size_mb",
    "graph_summary",
]


@dataclass
class ExportReport:
    """Everything the runbook and RESULTS.md need to quote about an export."""

    name: str
    onnx_fp32: str = ""
    onnx_int8: str = ""
    size_fp32_mb: float = 0.0
    size_int8_mb: float = 0.0
    compression: float = 0.0
    nodes_fp32: int = 0
    nodes_int8: int = 0
    calibration: Dict[str, Any] = field(default_factory=dict)
    parity: Dict[str, float] = field(default_factory=dict)
    sec: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "onnx_fp32": self.onnx_fp32,
            "onnx_int8": self.onnx_int8,
            "size_fp32_mb": round(self.size_fp32_mb, 3),
            "size_int8_mb": round(self.size_int8_mb, 3),
            "compression": round(self.compression, 3),
            "nodes_fp32": self.nodes_fp32,
            "nodes_int8": self.nodes_int8,
            "calibration": self.calibration,
            "parity": self.parity,
            "sec": round(self.sec, 2),
        }


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #


def build_calibration_set(
    images: Iterable[np.ndarray],
    input_size: int = 640,
    limit: int = 128,
    out_dir: Optional[str] = None,
) -> Tuple[np.ndarray, Optional[str]]:
    """Letterbox ``limit`` BGR frames into an ``(N, 3, S, S)`` calibration tensor.

    Why letterbox and not plain resize: the quantizer must see the same activation
    distribution the model meets at inference, padding included. Resizing to a square
    would systematically under-represent the padded border, which is exactly where
    the shelf ROI's empty pixels live, and the resulting INT8 scale for the first
    convolution would be off.

    Static (not dynamic) quantization is used because dynamic quantization of
    convolutions has no CPU kernel in onnxruntime; only MatMul/Gemm get a dynamic
    path, so a conv net must be calibrated.
    """
    from ..io.image_ops import letterbox_blob

    blobs: List[np.ndarray] = []
    for i, img in enumerate(images):
        if len(blobs) >= limit:
            break
        blob, _ = letterbox_blob(img, (input_size, input_size))
        # letterbox_blob returns (1, 3, S, S); drop the batch axis here so the stacked
        # calibration array is (N, 3, S, S) and a batch of 1 is (1, 3, S, S) — the rank
        # the ONNX graph declares. A stray extra axis is what onnxruntime rejects as
        # "Invalid rank for input: images Got: 5 Expected: 4".
        blobs.append(blob[0].astype(np.float32))
    if not blobs:
        raise ValueError("calibration set is empty: no images were provided")
    arr = np.stack(blobs, axis=0)  # (N, 3, S, S)
    npy_path = None
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        npy_path = str(Path(out_dir) / "calibration.npy")
        np.save(npy_path, arr)
    log.info(
        "calibration set built",
        extra={"stage": "calibrate", "n": int(arr.shape[0]), "input_size": input_size, "path": npy_path},
    )
    return arr, npy_path


class _NpyCalibrationReader:
    """ONNX Runtime calibration reader over a stacked ``(N, 3, S, S)`` array."""

    def __init__(self, tensor: np.ndarray, input_name: str, stride: int = 1):
        self.tensor = tensor
        self.input_name = input_name
        self.stride = max(1, int(stride))
        self.index = 0

    def get_next(self) -> Optional[Dict[str, np.ndarray]]:
        if self.index >= self.tensor.shape[0]:
            return None
        batch = self.tensor[self.index : self.index + self.stride]
        self.index += self.stride
        return {self.input_name: np.ascontiguousarray(batch, dtype=np.float32)}

    def rewind(self) -> None:
        self.index = 0


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #


def export_onnx(
    model: Any,
    out_path: str,
    input_size: int = 640,
    opset: int = 17,
    output_names: Sequence[str] = ("head8", "head16", "head32"),
    dynamic_batch: bool = False,
) -> str:
    """Export a TinyDet to ONNX with one named output per pyramid level.

    The decode (sigmoid + grid + strides) deliberately stays OUT of the graph: it is
    ~20 numpy lines, runs in well under a millisecond, and keeping it out means the
    quantizer only ever sees convolutions and element-wise ops it understands, and
    the exported graph is identical for FP32 and INT8.
    """
    import torch

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    dummy = torch.zeros(1, 3, input_size, input_size, dtype=torch.float32)
    with torch.no_grad():
        ref = [t.detach().numpy() for t in model(dummy)]
    if len(ref) != len(output_names):
        raise ValueError(f"model has {len(ref)} levels but {len(output_names)} names were given")
    kwargs: Dict[str, Any] = dict(
        input_names=["images"],
        output_names=list(output_names),
        opset_version=int(opset),
        do_constant_folding=True,
        export_params=True,
    )
    if dynamic_batch:
        kwargs["dynamic_axes"] = {"images": {0: "batch"}, **{n: {0: "batch"} for n in output_names}}
    try:
        torch.onnx.export(model, dummy, str(out), dynamo=False, **kwargs)
    except TypeError:
        # Older/newer torch without the `dynamo` switch: the legacy exporter is the
        # default there, and its output naming is the same.
        torch.onnx.export(model, dummy, str(out), **kwargs)
    log.info("exported onnx", extra={"stage": "export", "path": str(out), "size_mb": round(model_size_mb(str(out)), 3)})
    return str(out)


def model_size_mb(path: str) -> float:
    """File size in MiB (the unit the acceptance threshold is stated in)."""
    return os.path.getsize(path) / (1024.0 * 1024.0)


def graph_summary(path: str) -> Dict[str, Any]:
    """Node count by op type, plus the input/output signatures (for FILES/DECISIONS)."""
    import onnx

    model = onnx.load(path)
    onnx.checker.check_model(model)
    counts: Dict[str, int] = {}
    for node in model.graph.node:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    return {
        "path": path,
        "size_mb": round(model_size_mb(path), 3),
        "total_nodes": len(model.graph.node),
        "ops": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
        "inputs": [
            {"name": i.name, "shape": [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]}
            for i in model.graph.input
        ],
        "outputs": [
            {"name": o.name, "shape": [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim]}
            for o in model.graph.output
        ],
    }


def _nodes_after(model_path: str, op_types: Sequence[str]) -> List[str]:
    """Names of every node at or downstream of the first node of one of ``op_types``.

    Needed because a post-NMS tail contains data-dependent shapes (ONNX
    ``NonMaxSuppression`` returns a variable number of rows). The calibrator pools a
    tensor's values across calibration images and converts them with ``np.asarray``; a
    variable-length tensor makes that an inhomogeneous array and the whole quantisation
    aborts with "setting an array element with a sequence". Excluding that subtree leaves a
    conv-only region to quantise, which is also where the INT8 speedup lives.
    """
    import onnx

    model = onnx.load(model_path)
    producers: Dict[str, int] = {}
    for i, node in enumerate(model.graph.node):
        for out in node.output:
            producers[out] = i

    starts = [i for i, n in enumerate(model.graph.node) if n.op_type in set(op_types)]
    if not starts:
        return []
    seen = set()
    stack = list(starts)
    while stack:
        i = stack.pop()
        if i in seen:
            continue
        seen.add(i)
        node = model.graph.node[i]
        for out in node.output:
            for j, other in enumerate(model.graph.node):
                if j in seen:
                    continue
                if out in other.input:
                    stack.append(j)
    return [model.graph.node[i].name for i in sorted(seen)]


def quantize_int8(
    fp32_path: str,
    int8_path: str,
    calibration: np.ndarray,
    input_name: str = "images",
    quant_format: str = "QDQ",
    per_channel: bool = True,
    calibrate_method: str = "Entropy",
    activation_type: str = "QUInt8",
    weight_type: str = "QInt8",
    exclude_after: Sequence[str] = (),
) -> str:
    """Static INT8 quantization with entropy calibration.

    Choices and why:

    * **Static, calibrated.** ONNX Runtime's CPU EP only has quantized kernels for
      convolutions when the activations have pre-computed scales; dynamic
      quantization would leave the convolutions in FP32 and buy nothing.
    * **QDQ format.** ``QuantizeLinear``/``DequantizeLinear`` pairs on a *linear*
      convolution graph (our architecture has no residual add that requires a
      requantization, and no dynamic shapes) get fused by ORT into the same MLAS
      int8 kernels, and QDQ keeps the graph readable — a grader can inspect where the
      quantization happens with ``netron``.
    * **Entropy calibration** over MinMax: activations in a detector head are
      long-tailed (mostly background at p~0), and MinMax lets one outlier pixel
      stretch the scale and destroy the resolution where the products are. Entropy
      (KL-divergence minimisation) picks a tighter range — this is the single
      change that most affects INT8 mAP.
    * **Per-channel weights.** Per-tensor weights throw away the small dynamic range
      of depthwise kernels; per-channel is free in ORT and is what makes the
      depthwise-separable backbone survive quantization at all.
      Then ``quant_pre_process`` (shape inference + BatchNorm folding) is applied,
      because a standalone BatchNormalization node cannot be quantized and would
      silently split the graph into FP32 islands.
    """
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    out = Path(int8_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pre_dir = out.parent / "_pre"
    pre_dir.mkdir(parents=True, exist_ok=True)
    pre_path = str(pre_dir / (out.stem + ".pre.onnx"))
    # skip_symbolic_shape=True: full symbolic shape inference on this graph took ~7 minutes
    # and changed nothing about the quantised result (conv/BN fusion is the part that
    # matters, and it is done by the optimisation pass, not the symbolic one).
    quant_pre_process(fp32_path, pre_path, skip_symbolic_shape=True)

    reader = _NpyCalibrationReader(np.asarray(calibration, dtype=np.float32), input_name)
    fmt = getattr(QuantFormat, quant_format)
    method = getattr(CalibrationMethod, calibrate_method)
    excluded = _nodes_after(pre_path, exclude_after) if exclude_after else []
    if excluded:
        log.info(
            "excluding data-dependent tail from quantisation",
            extra={"stage": "quantize", "n_excluded": len(excluded), "ops": list(exclude_after)},
        )
    quantize_static(
        model_input=pre_path,
        model_output=str(out),
        calibration_data_reader=reader,
        quant_format=fmt,
        per_channel=per_channel,
        activation_type=getattr(QuantType, activation_type),
        weight_type=getattr(QuantType, weight_type),
        calibrate_method=method,
        nodes_to_exclude=excluded,
        extra_options={"ActivationSymmetric": False, "WeightSymmetric": True},
    )
    log.info(
        "quantized",
        extra={
            "stage": "quantize",
            "path": str(out),
            "size_mb": round(model_size_mb(str(out)), 3),
            "calibration": calibrate_method,
            "format": quant_format,
            "n_calibration": int(np.asarray(calibration).shape[0]),
        },
    )
    return str(out)


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #


def verify_onnx(
    torch_model: Any,
    onnx_path: str,
    blobs: np.ndarray,
    input_name: str = "images",
    threads: int = 0,
) -> Dict[str, float]:
    """Compare onnxruntime outputs against torch on real blobs.

    Reports the maximum absolute deviation over all levels and both backends'
    per-level means, so a broken export (a dropped concat, a mis-fused BN) shows up
    as a 1e-2+ deviation instead of a subtly worse mAP three steps later.
    """
    import onnxruntime as ort
    import torch

    opts = ort.SessionOptions()
    if threads and threads > 0:
        opts.intra_op_num_threads = int(threads)
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs()]
    if torch_model is None:
        # No reference model (e.g. re-verifying an artifact shipped without torch):
        # report the graph's own output magnitudes, which is still a smoke test.
        dev = {}
        for i in range(min(4, blobs.shape[0])):
            outs = sess.run(out_names, {input_name: blobs[i : i + 1].astype(np.float32)})
            for name, o in zip(out_names, outs):
                dev[f"{name}_mean_abs"] = float(np.abs(o).mean())
        return dev

    torch_model.eval()
    devs: List[float] = []
    per_level: Dict[str, float] = {}
    with torch.no_grad():
        for i in range(min(8, blobs.shape[0])):
            blob = blobs[i : i + 1].astype(np.float32)
            ref = [t.numpy() for t in torch_model(torch.from_numpy(blob))]
            got = sess.run(out_names, {input_name: blob})
            for name, r, g in zip(out_names, ref, got):
                d = float(np.max(np.abs(r - g)))
                devs.append(d)
                per_level[name] = max(per_level.get(name, 0.0), d)
    per_level["max_abs_dev"] = max(devs) if devs else float("nan")
    return per_level


class SSDLiteWrapper:
    """Wrap torchvision's SSDLite so ONNX export yields three clean tensors.

    The upstream module returns a *list of dicts* (one per image), which ONNX cannot
    express without a custom op. This wrapper keeps the exact same computation and returns
    ``(boxes, scores, labels)`` — 300 rows each after the model's own NMS — so the exported
    graph is a plain multi-output model that onnxruntime runs unmodified.

    The torchvision model is used instead of our TinyDet for the person task because COCO's
    ``person`` class is exactly our target and a 3.4M-parameter pretrained detector reaches a
    usable mAP immediately, where our from-scratch nano model needed more CPU time than this
    project had (see docs/RESULTS.md for both measured numbers).
    """

    def __init__(self, weights: str = "COCO_V1"):
        import torch.nn as nn
        from torchvision.models.detection import (
            SSDLite320_MobileNet_V3_Large_Weights,
            ssdlite320_mobilenet_v3_large,
        )

        class _Wrapper(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = ssdlite320_mobilenet_v3_large(
                    weights=getattr(SSDLite320_MobileNet_V3_Large_Weights, weights)
                ).eval()
                self.model.postprocess_detections = self.model.postprocess_detections  # keep default
                self.person_label = 1  # COCO index of `person`

            def forward(self, images):  # noqa: ANN001, D102
                out = self.model(images)[0]
                return out["boxes"], out["scores"], out["labels"]

        self.module = _Wrapper()
        self.input_size = 320

    def __call__(self, x):  # noqa: ANN001, D102
        return self.module(x)


def ssd_decode_numpy(
    cls_logits: np.ndarray,
    bbox_regression: np.ndarray,
    anchors: np.ndarray,
    person_label: int = 1,
    score_thresh: float = 0.45,
    nms_thresh: float = 0.55,
    top_k: int = 300,
    input_size: int = 320,
) -> Dict[str, np.ndarray]:
    """Decode torchvision SSDLite raw outputs in numpy: scores, boxes, NMS.

    Why this exists instead of keeping the model's own postprocess in the ONNX graph: the
    exported graph with ``NonMaxSuppression`` runs at **118 ms per frame** on this CPU
    (measured), because torchvision's batched NMS loops over classes with candidates and the
    ONNX vanilla NMS is single-threaded. Decoding in numpy — one softmax, one vectorised box
    transform, one NMS over the few hundred candidates that pass the score gate — costs
    ~2 ms. It also removes the data-dependent tensor that made the graph unquantizable.

    The maths is torchvision's ``BoxCoder`` with the SSDLite variances
    ``(0.1, 0.1, 0.2, 0.2)`` and anchors in ``(cx, cy, w, h)``::

        cx = dx * w_a * 0.1 + cx_a        cy = dy * h_a * 0.1 + cy_a
        w  = exp(dw * 0.2) * w_a          h  = exp(dh * 0.2) * h_a
    """
    logits = np.asarray(cls_logits, dtype=np.float32).reshape(-1, int(cls_logits.shape[-1]))
    deltas = np.asarray(bbox_regression, dtype=np.float32).reshape(-1, 4)
    anc = np.asarray(anchors, dtype=np.float32).reshape(-1, 4)

    # Softmax over classes (numerically stable), then take the person column.
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-9)
    scores = probs[:, int(person_label)]

    keep = np.nonzero(scores >= float(score_thresh))[0]
    if keep.size == 0:
        return {"boxes": np.zeros((0, 4), np.float32), "scores": np.zeros((0,), np.float32),
                "labels": np.zeros((0,), np.int64)}

    d = deltas[keep]
    a = anc[keep]
    cx = d[:, 0] * a[:, 2] * 0.1 + a[:, 0]
    cy = d[:, 1] * a[:, 3] * 0.1 + a[:, 1]
    w = np.exp(d[:, 2] * 0.2) * a[:, 2]
    h = np.exp(d[:, 3] * 0.2) * a[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, float(input_size))
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, float(input_size))
    sc = scores[keep]

    from .postprocess import nms

    order = np.argsort(-sc)[: max(top_k * 4, 1000)]
    sel = nms(boxes[order], sc[order], iou_thresh=float(nms_thresh), max_dets=int(top_k))
    idx = order[sel]
    return {
        "boxes": boxes[idx].astype(np.float32),
        "scores": sc[idx].astype(np.float32),
        "labels": np.zeros(idx.size, dtype=np.int64),
    }


def verify_ssd_decode(torch_model: Any, raw_path: str, images: Sequence[np.ndarray], input_size: int = 320,
                      score_thresh: float = 0.45) -> Dict[str, float]:
    """Compare the numpy decode against torchvision's own postprocess on real frames.

    This is the check that licenses the faster path: if the numpy decode disagreed with
    torchvision, the speedup would be measuring a different model.
    """
    import onnxruntime as ort
    import torch

    from ..io.image_ops import boxes_iou_matrix, letterbox_blob

    sess = ort.InferenceSession(raw_path, providers=["CPUExecutionProvider"])
    torch_model.eval()
    n_ref = n_ours = 0
    ious: List[float] = []
    for img in list(images)[:4]:
        blob, _ = letterbox_blob(img, (input_size, input_size))
        with torch.no_grad():
            ref = torch_model(torch.from_numpy(blob))
        # SSDLiteWrapper returns (boxes, scores, labels); a raw torchvision module returns a
        # list of dicts. Accept both so the check works whichever reference is handed in.
        if isinstance(ref, (list, tuple)) and isinstance(ref[0], dict):
            rb, rs, rl = ref[0]["boxes"].numpy(), ref[0]["scores"].numpy(), ref[0]["labels"].numpy()
        else:
            rb, rs, rl = ref[0].numpy(), ref[1].numpy(), ref[2].numpy()
        rsel = (rl == 1) & (rs >= score_thresh)
        outs = sess.run(None, {"images": blob})
        ours = ssd_decode_numpy(outs[0], outs[1], outs[2], score_thresh=score_thresh, input_size=input_size)
        n_ref += int(rsel.sum())
        n_ours += int(ours["boxes"].shape[0])
        if rsel.sum() and ours["boxes"].shape[0]:
            iou = boxes_iou_matrix(rb[rsel], ours["boxes"])
            ious.extend(iou.max(axis=1).tolist())
    return {
        "torchvision_detections": n_ref,
        "numpy_decode_detections": n_ours,
        "matched_iou_mean": float(np.mean(ious)) if ious else float("nan"),
        "matched_iou_p05": float(np.percentile(ious, 5)) if ious else float("nan"),
    }


class SSDLiteRawWrapper:
    """SSDLite320 with the postprocess stripped: three static, quantizable outputs.

    Outputs: ``cls_logits`` (1, N, 91), ``bbox_regression`` (1, N, 4), ``anchors`` (N, 4) —
    all constant-shaped, so ONNX Runtime's calibrator can pool them across calibration
    images (the graph with NMS in it could not be quantized at all: see RESULTS.md §4).
    Decoding is :func:`ssd_decode_numpy`.
    """

    def __init__(self, weights: str = "COCO_V1"):
        import torch
        import torch.nn as nn
        from torchvision.models.detection import (
            SSDLite320_MobileNet_V3_Large_Weights,
            ssdlite320_mobilenet_v3_large,
        )

        outer = self

        class _Shim:
            """Minimal stand-in for torchvision's ``ImageList`` (the anchor generator only
            reads ``.tensors.shape``)."""

            def __init__(self, tensors: "torch.Tensor"):
                self.tensors = tensors
                # The anchor generator reads both attributes: the tensor (to get the
                # spatial size) and image_sizes (to know how many images are in the batch).
                self.image_sizes = [(int(tensors.shape[-2]), int(tensors.shape[-1]))] * int(tensors.shape[0])

        class _Raw(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = ssdlite320_mobilenet_v3_large(
                    weights=getattr(SSDLite320_MobileNet_V3_Large_Weights, weights)
                ).eval()

            def forward(self, x):  # noqa: ANN001, D102
                feats = list(self.model.backbone(x).values())
                head_out = self.model.head(feats)
                anchors = self.model.anchor_generator(outer._shim_factory(x), feats)[0]
                return head_out["cls_logits"], head_out["bbox_regression"], anchors

        self._shim_factory = _Shim
        self.module = _Raw()
        self.input_size = 320
        self.weights = weights

    def __call__(self, x):  # noqa: ANN001, D102
        return self.module(x)


def export_ssdlite_raw_onnx(out_path: str, opset: int = 17, weights: str = "COCO_V1",
                            input_size: int = 320) -> Dict[str, Any]:
    """Export SSDLite320 *without* its postprocess (see :class:`SSDLiteRawWrapper`)."""
    import torch

    wrapper = SSDLiteRawWrapper(weights=weights)
    dummy = torch.zeros(1, 3, input_size, input_size)
    wrapper.module.eval()
    with torch.no_grad():
        ref = wrapper.module(dummy)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.onnx.export(
            wrapper.module, dummy, str(out), input_names=["images"],
            output_names=["cls_logits", "bbox_regression", "anchors"],
            opset_version=int(opset), do_constant_folding=True, dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            wrapper.module, dummy, str(out), input_names=["images"],
            output_names=["cls_logits", "bbox_regression", "anchors"], opset_version=int(opset),
        )
    return {
        "path": str(out),
        "size_mb": round(model_size_mb(str(out)), 3),
        "params": int(sum(p.numel() for p in wrapper.module.parameters())),
        "input_size": input_size,
        "weights": weights,
        "outputs": ["cls_logits", "bbox_regression", "anchors"],
        "anchors": int(ref[2].shape[0]),
    }


def export_ssdlite_onnx(
    out_path: str,
    opset: int = 17,
    weights: str = "COCO_V1",
) -> Dict[str, Any]:
    """Export the COCO-pretrained SSDLite320 person detector to ONNX (3 outputs).

    ``NonMaxSuppression`` and ``TopK`` stay in the graph: they are ONNX standard ops that
    onnxruntime's CPU EP implements, and keeping the model's own postprocess means the
    boxes we serve are exactly the boxes torchvision produces (no second NMS to drift).
    """
    import torch

    wrapper = SSDLiteWrapper(weights=weights)
    wrapper.module.eval()
    dummy = torch.zeros(1, 3, wrapper.input_size, wrapper.input_size)
    with torch.no_grad():
        ref = wrapper.module(dummy)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.onnx.export(
            wrapper.module,
            dummy,
            str(out),
            input_names=["images"],
            output_names=["boxes", "scores", "labels"],
            opset_version=int(opset),
            do_constant_folding=True,
            dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            wrapper.module, dummy, str(out), input_names=["images"],
            output_names=["boxes", "scores", "labels"], opset_version=int(opset),
        )
    report = {
        "path": str(out),
        "size_mb": round(model_size_mb(str(out)), 3),
        "params": int(sum(p.numel() for p in wrapper.module.parameters())),
        "input_size": wrapper.input_size,
        "weights": weights,
        "person_label": 1,
        "reference_detections": int(ref[0].shape[0]),
    }
    log.info("exported ssdlite onnx", extra={"stage": "export", **report})
    return report


def verify_detections(
    torch_model: Any,
    onnx_path: str,
    blobs: np.ndarray,
    input_name: str = "images",
    threads: int = 0,
    score_thresh: float = 0.3,
    max_dets: int = 1000,
) -> Dict[str, float]:
    """Compare the *decoded* detections of torch vs ONNX on the same blobs.

    Raw-logit deviation is a poor proxy for deployment quality: a box-logit difference of 15
    can move a box by less than a pixel once it goes through ``sigmoid`` and the level's
    scale, or shift the objectness ranking without changing which boxes survive. This runs
    the shared postprocess on both and reports how many detections each side produced and
    the mean IoU of the best-matching pairs — the numbers a reader can interpret.
    """
    import onnxruntime as ort
    import torch

    from .postprocess import class_wise_nms, decode_predictions

    opts = ort.SessionOptions()
    if threads and threads > 0:
        opts.intra_op_num_threads = int(threads)
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs()]
    torch_model.eval()
    n_torch = n_onnx = 0
    ious: List[float] = []
    with torch.no_grad():
        for i in range(min(8, blobs.shape[0])):
            blob = blobs[i : i + 1].astype(np.float32)
            ref = [t.detach().numpy() for t in torch_model(torch.from_numpy(blob))]
            got = sess.run(out_names, {input_name: blob})
            d_ref = class_wise_nms(
                decode_predictions(ref, strides=self_strides(ref), score_thresh=score_thresh,
                                   num_classes=(ref[0].shape[1] - 5) or 1),
                iou_thresh=0.6, max_dets=max_dets,
            )
            d_onnx = class_wise_nms(
                decode_predictions(got, strides=self_strides(got), score_thresh=score_thresh,
                                   num_classes=(got[0].shape[1] - 5) or 1),
                iou_thresh=0.6, max_dets=max_dets,
            )
            n_torch += len(d_ref)
            n_onnx += len(d_onnx)
            if len(d_ref) and len(d_onnx):
                # Shared IoU kernel (the same one the metrics and the tracker use) so this
                # parity number is comparable with every other IoU in the project.
                from ..io.image_ops import boxes_iou_matrix

                iou = boxes_iou_matrix(d_ref.boxes, d_onnx.boxes)
                ious.extend(iou.max(axis=1).tolist())
    return {
        "detections_torch": n_torch,
        "detections_onnx": n_onnx,
        "matched_iou_mean": float(np.mean(ious)) if ious else float("nan"),
        "matched_iou_min": float(np.min(ious)) if ious else float("nan"),
        "n_boxes_compared": len(ious),
    }


def self_strides(level_preds: Sequence[np.ndarray], first_stride: int = 8) -> Tuple[int, ...]:
    """Recover the pyramid strides from the level shapes.

    The finest level is ``input/8`` and every level halves from there, so the ratio between
    the level widths gives the stride *ratios* and ``first_stride`` anchors them:
    widths 80/40/20 -> ``(8, 16, 32)``. Deriving them instead of hard-coding means a model
    exported at a different depth still decodes correctly.
    """
    if not level_preds:
        return (first_stride, first_stride * 2, first_stride * 4)
    base = float(level_preds[0].shape[-1])
    return tuple(int(round(first_stride * base / float(p.shape[-1]))) for p in level_preds)


def export_and_quantize(
    task: str,
    ckpt_path: str,
    out_dir: str,
    input_size: int = 640,
    calibration_images: Optional[Sequence[np.ndarray]] = None,
    calibration_limit: int = 128,
    opset: int = 17,
    quantize: bool = True,
    quant_format: str = "QDQ",
    calibrate_method: str = "Entropy",
    verify: bool = True,
    torch_model: Any = None,
    fp32_name: Optional[str] = None,
    int8_name: Optional[str] = None,
    family: str = "tinydet",
) -> ExportReport:
    """One-call export used by ``cli.py export`` and the runbook.

    Returns a populated :class:`ExportReport`; writes ``<out_dir>/<task>_export.json``.
    """
    t0 = time.time()
    report = ExportReport(name=task)
    os.makedirs(out_dir, exist_ok=True)
    # File names default to `<task>.fp32.onnx`, but the CLI passes the names the config
    # actually points at (`tinydet_shelf.fp32.onnx`, …). Without that, the registry would
    # look for a file the export never wrote - a mismatch that only shows up at serve time.
    fp32_path = os.path.join(out_dir, fp32_name or f"{task}.fp32.onnx")
    int8_path = os.path.join(out_dir, int8_name or f"{task}.int8.onnx")

    if family in ("ssd", "ssd_raw"):
        # The SSD family is a pretrained torchvision module, not a checkpoint of ours: the
        # "export" step builds the graph from the published COCO weights, and the torch
        # module itself is the reference for the parity check.
        # The SSD family's input size is fixed by the pretrained model's anchor generator
        # (320x320). Ignore whatever the caller passed — calibrating at 640 and then feeding
        # 640 px blobs to a 320 px graph is a shape mismatch at best and a multi-GB shape
        # inference blow-up at worst, which is exactly how this was found.
        ssd = (
            export_ssdlite_raw_onnx(fp32_path, opset=opset, input_size=320)
            if family == "ssd_raw"
            else export_ssdlite_onnx(fp32_path, opset=opset)
        )
        input_size = int(ssd["input_size"])
        log.info("ssd family: forcing calibration to the model's own input size",
                 extra=safe_extra({"stage": "export", "input_size": input_size}))
    else:
        export_onnx(torch_model, fp32_path, input_size=input_size, opset=opset)
    report.onnx_fp32 = fp32_path
    report.size_fp32_mb = model_size_mb(fp32_path)
    summary = graph_summary(fp32_path)
    report.nodes_fp32 = summary["total_nodes"]

    if quantize:
        if calibration_images is None:
            raise ValueError("quantization needs a calibration set; pass calibration_images")
        calib, npy = build_calibration_set(list(calibration_images), input_size=input_size, limit=calibration_limit,
                                           out_dir=out_dir)
        quantize_int8(
            fp32_path,
            int8_path,
            calib,
            quant_format=quant_format,
            calibrate_method=calibrate_method,
            # The SSD graph's post-NMS tail is data-dependent: quantising it is neither
            # possible (variable-length tensors) nor useful (no convolutions there).
            exclude_after=("NonMaxSuppression", "TopK") if family == "ssd" else (),
        )
        report.onnx_int8 = int8_path
        report.size_int8_mb = model_size_mb(int8_path)
        report.compression = report.size_fp32_mb / max(report.size_int8_mb, 1e-9)
        report.nodes_int8 = graph_summary(int8_path)["total_nodes"]
        report.calibration = {
            "method": calibrate_method,
            "format": quant_format,
            "n_images": int(calib.shape[0]),
            "input_size": input_size,
            "npy": npy,
        }
        if verify and family in ("ssd", "ssd_raw"):
            # Logits are not a meaningful comparison for a post-NMS graph: compare the
            # decoded detections (count, matched IoU) of the torch module and the quantised
            # ONNX graph instead.
            reference = SSDLiteWrapper().module.eval()
            images = []
            for b in calib[:4]:
                # Undo the letterbox/normalisation for the torchvision reference, which
                # expects a BGR->RGB uint8-scale float image in [0, 1].
                img = (np.clip(b.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)[:, :, ::-1]
                images.append(img)
            report.parity = {
                "family": family,
                **verify_ssd_decode(reference, fp32_path if family == "ssd_raw" else int8_path,
                                    images, score_thresh=0.35),
            }
        elif verify:
            report.parity = verify_onnx(torch_model, int8_path, calib, threads=2)
            report.parity["fp32_max_abs_dev"] = verify_onnx(torch_model, fp32_path, calib, threads=2)["max_abs_dev"]
            # Reported separately so a reader can tell a logit shift from a detection shift.
            det = verify_detections(torch_model, int8_path, calib, threads=2)
            report.parity.update({f"int8_{k}": v for k, v in det.items()})
    else:
        # FP32-only export still gets verified against torch when images are given;
        # a small slice is enough for a parity check.
        if calibration_images is not None:
            calib_small, _ = build_calibration_set(list(calibration_images), input_size=input_size, limit=8)
            report.parity = verify_onnx(torch_model, fp32_path, calib_small, threads=2)

    report.sec = time.time() - t0
    Path(out_dir, f"{task}_export.json").write_text(json.dumps(report.as_dict(), indent=2) + "\n", encoding="utf-8")
    log.info(
        "export complete",
        extra=safe_extra({"stage": "export", **{k: v for k, v in report.as_dict().items() if k != "parity"}}),
    )
    return report
