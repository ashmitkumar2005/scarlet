"""onnxruntime backend: the only detector that runs in the serving path.

Purpose
    Load an ONNX graph (FP32 or INT8), run it CPU-only with a hard thread cap, and
    return the raw per-level head arrays for the shared numpy decoder. Importing
    this module must never pull torch, and it must never touch the network: both
    properties are asserted by tests/test_privacy_no_egress.py.

Inputs
    A :class:`retail_intel.models.base.DetectorSpec` (weights path, input size,
    precision, thread count, providers) and a ``(1, 3, S, S)`` float32 blob.

Outputs
    ``List[np.ndarray]`` — one ``(1, 5 + C, H/s, W/s)`` array per level, exactly the
    arrays the torch backend produces, which is what "same output contract" means.

Callers
    ``models.registry.build_detector`` -> ``pipeline.pipeline``.

Verification
    ``tests/test_detector_contract.py`` compares this backend against the torch one
    on the same blob; ``tests/test_privacy_no_egress.py`` runs it under a socket ban
    for >=50 frames.
"""

from __future__ import annotations

import os
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..logging_setup import get_logger
from .base import Detector, DetectorSpec

log = get_logger("models.detector_onnx")

__all__ = ["OnnxDetector", "available_providers"]


def _require_onnxruntime():
    """Import onnxruntime lazily so `--help` and the data scripts stay dependency-light."""
    try:
        import onnxruntime as ort  # noqa: PLC0415 - deliberate lazy import
    except ImportError as exc:  # pragma: no cover - environment specific
        raise RuntimeError(
            "onnxruntime is required for on-device inference: pip install 'retail-intelligence[infer]'"
        ) from exc
    return ort


def available_providers() -> List[str]:
    """Execution providers this onnxruntime build exposes (CPU only is fine)."""
    ort = _require_onnxruntime()
    return list(ort.get_available_providers())


class OnnxDetector(Detector):
    """onnxruntime session wrapper with a deterministic thread/RSS profile.

    Thread policy (this is what the constrained profile pins):
      * ``intra_op_num_threads = spec.num_threads`` — parallelism *inside* one op.
      * ``inter_op_num_threads = 1`` — our graph is a linear pyramid, so running two
        ops concurrently only fights the CPU it is already using.
      * ``execution_mode = SEQUENTIAL`` — no spinning worker pool between ops.
      * ``arena`` allocation is left on (fast) but the session is built from a path,
        never from bytes on a network share, so no download can happen here.
    """

    def __init__(self, spec: DetectorSpec):
        super().__init__(spec)
        ort = _require_onnxruntime()
        if not os.path.exists(spec.weights):
            raise FileNotFoundError(
                f"ONNX weights not found: {spec.weights} (run `make export` first)"
            )
        opts = ort.SessionOptions()
        if spec.num_threads and spec.num_threads > 0:
            opts.intra_op_num_threads = int(spec.num_threads)
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Keep the log quiet: ORT writes a warning per unsupported quantization node,
        # and the CLI is expected to print store state, not engine internals.
        opts.log_severity_level = 3
        providers = [p for p in (spec.providers or ("CPUExecutionProvider",))]
        t0 = time.perf_counter()
        self.session = ort.InferenceSession(spec.weights, sess_options=opts, providers=providers)
        self.load_ms = (time.perf_counter() - t0) * 1e3
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        # Two output contracts are supported (see config.ModelTaskCfg.family):
        #   tinydet -> head8/16/32 raw pyramid logits, decoded by models.postprocess
        #   ssd     -> boxes/scores/labels already post-NMS from torchvision's SSDLite
        self.family = str(spec.extra.get("family", "tinydet"))
        self.person_label = int(spec.extra.get("person_label", 1))
        self.output_shape = self.session.get_inputs()[0].shape
        log.info(
            "loaded onnx detector",
            extra={"stage": "load", "weights": spec.weights, "precision": spec.precision,
                   "load_ms": round(self.load_ms, 1), "threads": spec.num_threads},
        )

    def _run(self, blob: np.ndarray) -> List[np.ndarray]:
        return self.session.run(self.output_names, {self.input_name: blob})

    def postprocess(self, outputs: List[np.ndarray]):
        """Decode the family's contract into :class:`Detections`.

        For ``ssd`` the graph already contains anchor decode + NMS + top-k, so the only work
        left is class filtering (we want COCO's ``person``) and the score threshold. Doing the
        filtering here rather than in the graph keeps the exported model a faithful copy of
        torchvision's, so a parity check against the torch module is meaningful.
        """
        if self.family == "ssd_raw":
            # torchvision SSDLite with the postprocess stripped: logits/deltas/anchors,
            # decoded here in numpy (2.4 ms instead of 118 ms of in-graph NMS on this CPU).
            from ..io.image_ops import clip_boxes
            from .export import ssd_decode_numpy
            from .postprocess import Detections

            out = ssd_decode_numpy(
                outputs[0], outputs[1], outputs[2],
                person_label=self.person_label,
                score_thresh=float(self.spec.score_thresh),
                nms_thresh=float(self.spec.extra.get("nms_thresh", 0.55)),
                top_k=int(self.spec.max_dets),
                input_size=self.input_size,
            )
            boxes = clip_boxes(out["boxes"], self.input_size, self.input_size)
            return Detections(boxes=boxes, scores=out["scores"], classes=out["labels"],
                              raw_count=int(np.asarray(outputs[0]).shape[1]),
                              meta={"family": "ssd_raw", "person_label": self.person_label})
        if self.family != "ssd":
            return super().postprocess(outputs)
        from .postprocess import Detections

        boxes = np.asarray(outputs[0], dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(outputs[1], dtype=np.float32).reshape(-1)
        labels = np.asarray(outputs[2]).reshape(-1).astype(np.int64)
        keep = (labels == self.person_label) & (scores >= float(self.spec.score_thresh))
        det = Detections(
            boxes=boxes[keep],
            scores=scores[keep],
            classes=np.zeros(int(keep.sum()), dtype=np.int64),
            raw_count=int(boxes.shape[0]),
            meta={"family": "ssd", "person_label": self.person_label, "pre_nms_boxes": int(boxes.shape[0])},
        )
        return det

    def close(self) -> None:
        """Drop the session; onnxruntime frees its arenas when the last ref goes."""
        self.session = None  # type: ignore[assignment]

    def info(self) -> Dict[str, object]:
        info = super().info()
        info.update(
            {
                "backend": "onnxruntime",
                "session_outputs": self.output_names,
                "load_ms": round(getattr(self, "load_ms", 0.0), 2),
            }
        )
        return info
