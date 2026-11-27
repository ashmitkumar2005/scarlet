"""Detector abstraction: one interface, two backends, identical output contract.

Purpose
    Everything above this layer (pipeline, tasks, server, benchmarks) talks to
    :class:`Detector` only. That is what makes "the inference path never imports a
    training-only dependency" testable: ``detector_onnx`` imports numpy+onnxruntime,
    ``detector_torch`` imports torch, and nothing in the serving path imports the
    latter.

Inputs
    A letterboxed NCHW float32 blob, or a raw BGR frame (the convenience overload
    ``infer_frame`` does the letterboxing and returns original-space boxes).

Outputs
    :class:`retail_intel.models.postprocess.Detections` plus a timing dict with
    ``preprocess_ms``, ``inference_ms``, ``postprocess_ms``.

Callers
    ``pipeline.pipeline``, ``scripts/benchmark_device.py``, ``models.registry``.

Verification
    ``tests/test_detector_contract.py`` runs both backends over the same blob and
    asserts the boxes agree within 1e-3 (FP32) / 30 px (INT8, whose whole point is
    a different numeric path), that ``warmup`` is idempotent, and that ``close``
    releases the session.
"""

from __future__ import annotations

import abc
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..io.image_ops import LetterboxMeta, letterbox_blob
from .postprocess import Detections, class_wise_nms, decode_predictions

__all__ = ["Detector", "DetectorTiming", "DetectorSpec"]


@dataclass
class DetectorTiming:
    """Per-call timings in milliseconds, accumulated by the runtime metrics."""

    preprocess_ms: float = 0.0
    inference_ms: float = 0.0
    postprocess_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return self.preprocess_ms + self.inference_ms + self.postprocess_ms

    def as_dict(self) -> Dict[str, float]:
        return {
            "preprocess_ms": round(self.preprocess_ms, 3),
            "inference_ms": round(self.inference_ms, 3),
            "postprocess_ms": round(self.postprocess_ms, 3),
            "total_ms": round(self.total_ms, 3),
        }


@dataclass
class DetectorSpec:
    """What the registry hands to a backend: file, input shape, class names, thresholds."""

    name: str
    weights: str
    input_size: int = 640
    precision: str = "fp32"
    num_threads: int = 0
    providers: Sequence[str] = ("CPUExecutionProvider",)
    classes: Sequence[str] = ("object",)
    score_thresh: float = 0.3
    iou_thresh: float = 0.5
    max_dets: int = 300
    strides: Sequence[int] = (8, 16, 32)
    output_names: Sequence[str] = ()
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_classes(self) -> int:
        return len(self.classes)


class Detector(abc.ABC):
    """Abstract detector. Subclasses implement ``_run`` (raw head outputs)."""

    spec: DetectorSpec

    def __init__(self, spec: DetectorSpec):
        self.spec = spec
        self._warmed = False
        self.last_timing = DetectorTiming()

    # -- required by subclasses -------------------------------------------- #
    @abc.abstractmethod
    def _run(self, blob: np.ndarray) -> List[np.ndarray]:
        """Run the network; return per-level raw head arrays."""

    @abc.abstractmethod
    def close(self) -> None:
        """Release the underlying session / model."""

    # -- shared behaviour --------------------------------------------------- #
    @property
    def input_size(self) -> int:
        return int(self.spec.input_size)

    @property
    def shape(self) -> tuple:
        """Network input shape as ``(1, 3, H, W)``."""
        return (1, 3, self.input_size, self.input_size)

    def preprocess(self, frame_bgr: np.ndarray) -> tuple:
        """Letterbox + normalise a BGR frame. Returns ``(blob, meta)``."""
        return letterbox_blob(frame_bgr, (self.input_size, self.input_size))

    def postprocess(self, level_preds: Sequence[np.ndarray]) -> Detections:
        """Decode + class-wise NMS using the shared numpy implementation."""
        det = decode_predictions(
            level_preds,
            strides=self.spec.strides,
            score_thresh=self.spec.score_thresh,
            num_classes=self.spec.num_classes,
        )
        return class_wise_nms(det, iou_thresh=self.spec.iou_thresh, max_dets=self.spec.max_dets)

    def warmup(self, iters: Optional[int] = None) -> None:
        """Run the graph a few times so allocation and kernel selection are settled.

        The first ONNX Runtime inference on a 640x640 graph costs ~5-10x a steady
        state call (memory arena growth, kernel autotuning); every FPS number in
        docs/RESULTS.md is measured after this warmup, and the bench script prints
        the difference so the choice is visible.
        """
        n = int(iters if iters is not None else self.spec.extra.get("warmup_iters", 5))
        blob = np.zeros(self.shape, dtype=np.float32)
        for _ in range(max(0, n)):
            self._run(blob)
        self._warmed = True

    def infer(self, blob: np.ndarray) -> Detections:
        """Run one already-letterboxed blob and return network-space detections."""
        if blob.shape != self.shape:
            raise ValueError(f"expected blob {self.shape}, got {blob.shape}")
        t0 = time.perf_counter()
        level_preds = self._run(np.ascontiguousarray(blob, dtype=np.float32))
        t1 = time.perf_counter()
        det = self.postprocess(level_preds)
        t2 = time.perf_counter()
        det.meta.update(precision=self.spec.precision, input_size=self.input_size)
        self.last_timing = DetectorTiming(
            preprocess_ms=self.last_timing.preprocess_ms,
            inference_ms=(t1 - t0) * 1e3,
            postprocess_ms=(t2 - t1) * 1e3,
        )
        return det

    def infer_frame(self, frame_bgr: np.ndarray) -> tuple:
        """Convenience path: BGR frame in, ``(Detections, LetterboxMeta)`` out.

        Boxes are returned in the ORIGINAL frame's pixel space, clipped to it, which
        is what every task module and the dashboard overlay expect. The timing split
        is kept honest: letterboxing is preprocess, the inverse mapping + clipping
        is folded into postprocess (it is geometry, not inference).
        """
        t0 = time.perf_counter()
        blob, meta = self.preprocess(frame_bgr)
        t1 = time.perf_counter()
        det = self.infer(blob)
        t2 = time.perf_counter()
        det.boxes = meta.to_original(det.boxes)
        det.boxes[:, [0, 2]] = np.clip(det.boxes[:, [0, 2]], 0, meta.orig_w)
        det.boxes[:, [1, 3]] = np.clip(det.boxes[:, [1, 3]], 0, meta.orig_h)
        t3 = time.perf_counter()
        self.last_timing = DetectorTiming(
            preprocess_ms=(t1 - t0) * 1e3,
            inference_ms=self.last_timing.inference_ms,
            postprocess_ms=self.last_timing.postprocess_ms + (t3 - t2) * 1e3,
        )
        return det, meta

    def info(self) -> Dict[str, Any]:
        """Model metadata for ``/api/state``, the run manifest and RESULTS.md."""
        return {
            "name": self.spec.name,
            "weights": self.spec.weights,
            "precision": self.spec.precision,
            "input_size": self.input_size,
            "classes": list(self.spec.classes),
            "strides": list(self.spec.strides),
            "num_threads": self.spec.num_threads,
            "warmed": self._warmed,
        }

    def __enter__(self) -> "Detector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
