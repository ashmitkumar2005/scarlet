"""Model registry: name -> backend + weights + input spec.

Purpose
    The one place that knows which file implements which task at which precision, and
    the only place that decides between the onnxruntime and torch backends. Callers
    ask for ``build_detector("shelf", cfg)`` and get a ready :class:`Detector`.

Inputs
    ``config.Config`` (model paths, thresholds, thread caps, precision) and a task
    name (``shelf`` | ``queue`` | ``cloud``).

Outputs
    :class:`retail_intel.models.base.DetectorSpec` and a constructed ``Detector``.

Callers
    ``pipeline.pipeline``, ``cli.py``, ``scripts/benchmark_device.py``,
    ``scripts/run_e2e_demo.sh`` (through the CLI).

Verification
    ``tests/test_registry.py`` asserts the weight path chosen for each (task,
    precision) pair, that ``build_detector(..., backend="torch")`` raises a clear
    error when a training-only dependency is missing, and that the registry never
    imports torch at module import time (the serving path must stay light).
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..config import Config, ModelTaskCfg
from ..logging_setup import get_logger
from .base import Detector, DetectorSpec

log = get_logger("models.registry")

__all__ = ["task_spec", "build_detector", "resolve_weights", "manifest", "TASK_NAMES"]

TASK_NAMES = ("shelf", "queue", "cloud")


def resolve_weights(task: str, cfg: Config, precision: Optional[str] = None) -> str:
    """Absolute path of the weight file to load for ``task`` at ``precision``.

    ``cloud`` is accuracy-baseline only and therefore FP32-only by construction.
    """
    tcfg: ModelTaskCfg = cfg.model.task(task)
    prec = (precision or cfg.infer.precision).lower()
    if task == "cloud":
        rel = tcfg.onnx_fp32
    elif prec == "int8":
        rel = tcfg.onnx_int8 or tcfg.onnx_fp32
    else:
        rel = tcfg.onnx_fp32
    root = Path(cfg.source_path).resolve().parent.parent if cfg.source_path else Path.cwd()
    return str(root / rel) if not os.path.isabs(rel) else rel


def task_spec(
    task: str,
    cfg: Config,
    precision: Optional[str] = None,
    weights: Optional[str] = None,
    num_threads: Optional[int] = None,
    score_thresh: Optional[float] = None,
    iou_thresh: Optional[float] = None,
    max_dets: Optional[int] = None,
) -> DetectorSpec:
    """Build the :class:`DetectorSpec` for a task, applying config then call overrides."""
    if task not in TASK_NAMES:
        raise ValueError(f"unknown task {task!r}; expected one of {TASK_NAMES}")
    tcfg: ModelTaskCfg = cfg.model.task(task)
    prec = (precision or cfg.infer.precision).lower()
    weight_path = str(weights or resolve_weights(task, cfg, prec))
    input_size = int(tcfg.input_size or cfg.infer.input_size)
    if weights and weight_path.endswith(".onnx"):
        # Evaluating an explicit ONNX file (the cloud baseline, say) must use that graph's
        # own input size, not the profile's: feeding 640 px blobs to a 512 px graph is an
        # onnxruntime "Got: 640 Expected: 512" error, which is how this was found.
        try:
            import onnx  # local import: only needed when a caller points at a specific file

            graph = onnx.load(weight_path, load_external_data=False)
            dims = graph.graph.input[0].type.tensor_type.shape.dim
            spatial = int(dims[-1].dim_value or 0)
            if spatial > 0:
                input_size = spatial
        except Exception:  # noqa: BLE001 - a missing onnx install must not break the registry
            pass
    spec = DetectorSpec(
        name=tcfg.name or task,
        weights=weight_path,
        input_size=input_size,
        precision=prec if task != "cloud" else "fp32",
        num_threads=int(cfg.infer.num_threads if num_threads is None else num_threads),
        providers=tuple(cfg.infer.providers),
        classes=tuple(tcfg.classes),
        score_thresh=float(
            score_thresh if score_thresh is not None
            else (tcfg.score_thresh if tcfg.score_thresh is not None else cfg.infer.score_thresh)
        ),
        iou_thresh=float(cfg.infer.iou_thresh if iou_thresh is None else iou_thresh),
        max_dets=int(cfg.infer.max_dets if max_dets is None else max_dets),
        strides=(8, 16, 32),
        output_names=tuple(tcfg.output_names) or ("head8", "head16", "head32"),
        extra={
            "warmup_iters": cfg.infer.warmup_iters,
            "width_mult": tcfg.width_mult,
            "arch": tcfg.arch,
            "family": getattr(tcfg, "family", "tinydet"),
            "person_label": 1,
        },
    )
    return spec


def build_detector(
    task: str,
    cfg: Config,
    backend: str = "auto",
    precision: Optional[str] = None,
    weights: Optional[str] = None,
    num_threads: Optional[int] = None,
    warmup: bool = True,
    **overrides: Any,
) -> Detector:
    """Construct a detector. ``backend`` is ``auto`` | ``onnx`` | ``torch``.

    ``auto`` prefers onnxruntime whenever the artifact exists, because that is the
    deployed path: benchmark numbers must be produced by the same backend the demo
    uses. Torch is used for training-time evaluation and for parity checks.
    """
    spec = task_spec(task, cfg, precision=precision, weights=weights, num_threads=num_threads, **overrides)
    chosen = backend.lower()
    if chosen == "auto":
        chosen = "onnx" if os.path.exists(spec.weights) and spec.weights.endswith(".onnx") else "torch"
    if chosen == "onnx":
        from .detector_onnx import OnnxDetector  # lazy: keeps torch out of this import path

        det: Detector = OnnxDetector(spec)
    elif chosen == "torch":
        from .detector_torch import TorchDetector  # lazy: training-only dependency

        det = TorchDetector(spec)
    else:
        raise ValueError(f"unknown backend {backend!r}; expected auto|onnx|torch")
    if warmup:
        det.warmup(cfg.infer.warmup_iters)
    log.info(
        "detector ready",
        extra={
            "stage": "registry",
            "task": task,
            "backend": chosen,
            "weights": os.path.basename(spec.weights),
            "precision": spec.precision,
            "input_size": spec.input_size,
            "threads": spec.num_threads,
        },
    )
    return det


def manifest(cfg: Config) -> Dict[str, Any]:
    """Artifact inventory (paths, sizes, existence) for ``/api/state`` and docs."""
    out: Dict[str, Any] = {}
    for task in TASK_NAMES:
        tcfg = cfg.model.task(task)
        entry: Dict[str, Any] = {"classes": list(tcfg.classes), "width_mult": tcfg.width_mult, "files": {}}
        for key in ("ckpt", "onnx_fp32", "onnx_int8"):
            rel = getattr(tcfg, key)
            if not rel:
                continue
            path = cfg.path(str(rel))
            entry["files"][key] = {
                "path": str(path),
                "exists": path.exists(),
                "size_mb": round(path.stat().st_size / (1024 * 1024), 3) if path.exists() else 0.0,
            }
        out[task] = entry
    return out
