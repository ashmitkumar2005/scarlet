"""Pipeline subpackage: frame -> FrameResult, threading, runtime metrics.

Purpose
    Namespace marker and re-exports. Importing this package must stay cheap and
    cloud-free: it pulls nothing that can open a socket and never imports torch
    (the detectors arrive through ``models.registry`` as already-built objects or are
    built lazily inside :class:`FramePipeline`).

Inputs
    none.
Outputs
    ``FramePipeline``, ``PipelineScheduler``, ``FrameResult``, ``RuntimeMetrics``.
Callers
    ``retail_intel.cli``, ``retail_intel.server.app``, scripts, tests.
Verification
    ``tests/test_privacy_no_egress.py`` imports this package under a socket ban and
    asserts ``requests``/``httpx``/``urllib.request`` never enter ``sys.modules``.
"""

from __future__ import annotations

from .frame_result import FrameResult, QueuePanel, RuntimeStats, ShelfPanel
from .metrics_runtime import RuntimeMetrics
from .pipeline import FramePipeline

__all__ = [
    "FramePipeline",
    "FrameResult",
    "ShelfPanel",
    "QueuePanel",
    "RuntimeStats",
    "RuntimeMetrics",
]