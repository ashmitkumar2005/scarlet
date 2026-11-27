"""End-to-end pipeline smoke test: sample clip -> valid FrameResults, frozen schema.

Purpose
    The one test that proves the two task chains, the letterbox geometry, the scheduler
    and the JSON schema all work together on a real video file (the bundled demo clip
    when it exists, a synthetic clip otherwise).

Inputs
    ``any_clip`` and stub detectors from ``conftest``; the schema constants from
    ``retail_intel``.

Outputs
    Assertions only.

Callers
    ``make test``.

Verification
    This *is* the integration verification for ``pipeline/`` — the per-module unit tests
    live in the other files.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import retail_intel
from retail_intel.config import Config
from retail_intel.pipeline.frame_result import FROZEN_KEYS, FrameResult
from retail_intel.pipeline.pipeline import FramePipeline
from retail_intel.pipeline.scheduler import PipelineScheduler


def _pipeline(cfg: Config, stub_shelf_detector, stub_queue_detector) -> FramePipeline:
    """Pipeline wired to the stub detectors (no checkpoints, no dataset)."""
    return FramePipeline(cfg, shelf_detector=stub_shelf_detector, queue_detector=stub_queue_detector)


def test_pipeline_produces_valid_frame_results(cfg, stub_shelf_detector, blind_queue_detector, shelf_frame):
    """Twelve frames through the full pipeline: schema, geometry and counts all sane.

    The queue detector is the blind stub here so the queue panel is genuinely empty:
    a shelf-only frame must report zero people, and the assertion is only meaningful
    with a detector that reports nothing.
    """
    pipeline = _pipeline(cfg, stub_shelf_detector, blind_queue_detector)
    try:
        results = [
            pipeline.process(shelf_frame, frame_id=i, ts=1000.0 + i * 0.1, source="unit-test") for i in range(12)
        ]
    finally:
        pipeline.close()

    assert all(isinstance(r, FrameResult) for r in results)
    assert all(r.is_valid() for r in results)
    assert [r.frame_id for r in results] == list(range(12))
    assert all(r.schema_version == retail_intel.SCHEMA_VERSION for r in results)

    last = results[-1]
    assert last.image_size == [shelf_frame.shape[1], shelf_frame.shape[0]]
    assert last.letterbox["ratio"] > 0
    # The synthetic shelf has exactly one hole, and the stub reports the real boxes.
    assert last.shelf.gap_count >= 1
    assert last.shelf.detections > 0
    # Nobody in the shelf frame: the queue count must be zero, not garbage.
    assert last.queue.count == 0
    assert last.privacy["frames_egressed"] == 0


def test_frozen_schema_keys_and_json_roundtrip(cfg, stub_shelf_detector, stub_queue_detector, shelf_frame):
    """Every frozen key is present and the payload survives a JSON round-trip."""
    pipeline = _pipeline(cfg, stub_shelf_detector, stub_queue_detector)
    try:
        result = pipeline.process(shelf_frame, frame_id=1, ts=1.0)
    finally:
        pipeline.close()
    payload = result.to_dict()
    assert set(FROZEN_KEYS).issubset(payload.keys())
    again = json.loads(result.to_json())
    assert again == payload
    # No image content can hide in the schema: only numbers, strings and lists of them.
    def leaves(obj):
        if isinstance(obj, dict):
            for v in obj.values():
                yield from leaves(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                yield from leaves(v)
        else:
            yield obj

    assert all(isinstance(v, (int, float, str, bool, type(None))) for v in leaves(payload))


def test_aggregate_is_counts_only(cfg, stub_shelf_detector, stub_queue_detector, shelf_frame):
    """The only transmissible payload never contains a box, an id or a pixel."""
    pipeline = _pipeline(cfg, stub_shelf_detector, stub_queue_detector)
    try:
        agg = pipeline.process(shelf_frame, frame_id=3, ts=3.0).aggregate()
    finally:
        pipeline.close()
    assert set(agg) == {"gap_count", "queue_count", "wait_min", "frames_total"}
    assert all(isinstance(v, int) for v in agg.values())


def test_scheduler_threads_over_a_clip(cfg, stub_shelf_detector, stub_queue_detector, any_clip):
    """The threaded scheduler drains a real video file and reports monotone frame ids."""
    pipeline = _pipeline(cfg, stub_shelf_detector, stub_queue_detector)
    seen = []
    scheduler = PipelineScheduler(cfg, pipeline, on_result=seen.append, source=str(any_clip), max_frames=24)
    try:
        scheduler.start()
        deadline = 40.0
        import time

        t0 = time.time()
        while len(seen) < 24 and time.time() - t0 < deadline:
            time.sleep(0.1)
    finally:
        scheduler.stop()
        pipeline.close()

    assert len(seen) >= 8, f"only {len(seen)} frames processed in {deadline}s"
    ids = [r.frame_id for r in seen]
    assert ids == sorted(ids)
    assert all(r.is_valid() for r in seen)
    snap = scheduler.metrics.snapshot()
    assert snap["fps"] > 0
    assert snap["frames"] == len(seen)


def test_scheduler_run_blocking_counts_frames(cfg, stub_shelf_detector, stub_queue_detector, any_clip):
    """The synchronous path (used by the benchmark) returns exactly what was requested."""
    pipeline = _pipeline(cfg, stub_shelf_detector, stub_queue_detector)
    scheduler = PipelineScheduler(cfg, pipeline, source=str(any_clip))
    try:
        results = scheduler.run_blocking(max_frames=6)
    finally:
        pipeline.close()
    assert len(results) == 6
    assert all(r.timing["total_ms"] > 0 for r in results)


def test_real_models_run_when_available(cfg, any_clip):
    """If both INT8 models exist, run 3 real frames through them (else skip)."""
    from retail_intel.models import registry

    for task in ("shelf", "queue"):
        path = cfg.path(cfg.model.task(task).onnx_int8)
        if not path.exists():
            pytest.skip(f"{task} INT8 model not exported yet ({path})")
    pipeline = FramePipeline(cfg)
    try:
        scheduler = PipelineScheduler(cfg, pipeline, source=str(any_clip))
        results = scheduler.run_blocking(max_frames=3)
    finally:
        pipeline.close()
    assert len(results) == 3
    assert all(r.is_valid() for r in results)
    assert results[-1].model.precision == cfg.infer.precision
