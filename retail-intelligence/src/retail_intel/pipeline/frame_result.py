"""FrameResult: the frozen JSON contract between the pipeline and everything else.

Purpose
    One dataclass tree, one ``to_json``, one version number. The WebSocket payload, the
    SQLite rows, the benchmark harness and the tests all speak this schema, so a field
    rename cannot silently break the dashboard (``tests/test_pipeline_smoke.py`` freezes
    the key set and compares against ``SCHEMA_VERSION``).

Inputs
    Filled by :mod:`retail_intel.pipeline.pipeline` after both tasks run for a frame.

Outputs
    ``FrameResult.to_dict()`` / ``.to_json()`` — JSON-safe, round-trip stable, with
    fl(oats) rounded so payload size stays small at 4-15 messages/second.

Callers
    ``pipeline.pipeline``, ``pipeline.scheduler``, ``server.app``, ``server.ws_hub``,
    ``storage.events``, ``scripts/benchmark_device.py``.

Verification
    ``tests/test_pipeline_smoke.py`` asserts: the schema version matches
    ``retail_intel.SCHEMA_VERSION``, every key in the frozen list is present, the JSON
    round-trips, and no field contains a raw image buffer or any per-pixel data — the
    privacy guarantee is structural, not a promise.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from .. import SCHEMA_VERSION

__all__ = [
    "FrameResult",
    "ShelfPanel",
    "QueuePanel",
    "RuntimeStats",
    "DetectorInfo",
    "PRIVACY_FIELDS",
    "FROZEN_KEYS",
]

# Keys guaranteed to exist at the top level of every FrameResult payload.
# tests/test_pipeline_smoke.py diffs against this list; adding a key is a schema bump.
FROZEN_KEYS = (
    "schema_version",
    "frame_id",
    "ts",
    "source",
    "image_size",
    "letterbox",
    "shelf",
    "queue",
    "timing",
    "runtime",
    "model",
    "privacy",
)

# What may ever leave the device, and only when privacy.allow_aggregate_upload is true:
# integer counts. No boxes, no ids, no crops, no hashes.
PRIVACY_FIELDS = ("gap_count", "queue_count", "wait_min", "frames_total")


@dataclass
class DetectorInfo:
    """Which models produced this frame (so a stored frame is self-describing)."""

    shelf: str = ""
    queue: str = ""
    precision: str = "fp32"
    input_size: int = 640
    threads: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ShelfPanel:
    """Everything the dashboard's shelf panel shows.

    ``boxes`` is the ROI-filtered product detections as ``[x1, y1, x2, y2]`` integer
    pixels — the same geometry the gap detector consumed, so the dashboard can draw the
    stocked shelf a human sees instead of empty row bands. It is boxes, not pixels:
    ``tests/test_privacy_no_egress.py`` still asserts every payload leaf is a small
    number and the whole message stays well under a frame's worth of bytes.
    """

    gap_count: int = 0
    detections: int = 0
    rows: int = 0
    gaps: List[Dict[str, Any]] = field(default_factory=list)
    row_geometry: List[Dict[str, Any]] = field(default_factory=list)
    roi: List[List[float]] = field(default_factory=list)
    boxes: List[List[int]] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "gap_count": int(self.gap_count),
            "detections": int(self.detections),
            "rows": int(self.rows),
            "gaps": self.gaps,
            "row_geometry": self.row_geometry,
            "roi": self.roi,
            "boxes": self.boxes,
        }


@dataclass
class QueuePanel:
    """Everything the dashboard's queue panel shows."""

    count: int = 0
    count_raw: int = 0
    count_tracked: int = 0
    wait_min: float = 0.0
    arrival_rate_per_min: float = 0.0
    service_rate_per_min: float = 4.0
    rate_source: str = "service"
    inside_ids: List[int] = field(default_factory=list)
    tracks: List[Dict[str, Any]] = field(default_factory=list)
    persons_in_frame: int = 0
    roi: List[List[float]] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "count": int(self.count),
            "count_raw": int(self.count_raw),
            "count_tracked": int(self.count_tracked),
            "wait_min": round(float(self.wait_min), 2),
            "arrival_rate_per_min": round(float(self.arrival_rate_per_min), 2),
            "service_rate_per_min": round(float(self.service_rate_per_min), 2),
            "rate_source": self.rate_source,
            "inside_ids": list(self.inside_ids),
            "tracks": self.tracks,
            "persons_in_frame": int(self.persons_in_frame),
            "roi": self.roi,
        }


@dataclass
class RuntimeStats:
    """Live throughput numbers shown in the dashboard header."""

    fps: float = 0.0
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    frames_total: int = 0
    frames_dropped: int = 0
    uptime_s: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "fps": round(float(self.fps), 2),
            "latency_p50_ms": round(float(self.latency_p50_ms), 2),
            "latency_p95_ms": round(float(self.latency_p95_ms), 2),
            "frames_total": int(self.frames_total),
            "frames_dropped": int(self.frames_dropped),
            "uptime_s": round(float(self.uptime_s), 1),
        }


@dataclass
class FrameResult:
    """The result of running both tasks on exactly one frame."""

    frame_id: int
    ts: float
    source: str = ""
    schema_version: int = SCHEMA_VERSION
    image_size: List[int] = field(default_factory=lambda: [0, 0])
    letterbox: Dict[str, float] = field(default_factory=dict)
    shelf: ShelfPanel = field(default_factory=ShelfPanel)
    queue: QueuePanel = field(default_factory=QueuePanel)
    timing: Dict[str, float] = field(default_factory=dict)
    runtime: RuntimeStats = field(default_factory=RuntimeStats)
    model: DetectorInfo = field(default_factory=DetectorInfo)
    privacy: Dict[str, Any] = field(default_factory=lambda: {"egress": "none", "frames_egressed": 0})

    # -- serialisation ------------------------------------------------------ #
    def to_dict(self) -> Dict[str, Any]:
        """JSON-ready dict in the frozen key order."""
        return {
            "schema_version": int(self.schema_version),
            "frame_id": int(self.frame_id),
            "ts": round(float(self.ts), 3),
            "source": self.source,
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
            "letterbox": {k: round(float(v), 4) for k, v in self.letterbox.items()},
            "shelf": self.shelf.as_dict(),
            "queue": self.queue.as_dict(),
            "timing": {k: round(float(v), 3) for k, v in self.timing.items()},
            "runtime": self.runtime.as_dict(),
            "model": self.model.as_dict(),
            "privacy": dict(self.privacy),
        }

    def to_json(self, compact: bool = True) -> str:
        """Serialise; compact by default because this goes over the WebSocket at 4 Hz."""
        return json.dumps(self.to_dict(), separators=(",", ":") if compact else (", ", ": "))

    # -- aggregation -------------------------------------------------------- #
    def aggregate(self) -> Dict[str, int]:
        """The only data shape this system is ever allowed to transmit."""
        return {
            "gap_count": int(self.shelf.gap_count),
            "queue_count": int(self.queue.count),
            "wait_min": int(round(self.queue.wait_min)),
            "frames_total": int(self.runtime.frames_total),
        }

    def is_valid(self) -> bool:
        """Structural self-check used by the privacy test and the API contract test."""
        d = self.to_dict()
        if set(FROZEN_KEYS) - set(d):
            return False
        if d["schema_version"] != SCHEMA_VERSION:
            return False
        for gap in d["shelf"]["gaps"]:
            box = gap.get("box")
            if not box or len(box) != 4:
                return False
            if not all(isinstance(float(v), float) for v in box):
                return False
        return True