"""One frame in, one FrameResult out: both tasks, shared geometry, no egress.

Purpose
    The composition point. It owns the two detectors, the ROI objects and the queue
    counter, and turns a captured frame into the single JSON object the dashboard,
    the database and the tests consume. Everything the two tasks share (letterbox
    metadata, timings, model ids) is computed once here rather than twice.

Inputs
    ``Config`` and a :class:`retail_intel.io.video_source.Frame` (or a raw BGR array).

Outputs
    :class:`retail_intel.pipeline.frame_result.FrameResult`, fully populated.

Callers
    ``pipeline.scheduler`` (live path), ``cli.py demo``, ``scripts/benchmark_device.py``,
    ``tests/test_pipeline_smoke.py``.

Verification
    ``tests/test_pipeline_smoke.py`` runs 12 frames of the sample clip and validates
    every FrameResult; ``tests/test_privacy_no_egress.py`` runs >=50 frames with all
    non-loopback sockets raising and asserts the run completes. The screenshot and the
    sample JSON in docs/WALKTHROUGH.md come from this class.

Why two detectors and not one
    A single multi-class detector was considered and rejected: SKU-110K products at
    640x640 are ~20 px objects and MOT17 pedestrians are ~150 px objects, and one
    anchor-free head with a shared size-prior cannot serve both without either
    starving small objects (stride 32 head) or wasting compute (stride 8 head on a
    150 px person). Two 1-2 MB models cost less than the accuracy they buy, and they
    can be scheduled independently. See docs/DECISIONS.md#two-detectors.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..config import Config
from ..logging_setup import get_logger
from ..models.base import Detector
from ..tasks.queue.counter import QueueCounter, QueueState
from ..tasks.queue.roi import ROI
from ..tasks.shelf.gap_detect import GapBox, detect_gaps
from ..tasks.shelf.shelf_geometry import estimate_rows
from .frame_result import DetectorInfo, FrameResult, QueuePanel, RuntimeStats, ShelfPanel

log = get_logger("pipeline")

__all__ = ["FramePipeline"]


class FramePipeline:
    """Holds the models and per-camera state; ``process`` is the per-frame entry point."""

    def __init__(
        self,
        cfg: Config,
        shelf_detector: Optional[Detector] = None,
        queue_detector: Optional[Detector] = None,
        auto_build: bool = True,
    ):
        self.cfg = cfg
        self.queue_roi = ROI.from_config(cfg.video.queue_roi, anchor=cfg.queue.anchor, name="queue")
        # The shelf ROI is matched on box centres: a product belongs to the shelf area
        # if its middle is inside it, which tolerates a box that slightly overhangs the
        # aisle boundary.
        self.shelf_roi = ROI.from_config(cfg.video.shelf_roi, anchor="center", name="shelf")
        self.shelf_detector = shelf_detector
        self.queue_detector = queue_detector
        self._auto_build = auto_build and (shelf_detector is None or queue_detector is None)
        if self._auto_build:
            from ..models import registry

            if self.shelf_detector is None:
                self.shelf_detector = registry.build_detector("shelf", cfg)
            if self.queue_detector is None:
                self.queue_detector = registry.build_detector("queue", cfg)
        self.counter = QueueCounter(cfg.queue, self.queue_roi)
        self.frame_count = 0
        self.gap_events_total = 0
        self._start = time.time()
        self._last_image = None

    # -- helpers ------------------------------------------------------------ #
    def _shelf_boxes(self, boxes: np.ndarray, scores: np.ndarray, w: int, h: int):
        """Keep only detections inside the configured shelf area."""
        if boxes.size == 0:
            return boxes, scores
        mask = self.shelf_roi.contains_boxes(boxes, w, h)
        return boxes[mask], scores[mask]

    def _shelf_panel(self, boxes: np.ndarray, scores: np.ndarray, img_w: int, img_h: int) -> tuple:
        """Run gap detection and build the shelf panel payload."""
        t0 = time.perf_counter()
        gaps: List[GapBox] = detect_gaps(boxes, scores, img_w, img_h, self.cfg.shelf)
        rows = estimate_rows(boxes, band_frac=self.cfg.shelf.row_band_frac, min_boxes=self.cfg.shelf.min_row_boxes)
        gap_ms = (time.perf_counter() - t0) * 1e3
        # Product boxes travel with the payload so the dashboard can draw the stocked
        # shelf. Integer pixels: 300 boxes cost ~7 KB, still an order of magnitude
        # below the payload ceiling the privacy test enforces.
        show = boxes[:400]
        panel = ShelfPanel(
            gap_count=len(gaps),
            detections=int(boxes.shape[0]),
            rows=len(rows),
            gaps=[g.as_dict() for g in gaps],
            row_geometry=[r.as_dict() for r in rows],
            roi=[[round(float(x), 4), round(float(y), 4)] for x, y in self.shelf_roi.polygon],
            boxes=[[int(x1), int(y1), int(x2), int(y2)] for x1, y1, x2, y2 in show],
        )
        return panel, gap_ms

    # -- main entry point --------------------------------------------------- #
    def process(
        self,
        image: np.ndarray,
        frame_id: int,
        ts: Optional[float] = None,
        source: str = "",
        runtime: Optional[RuntimeStats] = None,
    ) -> FrameResult:
        """Run both tasks on one BGR frame and return the schema'd result."""
        ts = time.time() if ts is None else float(ts)
        h, w = image.shape[:2]
        assert self.shelf_detector is not None and self.queue_detector is not None
        self._last_image = image.copy()

        t_start = time.perf_counter()
        shelf_det, meta = self.shelf_detector.infer_frame(image)
        shelf_t = self.shelf_detector.last_timing
        queue_det, _ = self.queue_detector.infer_frame(image)
        queue_t = self.queue_detector.last_timing

        sboxes, sscores = self._shelf_boxes(shelf_det.boxes, shelf_det.scores, w, h)
        panel, gap_ms = self._shelf_panel(sboxes, sscores, w, h)

        state: QueueState = self.counter.update(
            queue_det.boxes, queue_det.scores, frame_id=frame_id, frame_w=w, frame_h=h, ts=ts
        )
        total_ms = (time.perf_counter() - t_start) * 1e3
        self.frame_count += 1
        self.gap_events_total += panel.gap_count

        rt = runtime if runtime is not None else RuntimeStats(
            frames_total=self.frame_count, uptime_s=time.time() - self._start
        )
        result = FrameResult(
            frame_id=int(frame_id),
            ts=ts,
            source=source,
            image_size=[int(w), int(h)],
            letterbox=meta.as_dict(),
            shelf=panel,
            queue=QueuePanel(
                count=state.count,
                count_raw=state.count_raw,
                count_tracked=state.count_tracked,
                wait_min=state.wait_min,
                arrival_rate_per_min=state.arrival_rate_per_min,
                service_rate_per_min=state.service_rate_per_min,
                rate_source=state.rate_source,
                inside_ids=list(state.inside_ids),
                tracks=list(state.tracks),
                persons_in_frame=state.persons_in_frame,
                roi=[[round(float(x), 4), round(float(y), 4)] for x, y in self.queue_roi.polygon],
            ),
            timing={
                "shelf_infer_ms": shelf_t.inference_ms,
                "shelf_post_ms": shelf_t.postprocess_ms,
                "queue_infer_ms": queue_t.inference_ms,
                "queue_post_ms": queue_t.postprocess_ms,
                "gap_detect_ms": gap_ms,
                "total_ms": total_ms,
            },
            runtime=rt,
            model=DetectorInfo(
                shelf=self.shelf_detector.spec.name,
                queue=self.queue_detector.spec.name,
                precision=self.shelf_detector.spec.precision,
                input_size=self.shelf_detector.input_size,
                threads=int(self.shelf_detector.spec.num_threads),
            ),
        )
        return result

    # -- lifecycle ---------------------------------------------------------- #
    def reset_stream_state(self) -> None:
        """Clear tracker/smoothing state (new clip or new camera on the same process)."""
        self.counter.reset()
        self.frame_count = 0

    def info(self) -> Dict[str, Any]:
        """Model and ROI identity, for ``/api/state`` and the run manifest."""
        return {
            "shelf_model": self.shelf_detector.info() if self.shelf_detector else {},
            "queue_model": self.queue_detector.info() if self.queue_detector else {},
            "queue_roi": self.queue_roi.as_dict(),
            "shelf_roi": self.shelf_roi.as_dict(),
            "counter": self.counter.stats(),
        }

    def close(self) -> None:
        """Release both detector sessions."""
        for det in (self.shelf_detector, self.queue_detector):
            if det is not None:
                det.close()

    # -- local preview (opt-in, loopback only) ------------------------------- #
    def last_frame(self) -> Optional[np.ndarray]:
        """The most recently processed BGR frame, or None before the first frame.

        Used only by the opt-in local preview endpoint (``privacy.allow_local_preview``).
        It is never serialised into FrameResult and never leaves the device.
        """
        if self._last_image is None:
            return None
        return self._last_image.copy()