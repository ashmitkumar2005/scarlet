"""Polygon ROI: point-in-polygon test, ROI editing I/O, and ROI-aware counting.

Purpose
    The queue is not "every person in the frame" — it is the people standing in the
    checkout lane. This module owns the polygon that defines the lane, the test that
    decides whether a person is inside it, and the tiny annotation format the editing
    helper writes so the ROI is a real, editable, versioned artefact.

Inputs
    A ``(K, 2)`` polygon in *normalised* coordinates (0..1), plus person boxes and the
    frame size to project it onto.

Outputs
    ``ROI`` objects with ``contains_points`` / ``contains_boxes``; JSON annotation
    files ``{image_size, polygon, anchor, notes}``.

Callers
    ``tasks.queue.counter``, ``pipeline.pipeline``, ``scripts/make_queue_labels.py``,
    ``server.static`` (the ROI is sent to the browser so the overlay draws the same
    polygon the server counts with).

Verification
    ``tests/test_roi.py``: point-in-polygon agrees with a brute-force ray cast on
    random polygons, the boundary convention is inclusive, normalised<->pixel
    round-trips, and a known scene (person inside / on the edge / outside) classifies
    as expected with the ``bottom_center`` anchor.

Point-in-polygon
    Standard crossing-number (Jordan curve) test. For each edge ``(xi, yi) ->
    (xj, yj)``, the ray ``+x`` from the query point crosses the edge iff
    ``(yi > y) != (yj > y)`` and the intersection x is greater than ``x``. Summing
    crossings modulo 2 gives inside/outside. The half-open convention on ``y``
    (``>`` on one side, ``<=`` implicitly on the other) is what makes a vertex shared
    by two edges count exactly once — the classic off-by-one in this test.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ...logging_setup import get_logger

log = get_logger("queue.roi")

__all__ = ["ROI", "load_roi", "save_roi", "default_roi_for"]


def _points_in_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Crossing-number test for ``(N, 2)`` points against a ``(K, 2)`` polygon.

    Vectorised over points and edges: for N=20 people and K=4-8 vertices this is a
    handful of numpy ops, which is why the per-frame cost is negligible.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    poly = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    if poly.shape[0] < 3 or pts.shape[0] == 0:
        return np.zeros((pts.shape[0],), dtype=bool)
    x = pts[:, 0][:, None]
    y = pts[:, 1][:, None]
    xi, yi = poly[:, 0][None, :], poly[:, 1][None, :]
    xj, yj = np.roll(poly[:, 0], -1)[None, :], np.roll(poly[:, 1], -1)[None, :]
    # Half-open y comparison: an edge is "straddled" when exactly one endpoint is
    # strictly above the point. Shared vertices therefore contribute one crossing.
    straddle = (yi > y) != (yj > y)
    # x coordinate where the edge crosses the horizontal line through the point.
    with np.errstate(divide="ignore", invalid="ignore"):
        x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
    crossings = np.where(straddle & (x < x_cross), 1, 0).sum(axis=1)
    return (crossings % 2) == 1


@dataclass(frozen=True)
class ROI:
    """A normalised polygon plus the anchor rule used to decide "is this person in it".

    ``anchor`` selects the point of a box that must fall inside the polygon:

    * ``bottom_center`` (default) — where the person's feet are. This is the geometric
      proxy for the floor position, and it is the only anchor that does not count a
      person walking *past* the lane at its near edge.
    * ``center`` — box centre; useful for overhead cameras.
    * ``top_center`` — head position; useful when a counter or divider occludes feet.
    """

    polygon: Tuple[Tuple[float, float], ...]
    anchor: str = "bottom_center"
    name: str = "queue"

    # -- geometry ----------------------------------------------------------- #
    def to_pixels(self, width: int, height: int) -> np.ndarray:
        """Project the normalised polygon onto a ``width x height`` frame."""
        poly = np.asarray(self.polygon, dtype=np.float32).reshape(-1, 2)
        return np.stack([poly[:, 0] * float(width), poly[:, 1] * float(height)], axis=1)

    def anchors_for(self, boxes: np.ndarray) -> np.ndarray:
        """``(N, 2)`` anchor points for ``(N, 4)`` boxes under this ROI's anchor rule."""
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        if boxes.size == 0:
            return np.zeros((0, 2), dtype=np.float32)
        if self.anchor == "center":
            return np.stack([(boxes[:, 0] + boxes[:, 2]) * 0.5, (boxes[:, 1] + boxes[:, 3]) * 0.5], axis=1)
        if self.anchor == "top_center":
            return np.stack([(boxes[:, 0] + boxes[:, 2]) * 0.5, boxes[:, 1]], axis=1)
        # bottom_center: "feet" position. Using the bottom edge is what stops a person
        # in the aisle behind the queue from being counted just because their torso
        # overlaps the ROI rectangle in screen space.
        return np.stack([(boxes[:, 0] + boxes[:, 2]) * 0.5, boxes[:, 3]], axis=1)

    def contains_boxes(self, boxes: np.ndarray, width: int, height: int) -> np.ndarray:
        """Boolean mask: which boxes have their anchor inside the polygon."""
        poly = self.to_pixels(width, height)
        return _points_in_polygon(self.anchors_for(boxes), poly)

    def contains_points(self, points: np.ndarray, width: int, height: int) -> np.ndarray:
        """Boolean mask for raw ``(N, 2)`` pixel coordinates."""
        return _points_in_polygon(points, self.to_pixels(width, height))

    # -- (de)serialisation --------------------------------------------------- #
    def as_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "anchor": self.anchor,
            "polygon": [[round(float(x), 5), round(float(y), 5)] for x, y in self.polygon],
        }

    @classmethod
    def from_config(cls, polygon: Sequence[Sequence[float]], anchor: str = "bottom_center", name: str = "queue") -> "ROI":
        """Build from the ``video.queue_roi`` config value (validated upstream)."""
        pts = tuple((float(p[0]), float(p[1])) for p in polygon)
        if len(pts) < 3:
            raise ValueError(f"ROI needs >= 3 vertices, got {len(pts)}")
        for x, y in pts:
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(f"ROI vertices must be normalised to 0..1, got ({x}, {y})")
        if anchor not in ("bottom_center", "center", "top_center"):
            raise ValueError(f"unknown anchor {anchor!r}")
        return cls(polygon=pts, anchor=anchor, name=name)


def load_roi(path: str | Path) -> ROI:
    """Read an ROI annotation written by :func:`save_roi` (pixel or normalised)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    poly = data.get("polygon")
    if poly is None:
        raise ValueError(f"{path}: missing 'polygon'")
    # A normalised ROI is saved with "image_size": null, so a plain .get() default is not
    # enough — the value exists and is None, which cannot be unpacked.
    size = data.get("image_size") or [None, None]
    w, h = size[0], size[1]
    pts: Tuple[Tuple[float, float], ...]
    if w and h and max(max(p) for p in poly) > 1.5:
        # Stored in pixels: normalise so the ROI survives a resolution change.
        pts = tuple((float(p[0]) / float(w), float(p[1]) / float(h)) for p in poly)
    else:
        pts = tuple((float(p[0]), float(p[1])) for p in poly)
    return ROI(polygon=pts, anchor=data.get("anchor", "bottom_center"), name=data.get("name", "queue"))


def save_roi(roi: ROI, path: str | Path, image_size: Optional[Tuple[int, int]] = None, notes: str = "") -> str:
    """Write the ROI as JSON, in pixels when the frame size is known (easier to audit)."""
    payload: Dict[str, object] = {
        "name": roi.name,
        "anchor": roi.anchor,
        "image_size": list(image_size) if image_size else None,
        "polygon": (
            [[round(float(x), 2), round(float(y), 2)] for x, y in roi.to_pixels(*image_size)]
            if image_size
            else [[round(float(x), 5), round(float(y), 5)] for x, y in roi.polygon]
        ),
        "notes": notes,
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    log.info("roi saved", extra={"stage": "roi", "path": str(p), "vertices": len(roi.polygon)})
    return str(p)


def default_roi_for(width: int, height: int, frac: float = 0.45) -> ROI:
    """A sane starting polygon: the lower-left ``frac`` box of the frame.

    Used when no ROI annotation exists, e.g. a fresh camera whose scene has not been
    surveyed yet. It is deliberately conservative (small) so an unconfigured store
    under-counts rather than over-counts.
    """
    return ROI(
        polygon=((0.05, frac), (frac, frac), (frac, 0.98), (0.05, 0.98)),
        anchor="bottom_center",
        name="queue_default",
    )