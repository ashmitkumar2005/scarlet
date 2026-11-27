"""Polygon ROI: crossing-number geometry, anchor rules, annotation round-trip.

Purpose
    Pin the point-in-polygon convention every queue count depends on, and prove the ROI
    annotation survives a save/load cycle in both normalised and pixel space.
Inputs
    Random convex polygons and points, a hand-built 320x240 scene, ``tmp_path`` files.
Outputs
    Assertions only.
Callers
    ``make test``.
Verification
    This is the verification for ``tasks/queue/roi.py``. The vectorised crossing-number
    test is checked against an independent brute-force ray cast written in this file, so
    the expected value is never "whatever the implementation happens to say".
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from retail_intel.tasks.queue.roi import (
    ROI,
    _points_in_polygon,
    default_roi_for,
    load_roi,
    save_roi,
)


# --------------------------------------------------------------------------- #
# Helpers: an independent oracle and a convex-hull generator
# --------------------------------------------------------------------------- #


def _brute_ray_cast(point, polygon) -> bool:
    """Plain per-edge crossing count, written from the documented rule.

    Same half-open convention as the module under test: an edge is straddled when
    exactly one endpoint is strictly above the query ``y``, and the ray is the +x
    direction. Deliberately a scalar loop — no numpy — so it cannot share a bug with
    the vectorised version.
    """
    x, y = float(point[0]), float(point[1])
    crossings = 0
    n = len(polygon)
    for i in range(n):
        xi, yi = float(polygon[i][0]), float(polygon[i][1])
        xj, yj = float(polygon[(i + 1) % n][0]), float(polygon[(i + 1) % n][1])
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                crossings += 1
    return crossings % 2 == 1


def _cross(o, a, b) -> float:
    """2-D cross product of (a - o) and (b - o)."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _convex_hull(points):
    """Monotone-chain hull, counter-clockwise, no repeated last vertex."""
    pts = sorted({(round(float(p[0]), 9), round(float(p[1]), 9)) for p in points})
    if len(pts) < 3:
        return []
    lower = []
    for p in pts:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _random_convex_polygons(n: int, width: int, height: int, seed: int = 3):
    """``n`` non-degenerate convex polygons in pixel space."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        raw = rng.uniform([0.02 * width, 0.02 * height], [0.98 * width, 0.98 * height], size=(int(rng.integers(3, 9)), 2))
        hull = _convex_hull(raw.tolist())
        if len(hull) < 3:
            continue
        poly = np.asarray(hull, dtype=np.float64)
        x, y = poly[:, 0], poly[:, 1]
        area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
        if area < 2000.0:
            continue
        out.append(poly)
    return out


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #


def test_vectorised_matches_brute_force_over_random_convex_polygons():
    """200 random points against 5 random convex polygons, boundary points included.

    Boundary points are the ones that can differ: a point exactly on an edge may be
    counted by the scalar oracle and the vectorised form with a different rounding
    of ``x_cross``. At most one such disagreement is allowed, which is the tolerance
    the module docstring promises.
    """
    rng = np.random.default_rng(11)
    polygons = _random_convex_polygons(5, width=320, height=240)
    assert len(polygons) == 5
    for poly in polygons:
        # 200 random points plus the polygon's own vertices, which sit on the boundary.
        points = np.vstack([rng.uniform([0.0, 0.0], [320.0, 240.0], size=(200, 2)), poly])
        got = _points_in_polygon(points, poly)
        assert got.shape == (points.shape[0],)
        want = np.asarray([_brute_ray_cast(p, poly) for p in points])
        disagreements = int(np.count_nonzero(got != want))
        assert disagreements <= 1, f"{disagreements} disagreements with brute force"
        # The test must have signal: a polygon that contains nothing (or everything)
        # would let any implementation pass.
        assert 0 < int(want.sum()) < want.size, f"degenerate coverage: {int(want.sum())}/{want.size}"


def test_vertices_follow_the_same_half_open_rule_as_brute_force(square_polygon):
    """Every vertex is answered exactly as the independent ray cast answers it.

    The module documents the convention (``>`` on one side of the straddle test), which
    makes a shared vertex count exactly once; the test asserts agreement with the
    oracle rather than hard-coding "vertices are inside", because the half-open rule
    puts the start edge inside and the opposite edge outside.
    """
    vertices = np.asarray(square_polygon, dtype=np.float64)
    got = _points_in_polygon(vertices, vertices)
    want = np.asarray([_brute_ray_cast(p, vertices) for p in vertices])
    assert got.tolist() == want.tolist()
    # Same rule checked on raw pixel points scattered onto the edges of a known square.
    x0, y0, x1, y1 = 80.0, 60.0, 240.0, 180.0
    on_edges = np.asarray(
        [[80.0, 100.0], [240.0, 100.0], [160.0, 60.0], [160.0, 180.0], [80.0, 60.0], [240.0, 180.0]]
    )
    poly = np.asarray([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    got_edge = _points_in_polygon(on_edges, poly)
    want_edge = np.asarray([_brute_ray_cast(p, poly) for p in on_edges])
    assert got_edge.tolist() == want_edge.tolist()


def test_normalised_to_pixel_round_trip():
    """``to_pixels`` is a pure scale; dividing back recovers the original polygon."""
    roi = ROI.from_config([[0.1, 0.25], [0.9, 0.25], [0.9, 0.75], [0.1, 0.75]])
    for w, h in ((320, 240), (100, 100), (1280, 720)):
        px = roi.to_pixels(w, h)
        assert px.shape == (4, 2)
        back = px / np.asarray([float(w), float(h)], dtype=np.float32)
        assert np.allclose(back, np.asarray(roi.polygon, dtype=np.float32), atol=1e-5)
        assert np.all(px[:, 0] <= w) and np.all(px[:, 1] <= h)


def test_all_three_anchors_pick_the_documented_point():
    """bottom_center -> feet, center -> box centre, top_center -> head."""
    box = np.asarray([[10.0, 20.0, 110.0, 220.0]], dtype=np.float32)
    poly = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    expected = {
        "bottom_center": (60.0, 220.0),
        "center": (60.0, 120.0),
        "top_center": (60.0, 20.0),
    }
    for anchor, point in expected.items():
        got = ROI(polygon=poly, anchor=anchor).anchors_for(box)
        assert got.shape == (1, 2)
        assert got[0].tolist() == pytest.approx(list(point)), anchor

    # Empty input is a valid query: no boxes -> no anchors, not an exception.
    assert ROI(polygon=poly).anchors_for(np.zeros((0, 4), np.float32)).shape == (0, 2)


def test_anchor_choice_changes_the_answer_for_a_box_crossing_the_roi():
    """A torso box over the lane edge is counted by ``center`` and not by the feet rule."""
    poly = ((0.2, 0.5), (0.8, 0.5), (0.8, 0.9), (0.2, 0.9))       # px: x 64..256, y 120..216
    bottom = ROI(polygon=poly, anchor="bottom_center")
    center = ROI(polygon=poly, anchor="center")
    top = ROI(polygon=poly, anchor="top_center")

    upper = np.asarray([[100.0, 60.0, 160.0, 150.0]], dtype=np.float32)   # feet (130, 150) inside
    lower = np.asarray([[100.0, 130.0, 160.0, 240.0]], dtype=np.float32)  # head (130, 130) inside

    # Head above the lane: the feet rule counts the person, the other two do not.
    assert bottom.contains_boxes(upper, 320, 240).tolist() == [True]
    assert center.contains_boxes(upper, 320, 240).tolist() == [False]
    assert top.contains_boxes(upper, 320, 240).tolist() == [False]

    # Feet below the lane: the feet rule drops the person, centre and head keep them.
    assert bottom.contains_boxes(lower, 320, 240).tolist() == [False]
    assert center.contains_boxes(lower, 320, 240).tolist() == [True]
    assert top.contains_boxes(lower, 320, 240).tolist() == [True]


# --------------------------------------------------------------------------- #
# A person inside / on the edge / outside
# --------------------------------------------------------------------------- #


def test_person_inside_on_edge_and_outside_classify_correctly(square_roi):
    """The hand-checked scene the queue counter's ROI filter is built on."""
    inside = np.asarray([[100.0, 50.0, 140.0, 100.0]], dtype=np.float32)    # feet (120, 100)
    on_top_edge = np.asarray([[100.0, 1.0, 140.0, 60.0]], dtype=np.float32)  # feet (120, 60) exactly
    on_right_edge = np.asarray([[220.0, 50.0, 260.0, 100.0]], dtype=np.float32)  # feet x == 240 exactly
    outside = np.asarray([[100.0, 50.0, 140.0, 200.0]], dtype=np.float32)   # feet (120, 200)

    assert square_roi.contains_boxes(inside, 320, 240).tolist() == [True]
    assert square_roi.contains_boxes(on_top_edge, 320, 240).tolist() == [True]
    assert square_roi.contains_boxes(on_right_edge, 320, 240).tolist() == [False]
    assert square_roi.contains_boxes(outside, 320, 240).tolist() == [False]

    # Both boundary cases are exactly what the independent oracle reports.
    poly = square_roi.to_pixels(320, 240)
    for box in (inside, on_top_edge, on_right_edge, outside):
        anchor = square_roi.anchors_for(box)[0]
        assert bool(_points_in_polygon(anchor.reshape(1, 2), poly)[0]) == bool(_brute_ray_cast(anchor, poly))

    # contains_points and contains_boxes agree on raw coordinates vs box anchors.
    raw = square_roi.anchors_for(np.vstack([inside, outside]))
    assert square_roi.contains_points(raw, 320, 240).tolist() == [True, False]


# --------------------------------------------------------------------------- #
# Annotation I/O
# --------------------------------------------------------------------------- #


def test_save_load_round_trip_normalised(tmp_path):
    """A normalised ROI is written vertex-for-vertex and read back identically.

    The trap here is the ``"image_size": null`` every normalised save produces: a plain
    ``data.get("image_size", [None, None])`` default does not help, because the key is
    present and holds ``None``, so ``load_roi`` has to treat a falsy size as "unknown".
    """
    roi = ROI.from_config([[0.1, 0.2], [0.9, 0.2], [0.9, 0.6], [0.1, 0.6]], name="lane_a")
    path = save_roi(roi, tmp_path / "roi.json", notes="unit test")
    payload = json.loads(open(path, encoding="utf-8").read())
    assert payload["image_size"] is None
    assert payload["notes"] == "unit test"
    assert payload["polygon"] == [list(p) for p in roi.polygon]

    back = load_roi(path)
    assert back.name == "lane_a"
    assert back.anchor == "bottom_center"
    assert np.allclose(np.asarray(back.polygon), np.asarray(roi.polygon), atol=1e-5)


def test_load_roi_reads_a_normalised_file_without_an_image_size(tmp_path):
    """A hand-written normalised annotation (no ``image_size`` key) loads untouched."""
    path = tmp_path / "roi_norm.json"
    path.write_text(
        json.dumps(
            {
                "name": "hand_written",
                "anchor": "center",
                "polygon": [[0.1, 0.2], [0.9, 0.2], [0.9, 0.6], [0.1, 0.6]],
            }
        ),
        encoding="utf-8",
    )
    roi = load_roi(path)
    assert roi.name == "hand_written"
    assert roi.anchor == "center"
    assert roi.polygon == ((0.1, 0.2), (0.9, 0.2), (0.9, 0.6), (0.1, 0.6))

    # A pixel-space file whose image_size is absent still normalises when it has to:
    # coordinates above 1.5 with no size cannot be rescaled, so they are taken as-is.
    path2 = tmp_path / "roi_no_size.json"
    path2.write_text(json.dumps({"polygon": [[20.0, 40.0], [300.0, 40.0], [300.0, 200.0]]}), encoding="utf-8")
    assert load_roi(path2).polygon[1] == (300.0, 40.0)


def test_pixel_space_file_is_read_back_as_normalised(tmp_path):
    """A pixel-space annotation is scaled back to 0..1, so it survives a resolution change."""
    roi = ROI(polygon=((0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)), name="pix")
    path = save_roi(roi, tmp_path / "roi_px.json", image_size=(320, 240))
    payload = json.loads(open(path, encoding="utf-8").read())
    assert payload["image_size"] == [320, 240]
    assert max(max(p) for p in payload["polygon"]) > 1.5          # genuinely written in pixels

    back = load_roi(path)
    assert np.allclose(np.asarray(back.polygon), np.asarray(roi.polygon), atol=1e-3)
    assert np.all(np.asarray(back.polygon) <= 1.0)

    # Same file, same answers at a different resolution: that is the point of storing pixels.
    assert back.contains_points(np.asarray([[120.0, 100.0]]), 320, 240).tolist() == [True]
    assert back.contains_points(np.asarray([[240.0, 200.0]]), 640, 480).tolist() == [True]


@pytest.mark.parametrize(
    "polygon,anchor",
    [
        ([[0.1, 0.1], [0.9, 0.9]], "bottom_center"),                      # too few vertices
        ([[0.1, 0.1], [1.2, 0.5], [0.5, 0.9]], "bottom_center"),           # x out of range
        ([[0.1, 0.1], [0.5, 0.5], [0.5, -0.2]], "bottom_center"),          # y out of range
        ([[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]], "feet"),                    # unknown anchor
    ],
)
def test_from_config_rejects_bad_input(polygon, anchor):
    """Config errors must be loud at construction, not silent downstream."""
    with pytest.raises(ValueError):
        ROI.from_config(polygon, anchor=anchor)


def test_from_config_accepts_every_documented_anchor():
    """The three documented anchors construct, and anything else raises."""
    for anchor in ("bottom_center", "center", "top_center"):
        roi = ROI.from_config([[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]], anchor=anchor)
        assert roi.anchor == anchor


def test_default_roi_is_a_valid_convex_roi():
    """The fallback ROI passes its own validation and sits inside the frame."""
    roi = default_roi_for(320, 240)
    assert len(roi.polygon) == 4
    assert roi.anchor == "bottom_center"
    assert roi.name == "queue_default"
    # Round-tripping through from_config runs the same checks the config path runs.
    again = ROI.from_config(roi.polygon, anchor=roi.anchor, name=roi.name)
    assert again.polygon == roi.polygon
    px = roi.to_pixels(320, 240)
    assert np.all(px[:, 0] >= 0) and np.all(px[:, 0] <= 320)
    assert np.all(px[:, 1] >= 0) and np.all(px[:, 1] <= 240)
    assert roi.as_dict()["polygon"] == [[round(x, 5), round(y, 5)] for x, y in roi.polygon]


# --------------------------------------------------------------------------- #
# Fixtures local to this module
# --------------------------------------------------------------------------- #


@pytest.fixture()
def square_polygon():
    """A 160x120 px square expressed in normalised coordinates."""
    return ((0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75))


@pytest.fixture()
def square_roi(square_polygon):
    """The same square as an ROI with the default (feet) anchor."""
    return ROI.from_config(square_polygon)
