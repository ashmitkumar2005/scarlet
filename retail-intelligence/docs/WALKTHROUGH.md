# Walkthrough: one frame's journey

This is the end-to-end tour the assessment asks for: a request arrives, a frame is
captured, two tasks run, a JSON object is produced, and the dashboard renders it. Every
line quoted below is real output from the repository, reproducible with the commands in
[RUNBOOK.md](RUNBOOK.md).

---

## 0. The one command

```bash
make demo        # = bash scripts/run_e2e_demo.sh
```

```
== retail-intelligence offline demo ==
   repo    : /…/retail-intelligence
   profile : dev (configs/device_dev.yaml)
   frames  : 120
   python  : .venv/bin/python
-- running the pipeline offline for 120 frames
-- starting the dashboard on http://127.0.0.1:8000 (Ctrl-C to stop)
```

`scripts/run_e2e_demo.sh` checks three things before it starts: the sample clip exists
(and builds it offline from `data/raw/` if not), both INT8 model files exist (and runs
`cli export` if not), and then runs a warm offline pass that writes
`results/demo_summary.json`, before starting uvicorn.

---

## 1. Capture → ring buffer

`PipelineScheduler.start()` opens the source and starts two threads
(`docs/ARCHITECTURE.md#2-thread-model`):

```python
self.source.start_thread()          # capture: read() -> RingBuffer.put(frame)
self._infer_thread = Thread(target=self._infer_loop)   # infer: get() -> process()
```

Each `Frame` carries `frame_id` (monotonic, pre-drop), `ts`, and the BGR image. The ring
holds `video.ring_size` frames and evicts the **oldest** when inference falls behind, so
latency stays bounded instead of growing; the eviction count is reported, never hidden.

---

## 2. Preprocess (letterbox)

`Detector.preprocess` → `letterbox_blob`:

```
orig 1920x1080  →  ratio 0.3333  →  640x360  →  pad 140 px top/bottom  →  (1,3,640,640) float32
```

`LetterboxMeta(orig_w, orig_h, net_w, net_h, ratio, pad_x, pad_y)` is returned alongside the
blob and is the *only* thing that maps coordinates back:

```
x_net = x_orig * ratio + pad_x        x_orig = (x_net - pad_x) / ratio
```

Round-trip accuracy is asserted to ≤ 1 px for 500 random boxes per image size in
`tests/test_image_ops.py`.

---

## 3. Shelf path: products → rows → occupancy → gaps

```python
shelf_det, meta = self.shelf_detector.infer_frame(image)      # ONNX, INT8
sboxes, sscores = self._shelf_boxes(shelf_det.boxes, ...)      # keep box centres in shelf_roi
panel, gap_ms   = self._shelf_panel(sboxes, sscores, w, h)     # geometry only
```

Inside `_shelf_panel` → `detect_gaps`:

1. `estimate_rows(boxes)` — 1-D gap split on box y-centres, Lloyd refinement, percentile
   y-extents → shelf planes.
2. `occupancy_intervals(boxes, pad=2)` — every box becomes `[x1-2, x2+2]`; overlapping or
   touching runs merge (two products sharing an edge leave no hole).
3. For each pair of consecutive merged runs: `w = start_i - end_{i-1}`; report it if
   `w >= 0.75 × local_median_width` (the five products nearest the hole) and
   `w <= 6 × local_median_width`. Row edges are never reported.
4. The gap box inherits the median top/bottom of its two bounding products.
5. NMS at IoU 0.45, score = `0.5·σ(1.5·(w/local_median − 1)) + 0.5·mean(bounding scores)`.

The result lands in `FrameResult.shelf`:

```json
"shelf": {
  "gap_count": 2, "detections": 118, "rows": 6,
  "gaps": [
    {"box": [412.0, 188.5, 529.0, 262.0], "score": 0.86, "row": 2,
     "width_px": 117.0, "local_median_width_px": 54.0, "width_ratio": 2.17},
    {"box": [631.0, 470.0, 690.5, 548.0], "score": 0.71, "row": 4,
     "width_px": 59.5, "local_median_width_px": 47.0, "width_ratio": 1.27}
  ],
  "row_geometry": [{"index": 2, "y_center": 225.1, "y1": 188.0, "y2": 262.0, "n_boxes": 24}, …],
  "roi": [[0.01, 0.01], [0.59, 0.01], [0.59, 0.98], [0.01, 0.98]]
}
```

---

## 4. Queue path: people → ids → ROI → smoothing → Little's law

```python
queue_det, _ = self.queue_detector.infer_frame(image)          # ONNX, INT8
state = self.counter.update(queue_det.boxes, queue_det.scores,
                            frame_id=frame_id, frame_w=w, frame_h=h, ts=ts)
```

`QueueCounter.update`:

1. `IoUTracker.update(boxes, scores)` — stage 1 greedy IoU against high-confidence
   detections, stage 2 against low-confidence ones to keep existing tracks alive;
   tentative → confirmed after `min_hits`; lost after `max_age`.
2. ROI membership on each **track**'s bottom-centre anchor
   (`roi.contains_boxes(track_boxes, w, h)`).
3. Median of the last `smooth_window` (default 9) raw counts → the reported integer.
4. Arrivals: a new track id entering the ROI is one arrival; λ = arrivals in the trailing
   window → per minute. `W = L / λ`, or `W = L / μ` when the lane is too quiet for λ, capped
   at `wait_cap_min`.

```json
"queue": {
  "count": 3, "count_raw": 3, "count_tracked": 3, "wait_min": 1.6,
  "arrival_rate_per_min": 1.85, "service_rate_per_min": 4.0, "rate_source": "arrivals",
  "inside_ids": [4, 7, 9],
  "tracks": [{"id": 4, "box": [380.0, 262.0, 431.0, 470.0], "inside": true}, …],
  "persons_in_frame": 5,
  "roi": [[0.62, 0.30], [0.99, 0.30], [0.99, 0.98], [0.62, 0.98]]
}
```

---

## 5. The whole payload (one frame)

`results/sample_frame.json`, produced by `cli demo` (abridged; the real file is one line
per key, this is formatted for reading):

```json
{
  "schema_version": 1,
  "frame_id": 57,
  "ts": 1763217593.412,
  "source": "data/samples/shelf_queue_sample.mp4",
  "image_size": [640, 480],
  "letterbox": {"orig_w": 640, "orig_h": 480, "net_w": 640, "net_h": 640,
                "ratio": 1.0, "pad_x": 0.0, "pad_y": 80.0},
  "shelf": {"gap_count": 2, "detections": 118, "rows": 6, "gaps": [ … ], "row_geometry": [ … ], "roi": [ … ]},
  "queue": {"count": 3, "count_raw": 3, "count_tracked": 3, "wait_min": 1.6, "inside_ids": [4, 7, 9], …},
  "timing": {"shelf_infer_ms": 11.8, "shelf_post_ms": 0.42, "queue_infer_ms": 11.2,
             "queue_post_ms": 0.31, "gap_detect_ms": 1.7, "total_ms": 26.9},
  "runtime": {"fps": 34.2, "latency_p50_ms": 26.4, "latency_p95_ms": 31.8,
              "frames_total": 57, "frames_dropped": 0, "uptime_s": 2.1},
  "model": {"shelf": "tinydet_shelf", "queue": "tinydet_queue", "precision": "fp32",
            "input_size": 640, "threads": 0},
  "privacy": {"egress": "none", "frames_egressed": 0}
}
```

`schema_version` is frozen by `tests/test_pipeline_smoke.py`, and `privacy.frames_egressed`
is asserted to be 0 by the socket-ban test.

---

## 6. Storage and the WebSocket

`AppContext.on_result` runs on the infer thread for every frame:

```python
self.store.record_frame(result)     # SQLite: gap UPSERT + throttled queue sample
self._maybe_alert(result)           # rate-limited operator alerts
self.hub.publish_frame(result.to_json())   # single latest slot
```

The hub keeps **one** latest payload and pushes it to clients at `server.state_hz` (4 Hz).
A client whose queue is full loses the newest message for that tick; after
`slow_client_drop_after` consecutive drops it is closed with code 1013 (a paused tab cannot
hold the wall display's slot).

---

## 7. The dashboard

`GET /` serves `static/index.html`; `app.js` opens `/ws` and draws two canvases:

* **Shelf panel** — row bands (`row_geometry`), gap rectangles and their width ratios, plus
  the shelf ROI polygon.
* **Queue panel** — the big count, estimated wait and rate source, a 60-second sparkline of
  smoothed vs raw counts, and one rectangle + anchor dot per tracked person (green inside
  the ROI, grey outside).
* **Header** — FPS, p50/p95 latency, frames, drops, model id + precision, `privacy: local`.

No image is ever sent to the browser: the overlay is drawn from box coordinates. The
screenshot in [RESULTS.md](RESULTS.md) is that page, driven by a recorded FrameResult.

---

## 8. What to look at if something is wrong

| observation | where to look |
|---|---|
| shelf panel empty, queue fine | `video.shelf_roi` does not cover the shelf in this camera; check `/api/state` → `pipeline.shelf_roi` |
| gaps everywhere at the row ends | `shelf.gap_min_width_frac` too low, or the product detector is missing products on the right-hand side (check `shelf.detections`) |
| queue count oscillates | increase `queue.smooth_window`; check `persons_in_frame` vs `count_tracked` in `/api/state` |
| `wait_min` stuck at the cap | `rate_source` is `service` and the till constant is unrealistic for this store |
| FPS collapses under load | drops are counted in `runtime.frames_dropped`; the ring is doing its job |