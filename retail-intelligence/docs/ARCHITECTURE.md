# Architecture

G25 · On-Device Retail Store Intelligence Platform · CSE276 CA-1 (SIH26199 PS SIH26179)

This document is the map: what runs, in which thread, in what order, and why the pieces
are shaped the way they are. Every claim here is checkable against the code and the test
suite; the per-file table is in [FILES.md](FILES.md), the numbers are in
[RESULTS.md](RESULTS.md).

---

## 1. One frame, end to end

```
        video file / camera / RTSP
                   │
                   ▼
   ┌───────────────────────────────┐      thread: capture   (io/video_source.py)
   │  VideoSource.read()           │
   │  · decode (cv2)               │
   │  · fps cap                    │
   │  · loop a file on EOF         │
   └──────────────┬────────────────┘
                  │ Frame(frame_id, ts, image BGR)
                  ▼
   ┌───────────────────────────────┐      RingBuffer, depth = video.ring_size
   │  ring buffer (drop OLDEST)    │◄──── if the infer thread is slow, the oldest
   └──────────────┬────────────────┘      frame is discarded and COUNTED
                  │
                  ▼
   ┌───────────────────────────────────────────────────────────┐  thread: infer
   │  FramePipeline.process(frame)                             │  (pipeline/pipeline.py)
   │                                                           │
   │   1. letterbox + normalise  → (1,3,S,S) blob + LetterboxMeta
   │   2. shelf detector  (product) ──► boxes in ORIGINAL pixels
   │   3. shelf ROI filter (box centre inside video.shelf_roi)
   │   4. GapPipeline:                                          │
   │        estimate_rows      → shelf planes                    │
   │        occupancy intervals→ merged 1-D occupied runs        │
   │        empty runs ≥ threshold × local median width → gaps   │
   │        NMS + score                                          │
   │   5. queue detector  (person) ──► boxes in ORIGINAL pixels
   │   6. IoUTracker.update(boxes, scores) → stable track ids    │
   │   7. ROI test on each track's bottom-centre anchor          │
   │   8. median smoothing over queue.smooth_window              │
   │   9. Little's law wait estimate  W = L / rate               │
   │  10. build FrameResult (frozen JSON schema, version field)  │
   └──────────────┬────────────────────────────────────────────┘
                  │
     ┌────────────┴─────────────┬──────────────────────┐
     ▼                          ▼                      ▼
 storage/events.py         server/ws_hub.py       pipeline/metrics_runtime.py
 SQLite (gap events,       latest-slot broadcast   FPS, p50/p95, drops
 queue samples, alerts)    at server.state_hz
                                │
                                ▼
                     server/static/index.html + app.js
                     canvases draw GEOMETRY ONLY (no pixels leave the server)
```

## 2. Thread model

| thread | owner | job | blocking behaviour |
|---|---|---|---|
| `capture` | `VideoSource.start_thread()` | decode → `RingBuffer.put` | blocks on the decoder; never waits for inference |
| `infer` | `PipelineScheduler._infer_loop` | `RingBuffer.get` → `process()` → `on_result` | blocks on `get(timeout=0.25)`; a slow frame does not stall capture |
| `ws-broadcast` | `WSHub._broadcast_loop` (asyncio task) | push the newest payload to clients at `state_hz` | never awaits a slow client unboundedly: per-client bounded queue |
| FastAPI worker | uvicorn | serve `/`, `/api/*`, `/ws` | read-only over SQLite (WAL) |

Why this shape:

* **Decode and inference on different cores.** A 1080p H.264 frame costs ~5-15 ms to
  decode; a two-model forward pass costs ~25-60 ms. Serialising them wastes the decoder
  entirely.
* **The ring buffer is the back-pressure.** It is fixed at `video.ring_size` frames and
  evicts the *oldest* frame when full. Dropping the newest frame instead would make the
  stream drift further and further behind real time — the classic "queue of stale
  frames" failure. A store manager needs the *current* queue, not a delayed one.
* **Drops are counted, not hidden.** `RingBuffer.dropped` is reported in every
  `FrameResult.runtime.frames_dropped` and in `/api/state`.
* **`on_result` never blocks the pipeline.** It writes to SQLite (WAL, per-thread
  connection) and stores a string in the hub's single latest-slot; the WebSocket fan-out
  happens on the event loop.

Single-threaded mode (`PipelineScheduler.run_blocking`) exists for one reason: the
benchmark must measure `read → process → record` without a producer thread racing the
consumer, otherwise the FPS number means nothing.

## 3. The two detectors (and why two)

| | shelf | queue |
|---|---|---|
| architecture | TinyDet (anchor-free, 3 levels) | TinyDet |
| classes | `product` | `person` |
| training data | SKU-110K (gap split: held-out labels + erased pixels) | MOT17 (person boxes) |
| width_mult | 0.5 | 0.5 |
| train input | 512 | 640 |
| serving input | 640 (device profile) | 640 |
| typical object | ~22 px at 512 | 60-400 px |

A single multi-class head was considered and rejected: at 640×640 the products are ~20 px
objects and the pedestrians are ~150 px objects. One anchor-free head with one size prior
either starves the small objects (routing them to stride 16/32, where their centres fall
in a single cell) or wastes most of the compute on a stride-8 branch that the person task
does not need. Two ~1.5 MB models cost less than the accuracy they buy, and they can be
scheduled and quantised independently. Details and the rejected alternative are in
[DECISIONS.md](DECISIONS.md#two-detectors).

## 4. Detection ↔ geometry split (the shelf task)

The gap detector is **not** a neural network. Everything after the product boxes is
classical geometry, in `tasks/shelf/`:

```
product boxes ──► estimate_rows()        ──► shelf planes (1-D clustering on y-centre)
row boxes     ──► occupancy_intervals()  ──► merged [x1-pad, x2+pad] runs
empty runs    ──► threshold vs LOCAL median product width ──► gap boxes ──► NMS
```

Consequences that matter:

* The gap head cannot hallucinate a gap the products did not justify; every gap is
  anchored by two real detections and a measured empty width.
* The thresholds are in the config (`shelf.gap_min_width_frac`, `occupancy_pad_px`,
  …), so they can be tuned per store without retraining.
* Row estimation is deterministic and unit-tested on synthetic shelves
  (`tests/test_shelf_geometry.py`), and gap detection on synthetic intervals
  (`tests/test_gap_detect.py`).

## 5. Counting ↔ geometry split (the queue task)

```
person boxes ──► IoUTracker (two-stage, ByteTrack-style) ──► ids with a lifecycle
track boxes  ──► bottom-centre anchor inside queue_roi?   ──► inside set
inside set   ──► median over the last N frames            ──► reported count
arrivals     ──► new id entering the ROI                  ──► λ → W = L / λ (Little)
```

The detector produces boxes; the tracker produces identity; only then is "how many people
are queueing" a well-posed question. Without the tracker the count flickers by ±2 whenever
the detector blinks (measured: the same clip without tracking has a higher MAE — see
[RESULTS.md](RESULTS.md)).

## 6. Where the privacy boundary is

```
   ┌──────────────────── process boundary ────────────────────┐
   │  frames · crops · embeddings · boxes · track ids         │
   │  never cross this line.                                  │
   └──────────────────────────────────────────────────────────┘
                     ▲                              │
      /api/state, /api/events, /ws (loopback)        │  aggregate counts only,
      carry geometry + counts, no pixels             ▼  behind privacy.allow_aggregate_upload
                                                        (default: false, endpoint empty)
```

* The dashboard is served on `server.host` = `127.0.0.1` by default, and it draws boxes on
  a canvas from JSON. No frame, no crop, no thumbnail, no MJPEG stream is ever sent — not
  even to the local browser. That is a stronger guarantee than "we only send metadata".
* `src/retail_intel/pipeline/` and `src/retail_intel/server/` do not import any HTTP
  client, cloud SDK or torch (static check, `tests/test_privacy_no_egress.py`).
* A ≥50-frame run with every non-loopback socket call patched to raise completes and
  produces valid results (dynamic check, same file).

## 7. Artifacts and the shape of a build

```
data/raw/          downloaded, checksummed public data (manifest.json + sha256)
data/processed/
  sku110k/{train,val,test}/         images + COCO product labels
  sku110k_gap/{train,val,test}/     erased images + reduced labels + GAP labels
  mot17/det_{train,val}.json        person boxes per frame
  queue_clips/*.json                held-out clips with GT ROI counts
data/samples/      bundled offline demo clip (synthetic composite, see its manifest)
artifacts/
  shelf/  tinydet_shelf_best.pt  + .fp32.onnx + .int8.onnx + history + export report
  queue/  tinydet_queue_best.pt  + .fp32.onnx + .int8.onnx
  cloud/  tinydet_cloud_best.pt  (accuracy baseline, never deployed)
results/
  metrics_{dev,pi5}.json  eval_*.json  sample_frame.json  demo_summary.json
  store.sqlite  figures/*.png
```

Training, export and serving are separable: export imports torch, serving never does.
`pip install -e .[infer]` (no torch) is enough to run the dashboard and the benchmark.
