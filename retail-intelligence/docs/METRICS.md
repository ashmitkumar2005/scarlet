# Metrics and evaluation protocol

Everything in [RESULTS.md](RESULTS.md) is produced by the code described here. Where a
number depends on a choice, the choice is stated; where a number is a heuristic, it is
called a heuristic.

---

## 1. Shelf task — gap mAP

### 1.1 The problem

SKU-110K annotates *products*, not *gaps*. "Detect a gap" therefore has no ground truth
out of the box, and any evaluation of it must construct one. The construction we use is
the hold-out synthesis described below; it produces real gap boxes, so COCO-style
mAP@0.5 and mAP@0.5:0.95 are computable in the ordinary way.

### 1.2 Gap label synthesis (`tasks/shelf/labels.py`, `scripts/make_gap_labels.py`)

For each image in a split, with a per-image RNG seeded from `sha256(image_id + seed)`
(reproducible across runs and machines — `hash()` is randomised per process and was
deliberately not used):

1. **Rows.** Boxes are grouped into shelf planes with the same estimator the serving path
   uses (`estimate_rows`, 1-D gap split + Lloyd refinement).
2. **Runs.** Inside each row, boxes are sorted left-to-right and a *contiguous run* of
   1-5 boxes is chosen at a random interior position, until `shelf.holdout_frac`
   (~11%; realised 10.99% on train, 10.95% on val) of the image's boxes is held out.
   A run, not a random scatter, because a real gap is a contiguous empty interval: a
   scattered hold-out would produce a striped pattern no shelf ever shows, and the
   occupancy step would report a dozen 3 px "gaps".
3. **Labels.** Held-out boxes are removed from the training labels.
4. **Pixels.** The held-out boxes' own area (dilated by `holdout_dilate_px`) is painted
   as an empty shelf plane: a per-row linear blend between the mean colour of the strip
   just left of the region and the strip just right of it, feathered at the boundary.
   *Only* those boxes are erased — the union rectangle is not, because in a densely
   packed shelf that rectangle also sweeps across products in the row above/below, and
   erasing them would inject label noise. (This was found by the label self-check:
   `annotations_overlapping_products` counts gap rectangles that contain part of a kept
   product box; 3436/14068 on train. Those products remain in the pixels, so a prediction
   is never punished for detecting them.)
5. **Gap annotation.** The union bounding box of each removed run becomes one ground-truth
   gap box.

Why erase pixels at all: without it, "gap" would mean "a region where products are
visible but their labels were withheld", which trains the detector to *suppress real
products*. That measures the model's obedience to a suppressed label, not stock-out
detection. Erasing makes the region genuinely empty, which is what a stock-out looks
like. Both variants are contrasted in [DECISIONS.md](DECISIONS.md#erase-pixels).

### 1.3 Splits

SKU-110K's own split (8219 train / 588 val / 2936 test images) is used as-is. SKU-110K is
split *by image*, and each image is one shelf, so no shelf appears in two splits — the
property a trustworthy mAP depends on. The hold-out RNG differs per image, so the same
shelf never contributes the same gap pattern twice across splits, and gap labels are
synthesised for train, val and test independently.

Training uses the **gap** split (erased pixels, reduced labels). Gap mAP is measured on
`sku110k_gap/test`. Product mAP is measured on the **original** `sku110k/test` (full
labels, unmodified pixels) — a stricter, out-of-distribution check for a model trained on
erased images, and the number that says how good a product detector the on-device model
actually is.

### 1.4 Training protocol

* TinyDet, `width_mult 0.5` (~384k parameters), 3 anchor-free levels (strides 8/16/32).
* Input 512×512 letterboxed, batch 8, AdamW, lr 1e-3 → cosine to 2%, 2 warmup epochs,
  grad-clip 10, weight decay 5e-4, seed 1337, 12 epochs over the full 2165-image train
  slice (5 of 19 SKU-110K shards). The person detector uses 640 px, batch 8, 10 epochs over
  934 MOT17 frames. Every image is read through a 768 px resize cache (SKU-110K originals
  are 8 MP; decoding them to produce 512 px tensors was the single largest cost in the
  training loop).
* Augmentation: horizontal flip (p=0.5), scale jitter ±15% about the frame centre with
  canvas crop/pad, brightness/contrast/saturation jitter. Each photometric transform is
  applied with p≈0.5 and a uniform factor, so the expected effect is identity.
* Loss: focal objectness over every cell (α=0.25, γ=2), smooth-L1 on the decoded
  distances + GIoU on the decoded boxes, both normalised by the number of positives.
  Class weight is 0 for single-class tasks.
* Checkpoint selection: product mAP@0.5 on 48 fixed images of the held-out val split
  (a fixed subset so epochs are comparable).

### 1.5 Gap detection post-processing (serving path)

Per frame, on detections inside `video.shelf_roi` only:

1. Rows from `estimate_rows` (5th/95th percentile y-extents).
2. Per row, boxes → `[x1-pad, x2+pad]` intervals → merged (overlap/touch = occupied).
3. Each empty interval with width ≥ `gap_min_width_frac` × **local** median product width
   (the five products nearest the hole) and ≤ `gap_max_width_frac` × that median is a
   candidate. Row edges are never reported.
4. Candidate box: x from the two merged-interval edges, y from the median top/bottom of
   the bounding products; rejected if its height is under `min_gap_height_frac` of the row.
5. Class-agnostic NMS at `gap_nms_iou`, capped at `max_gaps`.
6. Score = `0.5 · σ(1.5 · (w / local_median - 1)) + 0.5 · mean(bounding box scores)`.
   **This is a heuristic ranking, not a calibrated probability**: wider-than-typical holes
   rank above marginal ones, and holes bounded by confident detections rank higher.

### 1.6 Metric definition

COCO-style, 101-point interpolated average precision, computed by `metrics.py`:

* For each IoU threshold t ∈ {0.5, 0.55, …, 0.95} and each class: pool all images'
  predictions, sort by score, greedy-match to GT with the smallest-area-first rule and a
  used-flag per GT box, mark TP/FP.
* `recall = tp_cum / n_gt`, `precision = tp_cum / (tp_cum + fp_cum)`; the precision
  envelope is the reverse-cumulative max; AP = mean over the 101 recall levels of the
  envelope at the first recall ≥ r.
* `mAP@0.5` = mean AP at t=0.5; `mAP@0.5:0.95` = mean over the ten thresholds.
* Predictions are generated at score 0.05 (integration needs the whole PR curve); the
  serving threshold is a separate knob (`infer.score_thresh`).

Hand-checkable fixtures for this arithmetic are in `tests/test_metrics.py` (e.g. a
TP,FP,TP ranking against 2 GT boxes has AP = (51·1.0 + 50·0.6667)/101 = 0.8350).

---

## 2. Queue task — count MAE / RMSE

### 2.1 Ground truth

Per-frame counts come from **human annotations**, not from a model: MOT17 (and MOT20 for
the cross-dataset clip) ship per-frame person boxes, parsed with the MOTChallenge
convention (class 1 = pedestrian, visibility ≥ 0.25, 1-pixel boxes dropped).

A clip's ground-truth count for frame *f* is the number of GT boxes whose **bottom-centre**
anchor lies inside the clip's ROI polygon. The ROI is a fixed, hand-chosen polygon per
scene (stored in `data/processed/queue_clips/<clip>_roi.json`, with the polygon in the
clip JSON). No silver labels are used, so no hand-verification step is required — the
labels are the dataset's own annotations. That is stated here because the assessment
allows silver labels *if* a public clip has no counts; MOTChallenge does have counts.

### 2.1b Person detector and score threshold

The detector is listed in the model registry and is therefore part of the protocol: the
shipped configuration uses a COCO-pretrained SSDLite320 (see
[DECISIONS.md](DECISIONS.md#person-detector)), and its score threshold is a per-task
override (`model.queue.score_thresh: 0.45`). That value was chosen by a sweep on the
*held-out* clip and is reported because it materially changes the answer: at 0.15 the raw
ROI count is 11.9 per frame against a ground truth of 3.6 (the 320 px model emits ~20
background "persons" per frame below 0.15), and at 0.45 it is 4.9 against 3.6. The sweep is
in RESULTS.md; the threshold that ships is the one measured on held-out data, never on test.

### 2.2 Protocol

Two predictors are measured on the same frames, and both are reported:

* **tracked** (shipped): person detector → IoU/ByteTrack-style tracker →
  ROI membership on tracked boxes → median smoothing over `queue.smooth_window` frames.
* **detector-only** (baseline): raw ROI-filtered detection count, no tracking, no
  smoothing. This exists to show whether the tracker earns its complexity.

Pooled MAE is the frame-count-weighted mean of per-clip MAEs (every frame weighs equally);
pooled RMSE is the frame-weighted root of mean squared per-clip error.

Clips:

| clip | source | frames | ROI | GT mean count |
|---|---|---|---|---|
| `mot17_05` | MOT17-05 (held out from person-detector training) | 418 | central band | 3.40 |
| `mot20_01` | MOT20-01, first 200 frames (cross-dataset) | 200 | central band | 18.65 |

### 2.3 Wait-time estimate

Little's law `L = λW`, inverted to `W = L / λ`:

* `L` = the smoothed count (people in the lane).
* `λ` = arrivals per minute, measured from the tracker: a **new track id entering the ROI**
  is an arrival; λ is the count of those in the trailing `queue.arrival_window_s`, divided
  by the window and scaled to minutes.
* When fewer than `queue.min_lambda_samples` arrivals fall in the window (a quiet lane),
  λ is not trustworthy and the configured service rate `μ` is used instead — `W = L / μ`,
  i.e. the same law with the till's throughput as the rate. Which one was used is reported
  in `rate_source` and shown on the dashboard.
* `W` is clamped to `queue.wait_cap_min`.

The service-rate constant lives in the config (`queue.service_rate_per_min`, default 4.0
customers/minute/till). It is a store-level constant, not something the model learns.

---

## 3. Throughput / latency / memory

`scripts/benchmark_device.py` measures, per device profile:

| quantity | how |
|---|---|
| end-to-end FPS | steady-state frames ≥ 300, wall-clock from the frames' own timestamps: `(n-1)/(t_last - t_first)` |
| latency p50/p95 | `FrameResult.timing.total_ms` (preprocess + both forwards + both postprocess + gap detection + tracking), linear-interpolated percentiles over the same window |
| stage split | p50 of `shelf_infer_ms`, `queue_infer_ms`, `gap_detect_ms` |
| peak RSS | `resource.getrusage().ru_maxrss` of the process that ran the pipeline |
| model size | file size on disk in MiB |
| warmup | 20 frames discarded; the warmup-inclusive FPS is also printed so the difference is visible |

Two FPS numbers are always recorded: the windowed one and `1/mean(latency)`. If they
disagree by more than 5% the script prints a warning — that disagreement is the classic
signature of measuring something other than what you think (dropped frames, a stalled
producer, or double-counted preprocess).

The "constrained profile" (`configs/device_pi5.yaml`) pins `num_threads=2`, INT8, 640×640,
`fps_cap 15`, `ring_size 4`. **It is an emulation of the budget on this x86 host**
(Ryzen 5 5500U, AVX2, no VNNI), not a Raspberry Pi 5 measurement; the per-core gap is
discussed in [RESULTS.md](RESULTS.md#limitations-of-the-constrained-profile).

Accuracy is reported for both precisions (FP32 and INT8) because quantisation is exactly
the trade the assessment asks about: mAP@0.5, mAP@0.5:0.95 (gap), queue MAE/RMSE.

---

## 4. Quantisation protocol

* Static (not dynamic) quantisation: onnxruntime has no CPU kernel for dynamically
  quantised convolutions, so a conv net must be calibrated.
* `QDQ` format with `QUInt8` activations and per-channel `QInt8` weights.
  Per-channel is not optional here: depthwise kernels have a tiny dynamic range per
  output channel and per-tensor scales visibly damage them.
* **Entropy** calibration (KL-divergence minimisation) over 128 letterboxed images from
  the *training* split (never the test split), MinMax as the selectable alternative.
* `quant_pre_process` (shape inference + BatchNorm folding) runs first: a standalone BN
  node cannot be quantised and would leave FP32 islands in the graph.
* Verification: `verify_onnx` runs the exported graph against the torch model on the same
  blobs and reports the max absolute output deviation, which is recorded in the export
  report next to the file sizes.

---

## 5. What is *not* measured (and why that is stated)

* No real checkout-lane video was public and verifiable: the queue clips are street
  scenes with a specified ROI, which exercises the same operator mechanics (ROI polygon +
  anchor rule + tracker) but not the same visual distribution. Stated in
  [RESULTS.md](RESULTS.md#limitations).
* Stock-out forecasting is evaluated on a synthetic-but-physical occupancy series derived
  from the SKU gap labels (see `tasks/forecast/`), not on a real week of store footage.
* No thermal/energy measurement: not available on this host.
