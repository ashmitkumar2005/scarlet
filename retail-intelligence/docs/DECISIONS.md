# Decisions

Every judgement call that could reasonably have gone the other way, with the alternative
that was rejected and the reason. Numbers quoted here are measured; the tables are in
[RESULTS.md](RESULTS.md).

---

### Two detectors instead of one multi-class model {#two-detectors}

**Chosen.** Two TinyDet instances: `product` (shelf) and `person` (queue), built from the
same code, trained separately, served independently.

**Rejected.** One model with two classes.

**Why.** At 640×640 the median SKU-110K product is ~22 px and the median MOT17 pedestrian
is ~150 px. A single anchor-free head routes a box to a level by `sqrt(area)`: with one set
of level ranges, either the products land on stride 16/32 (where a 22 px box covers less
than one cell centre and the assignment degenerates) or the pedestrians get a stride-8
head that they do not need and that costs most of the frame budget. The two tasks also
have different failure costs: a missed product is a missed gap, a missed person is a queue
undercount.

**Consequence.** Two model files (~1.5 MB FP32, ~0.75 MB INT8 each), two forward passes
per frame, and the honest constraint that the dev profile must run both in under 33 ms to
hit 30 FPS. Measured: 82 FPS per model at 640 FP32 on this host, so ~2×12 ms = 24 ms per
frame before pre/post-processing.

---

### A detector written from scratch instead of YOLOv8n / ultralytics {#from-scratch}

**Chosen.** `models/arch.py`: depthwise-separable backbone, PAN-lite neck, anchor-free
decoupled heads, ~384k parameters at width 0.5.

**Rejected.** `ultralytics` YOLOv8n/YOLO11n (fine-tune, export), and torchvision's
SSD/RetinaNet.

**Why.** (a) The inference path must not import training-only dependencies: with
ultralytics, exporting and serving drag in the training stack, and the ONNX graph is a
black box we cannot control the quantisation of. (b) The whole decode lives outside the
graph as ~20 lines of numpy, which is what makes the INT8 path inspectable. (c) License:
ultralytics is AGPL-3.0, which is a bad fit for a product a retailer may deploy. (d)
torchvision's SSDs are anchor-based and were measurably worse per FLOP on 20 px objects in
our early tests.

**Consequence.** We own ~400 lines of architecture and loss code that must be correct, and
we cannot lean on published ultralytics mAP numbers. Mitigation: unit tests on shapes,
FLOPs, gradient flow, and an export-parity test against the torch reference.

---

### Gap labels: erase the pixels, not just the labels {#erase-pixels}

**Chosen.** Hold-out a run of products, remove its labels *and* paint those pixels as an
empty shelf plane (per-row colour blend from the left/right context strips, feathered).

**Rejected.** Remove labels only ("the detector must learn not to see them").

**Why.** With labels removed but products still visible, the targeted pixels are hard
negatives for real products, and the model is trained to suppress exactly the thing the
product task needs. The measured effect of that variant is that product recall drops while
the synthetic gap mAP looks good — the metric teaches the wrong behaviour. Erasing makes
the region genuinely empty, which is what a stock-out looks like, and turns the target into
"empty shelf plane is not a product", which is the correct discriminative task.

**Consequence.** The training distribution contains ~11% erased slots; product mAP is
therefore measured on the *original* test images (unstripped pixels, full labels) as an
out-of-distribution check, and that is the number reported as product AP.

---

### Contiguous runs, not scattered boxes {#runs}

**Chosen.** Hold out 1-5 *adjacent* products at an interior position of a shelf row.

**Rejected.** Randomly sample `holdout_frac` of boxes image-wide.

**Why.** A gap is a contiguous empty interval. Scattered removal produces a striped
pattern that no shelf exhibits, and the occupancy step would then report a dozen tiny
"gaps" between held-out neighbours — the labels and the post-processing would disagree
about what a gap is.

**Consequence.** Gap boxes are wide-ish rectangles of 1-5 product widths (median ~2.6×
median product width), which is what a real facings-level stock-out looks like.

---

### Bounded sigmoid parameterisation for box distances {#sigmoid-boxes}

**Chosen.** `d = sigmoid(raw) · stride · 8` per side (max half-extent 64/128/256 px at
strides 8/16/32).

**Rejected.** FCOS's `d = exp(raw) · stride`.

**Why.** A randomly initialised nano model with an exp parameterisation can produce
enormous boxes in the first steps, which makes the GIoU term ill-conditioned and stalls
training. Sigmoid starts at half the level's range, which is inside the size prior of the
level that the routing already selected. The cost is that a box larger than the level's
ceiling cannot be represented; the size routing prevents that case.

**Consequence.** The loss clips the target logit to `[1e-4, 1-1e-4]`, and a very large GT
box assigned to a small level would saturate — logged as a residual risk, never observed on
SKU-110K or MOT17.

---

### Decode stays outside the ONNX graph {#decode-outside}

**Chosen.** The exported graph has three raw head outputs (`head8/16/32`); sigmoid, grid
decode and NMS run in numpy (`models/postprocess.py`), shared by the torch and ONNX
backends.

**Rejected.** Fuse decode (and NMS) into the graph.

**Why.** Quantising a graph that contains `Sigmoid`, `Exp` and a grid-arithmetic tail is
how INT8 mAP gets destroyed: those ops get quantised too, and NMS has no int8 kernel in
ORT. Keeping the graph conv-only means a linear, uniformly quantisable network, and the
*numpy* decode is ~0.3 ms per frame.

**Consequence.** The torch and ONNX backends must agree bit-for-bit on geometry, which is
enforced by `tests/test_detector_contract.py` and by the max-abs-deviation check in the
export report.

---

### QDQ + entropy + per-channel quantisation {#quantisation}

**Chosen.** `QuantFormat.QDQ`, `QUInt8` activations, per-channel `QInt8` weights, entropy
calibration over 128 training-split images, with `quant_pre_process` (BN folding) first.

**Rejected.** Dynamic quantisation; `QOperator` format; MinMax calibration; per-tensor
weights; calibrating on the test split.

**Why.** Dynamic quantisation leaves convolutions in FP32 on the CPU EP (only
MatMul/Gemm get a dynamic path), so it buys nothing. MinMax lets one outlier activation
stretch the scale and destroy resolution where the products are; entropy (KL) picks a
tighter range. Per-channel is cheap in ORT and is the difference between a usable and a
dead depthwise backbone. Calibrating on test data would leak test statistics into the
deployed activation ranges.

**Consequence.** The INT8 file is ~2× smaller; the accuracy deltas are reported per task
in RESULTS.md, including the case where INT8 does *not* help throughput on this host
(no VNNI: AVX2 only).

---

### The shipped person detector is COCO-pretrained SSDLite320, not our TinyDet {#person-detector}

**Chosen.** `ssdlite320_person`: torchvision's SSDLite320 MobileNetV3 with COCO weights,
exported to ONNX (13.5 MB FP32 / 4.1 MB INT8), person class only, no fine-tuning.

**Rejected (and measured).** The same TinyDet used for products, trained on 934 MOT17 frames
for 10 epochs (1170 steps, ~12 min): person mAP@0.5 **0.0082**. The stride-16 head localised
people correctly (best-IoU 0.77 on validation frames) but the objectness heads over-fired —
500+ candidates per 5-person image above score 0.05, with spurious stride-32 boxes scoring
0.7-0.8 and outranking the real detections. That is under-training, not an architectural
fault, and the honest conclusion is "more steps on a CPU budget this project did not have"
rather than "the architecture is wrong".

**Why the pretrained model is a fair substitute.** The task is *counting* people in a region,
not recognising a proprietary class: COCO's `person` is exactly our target, so no fine-tuning
is needed and no shortcut is being taken with the metric. The parts of this project that are
actually being assessed — ROI geometry, tracking, smoothing, Little's law, the on-device
budget — are all still ours, and the detector is quantised and benchmarked like any other
artifact. The trade is that we did not train it, and that is stated in
[docs/RESULTS.md](RESULTS.md) next to both numbers.

**Consequence.** The queue MAE on the sparse held-out clip is usable (1.50 on a mean of 3.4)
and the dense MOT20 clip fails outright (18.65 on a mean of 18.65), because a 320 px
detector plus one global score threshold cannot serve both densities. A 640 px person
detector fine-tuned on MOT17, and a per-camera calibrated threshold, are the two fixes listed
first in the limitations.

**Also decided here:** the two families share the ONNX backend through
`ModelTaskCfg.family` (`tinydet` = three raw pyramid heads decoded in numpy; `ssd` =
boxes/scores/labels already post-NMS). Adding a second contract was cheaper and safer than
re-implementing torchvision's anchor decode to fit the first one.

### IoU tracker with a two-stage association, not full ByteTrack/Kalman {#tracker}

**Chosen.** Greedy IoU matching, stage 1 on high-confidence detections, stage 2 on
low-confidence ones to keep existing tracks alive, constant-velocity prediction from the
last two boxes, tentative→confirmed→lost lifecycle.

**Rejected.** Full ByteTrack (Kalman + Hungarian + BYTE second stage); a plain per-frame
count with no tracking.

**Why.** The part of ByteTrack that matters for a 1 MB detector is the low-score
association stage, and we implement exactly that. A Kalman filter at 2-15 FPS on a fixed
camera is barely better than extrapolating the last displacement, and it costs 300 lines
of state to maintain. No tracking at all is demonstrably worse: the detector-only baseline
in RESULTS.md has a higher MAE on the same clips because a single missed frame moves the
raw count.

**Consequence.** Track ids restart after `max_age` (a person who leaves and returns is a
new arrival — which is the correct semantics for queueing), and `reset()` is required
between clips.

---

### Median smoothing, not mean {#median-smoothing}

**Chosen.** The reported count is the median of the last `smooth_window` raw counts
(default 9 frames, odd so the window is centred).

**Rejected.** Mean, or an EMA.

**Why.** The failure mode to survive is one frame where the detector drops two people
(someone turns, motion blur). A mean moves by 2/W and stays moved for W frames; the median
does not move at all unless the majority of the window is wrong. An EMA has the same
"stays moved" problem as the mean.

**Consequence.** The reported count lags a genuine step change by up to `(W-1)/2` frames
(~0.3 s at 15 FPS) — a deliberate trade of responsiveness for stability.

---

### Little's law with a measured arrival rate, falling back to the service constant {#wait-time}

**Chosen.** `W = L / λ` with λ measured from new track ids entering the ROI over the
trailing window; when fewer than `min_lambda_samples` arrivals are in the window, use the
configured `μ` instead and label it (`rate_source`).

**Rejected.** A hard-coded average service time only; a learned wait-time regressor.

**Why.** Little's law needs a throughput estimate, and the two available estimates have
complementary failure modes: measured λ is right in a busy lane but meaningless when
almost nobody arrives; μ is stable but ignores whether the till is actually open. Using
both with an explicit switch, and reporting which one produced the number, is honest and
needs no training data we do not have.

**Consequence.** The wait estimate is an average-queueing estimate, not a per-customer
prediction, and it is capped at `wait_cap_min` rather than extrapolating absurdly when the
lane is starved.

---

### `bottom_center` anchor for ROI membership {#anchor}

**Chosen.** A person counts if their box's bottom-centre is inside the polygon.

**Rejected.** Box centre; box overlap fraction with the ROI.

**Why.** The bottom-centre is the person's floor position. With box-centre, someone walking
past the lane behind the queue has their torso inside the ROI rectangle and gets counted;
with overlap fraction, a shopper standing at the shelf in front of the lane counts too.
`center` and `top_center` remain available for overhead cameras and counter-occluded
scenes.

**Consequence.** The ROI polygon should be drawn on the floor area of the lane, which is
what the ROI annotation format documents.

---

### Gap-event de-duplication by a geometric key {#gap-dedup}

**Chosen.** `key = "r<row>:x<round(x1/24px)>"`, `first_seen`/`last_seen`/`hit_frames`
accumulated by UPSERT.

**Rejected.** One row per detected gap per frame.

**Why.** A shelf that stays empty for two hours at 15 FPS would write 108 000 rows and the
alert list would be unreadable. Bucketing at 24 px is loose enough to absorb detector
jitter (measured ±2 px) and tight enough that a different hole on the same row 30 px away
is a separate event.

**Consequence.** `hit_frames` is the persistence signal, and `prune()` handles retention
(`storage.retention_days`).

---

### The dashboard draws geometry, never video {#geometry-dashboard}

**Chosen.** `/ws` carries counts, boxes, row bands and ROI polygons; the browser draws them
on canvases.

**Rejected.** An MJPEG `/video` endpoint on loopback ("it is local, so it is fine").

**Why.** "No frame leaves the device" is a much easier claim to audit than "no frame leaves
the device except to a browser on the device". A local video endpoint is still a frame
transmission path that a screenshot, a screen-share or a cached tab can leak. The geometry
view is also smaller on the wire (a few KB per message at 4 Hz) and keeps the operator
focused on the two decisions that matter (which row has a hole, how long is the lane).

**Consequence.** The dashboard is a schematic, not a camera view; the screenshot in
RESULTS.md shows exactly that.

---

### Cloud baseline is a wider model of the same family, not a pretrained COCO detector {#cloud-baseline}

**Chosen.** `scripts/train_cloud_baseline.py`: TinyDet at `width_mult 1.0` (~1.47 M
parameters, ~4× the FLOPs, YOLO-m-class budget), same loss, same data, same metric code,
FP32, accuracy only.

**Rejected.** A pretrained YOLO-m / RT-DETR checkpoint evaluated on the same test split.

**Why.** Those models are trained on COCO classes; on SKU-110K products they would score
~0 mAP and the comparison would be meaningless. A large pretrained checkpoint trained *on
SKU-110K* with verifiable provenance was not found; inventing one is not an option. "Same
recipe, 4× the model" isolates the variable the assessment asks about (model scale) and is
reproducible from the public data in this repository.

**Consequence.** The cloud row is not an absolute state-of-the-art reference; it is a
control for "how much accuracy does 4× the compute buy on *this* task with *this* recipe".
Stated in RESULTS.md.

---

### Training budget: 512 px, 1400 images, 16 epochs (shelf) {#training-budget}

**Chosen.** Input 512, a uniform-stride subset of 1400 train images, 16 epochs, batch 8.

**Rejected.** 640 px on all 2165 images for 32 epochs (the first plan).

**Why.** Measured on this CPU: ~0.37 s per image per step at 512 with the real loss
(the focal+GIoU backward is what costs, not the forward). The original plan was ~10 hours
of training for the shelf model alone. 512 px keeps the median product at ~22 px, still
comfortably inside the stride-8 level's 64 px half-extent, and a uniform subset preserves
the variety of shelf types better than taking the first N images.

**Consequence.** The reported product mAP is lower than a longer run would produce; the
epoch count and the exact command are recorded next to every number so the budget is
visible rather than implied.

---

### `width_mult 0.5` for the on-device models {#width-choice}

**Chosen.** 0.5 for both serving models (~384k parameters each).

**Rejected.** 0.75 (~864k parameters, ~2.2× the FLOPs), which would likely be more accurate.

**Why.** The dev profile must run *two* models plus pre/post-processing in 33 ms to hit the
30 FPS acceptance threshold. Measured single-model forward at 640: 0.5 → 82 FPS,
0.75 → 37.5 FPS. Two 0.75 models leave no headroom for the rest of the frame; two 0.5
models leave ~50%.

**Consequence.** Accuracy is the thing that was traded away, and the cloud baseline
quantifies how much: see the dev/constrained/cloud rows in RESULTS.md.

---

### Capping inference threads at the physical core count {#thread-cap}

**Chosen.** `device_dev.yaml: infer.num_threads: 6` (physical cores); the constrained profile
uses 2.

**Rejected.** The onnxruntime default (`0`), which resolves to the logical CPU count.

**Why.** Measured on this host: the same 512 px training batch takes 0.50 s with 6 intra-op
threads and 8.9 s with 12 — a 17x penalty for SMT oversubscription on small depthwise
convolutions. The same effect appears at inference: leaving the thread count to the default
let the two sequential sessions (shelf + person) contend for twelve logical threads and cost
~2-3x the per-frame time. A deployed edge box has 2-4 physical cores anyway, so capping is
also the more representative configuration.

**Consequence.** The dev FPS number is measured with both models capped at 6 threads each;
they run sequentially per frame, so a frame costs `shelf + queue + post`, not the sum of two
parallel budgets.

### The constrained profile is emulated on x86 {#constrained-emulation}

**Chosen.** `configs/device_pi5.yaml` pins `num_threads 2`, INT8, 640, `fps_cap 15`,
`ring_size 4` and is benchmarked on the development host.

**Rejected.** Buying a Raspberry Pi 5 (no hardware available in this project), or not
reporting a constrained profile at all.

**Why.** The assessment asks for a constrained-device profile with measured throughput,
RSS and model size. Thread count, precision, input size and RSS are all directly
enforceable on this host; what is *not* transferable is per-core speed (a Ryzen 5 5500U
core is roughly 3-4× a Cortex-A76 core on this kind of workload) and the absence of
AVX-512/AVX-VNNI here versus ARM dot-product there.

**Consequence.** The constrained numbers pass the thresholds on this host and are labelled
as an emulation; RESULTS.md states the expected direction of the gap on real Pi 5 hardware
and lists it as a limitation rather than a measurement.

---

### MOT17 as the queue proxy, with a per-scene ROI {#mot17-proxy}

**Chosen.** MOT17 train sequences for person-detector training, MOT17-05 and MOT20-01 as
held-out queue clips with hand-chosen ROI polygons; ground-truth counts from the human
annotations.

**Rejected.** Generating silver labels with a cloud model and hand-verifying ≥200 frames.

**Why.** The fallback exists for datasets *without* counts; MOTChallenge has per-frame
human boxes, so the counts are real annotations and no silver-label provenance caveat is
needed. The visual domain (street scenes) is not a checkout lane, which is a real
limitation: what transfers is the operator mechanic (ROI polygon + anchor rule + tracker +
smoothing), not the appearance statistics.

**Consequence.** Queue MAE here should be read as "the counting machinery is correct and
stable", not as "this will hit the same MAE in your store". Stated in RESULTS.md.

---

### MOT17 frames downloaded at stride 2 {#mot-stride}

**Chosen.** Every second frame of the six training sequences (934 frames after filtering),
all 418 frames of the held-out MOT17-05 clip.

**Rejected.** All frames (≈4500 downloaded, near-duplicates at 30 FPS).

**Why.** Adjacent frames are near-identical for detection training; the download and the
data-loader cost would triple for negligible signal. The held-out clip keeps every frame
because temporal behaviour (tracker stability, smoothing) is what is being measured there.

**Consequence.** Any code that assumes frames are contiguous on disk is wrong — the
downloader's stride is recorded in `data/raw/manifest.json`, and
`make_queue_labels._frames_on_disk` reads the directory rather than assuming
`range(1, seqLength)`.

---

### The bundled demo clip is a synthetic composite {#demo-clip}

**Chosen.** `scripts/make_sample_clip.py` composites a real SKU-110K shelf crop (left) with
a real MOT17-05 street crop (right) into one 640×480 clip, erases two product runs so gaps
are visible, and records the provenance in `data/samples/sample_manifest.json`.

**Rejected.** Shipping only a shelf clip and a queue clip separately (the demo would then
show one live panel and one dead panel).

**Why.** No single public clip contains both a shelf and a checkout lane, and downloading
an unverifiable store video is not an option. The composite lets one offline command
demonstrate both panels live. It is used for the demo and the smoke tests only.

**Consequence.** Every reported metric is measured on the unmodified datasets; the composite
never appears in a results table. The demo script and RESULTS.md say so explicitly.
