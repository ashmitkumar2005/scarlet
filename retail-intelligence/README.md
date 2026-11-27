# On-Device Retail Store Intelligence Platform

**G25 · CSE276 CA-1 · Smart India Hackathon 2026, PS SIH26179 (Qualcomm Inc)**

A retail analytics pipeline that detects **shelf gaps** and counts the **checkout queue**
from a video stream, runs the whole inference path **on the device** (CPU-only, INT8,
≤2 threads, ≤2 GB RSS, model ≤25 MB), and shows a live store dashboard — while keeping
**100% of frames on the machine**. No cloud call at inference, no frame, crop, embedding or
hash transmitted, and the only upload path that exists is aggregate counts behind a flag
that ships off.

Group: Aastha Kumari (12508826) · Ashmit Kumar (12505327) · Section K3P25OR

---

## Quickstart

```bash
make setup-train               # .venv + torch CPU + inference/dev extras   (needs PyPI once)
make data                      # download + checksum + cite the public datasets
make data-gap data-queue       # build the processed splits, gap labels and queue clips
make train-shelf train-queue   # train the two nano detectors              (~1-2 h on 12 CPU cores)
make export quantize           # torch -> ONNX FP32 and INT8
make eval bench-all            # mAP / MAE / FPS / latency / RSS tables     -> results/
make demo                      # offline end-to-end: sample clip -> dashboard
```

Then open <http://127.0.0.1:8000>.

Already have the artifacts? `make setup && make demo` is enough — the demo is fully offline
(bundled clip + local ONNX files, no downloads, no telemetry).

Every command, its expected output and its timings are in [docs/RUNBOOK.md](docs/RUNBOOK.md).

---

## What it does

| | shelf | queue |
|---|---|---|
| question | where is the shelf empty? | how many people are in the lane, and how long will they wait? |
| model | TinyDet `product`, 3 anchor-free levels, ~384k params | TinyDet `person`, same architecture |
| on top | row estimation → 1-D occupancy intervals → gap boxes | ROI polygon → IoU/ByteTrack-style tracker → median smoothing → Little's law |
| measured by | COCO-style mAP@0.5 and mAP@0.5:0.95 on synthesised gap ground truth | frame-level count MAE / RMSE on held-out clips with human annotations |

The gap detector is **not** a second neural network: it is geometry over the product boxes
(shelf rows, occupancy intervals, a local-median width threshold). That is what makes the
gap head impossible to hallucinate and what lets the thresholds be tuned per store without
retraining.

---

## Headline constraints, and how each is enforced

| requirement | how it is met | evidence |
|---|---|---|
| 100% of frames stay on device | serving path imports no HTTP client, cloud SDK or torch; dashboard draws geometry, never video | `tests/test_privacy_no_egress.py` (static `ast` scan + a ≥50-frame run with all non-loopback sockets patched to raise) |
| CPU-only, INT8, ≤2 threads | `configs/device_pi5.yaml` pins the profile; ONNX Runtime session options cap threads | `results/metrics_pi5.json` `stage_p50_ms`, `peak_rss_mb` |
| ≤2 GB RSS | single-process pipeline, bounded ring buffer, SQLite WAL | `results/metrics_pi5.json` `peak_rss_mb` |
| ≤25 MB model | depthwise-separable nano detector + INT8 quantisation | export report `size_int8_mb` |
| no cloud at inference | registry loads local `.onnx` files; the calibrator reads train-split images | `models/registry.py`, `models/export.py` |
| training/inference separable | `pip install -e .[infer]` has no torch; the static scan bans torch in the serving path | `pyproject.toml`, privacy test |
| public data, cited | three public datasets, checksummed, with licences and citations | [docs/DATASETS.md](docs/DATASETS.md), `python scripts/download_data.py --verify` |
| no TODO bodies / stubs | every module implements its contract; the suite fails if a test is skipped without a reason | `make test` |

---

## Headline results (full tables, per-precision, with commands: [docs/RESULTS.md](docs/RESULTS.md))

| what | measured | target | verdict |
|---|---|---|---|
| shelf product mAP@0.5 (FP32 / INT8, 2935 test images) | **0.6023** / **0.5588** | — (accuracy baseline) | reported |
| shelf **gap** mAP@0.5 (FP32 / INT8) | **0.1206** / **0.1023** | — | reported |
| queue count MAE, held-out clip (FP32 / INT8) | **2.120** / **2.572** on a GT mean of 3.40 | — | reported |
| end-to-end FPS, constrained profile (INT8, 2 threads, 640x640) | **15.00** | ≥ 10 | **pass** |
| end-to-end FPS, dev profile (FP32, 6 threads, 640x640) | **15.96** | ≥ 30 | **miss — needs 1.9×** |
| peak RSS, constrained profile | **354 MB** | ≤ 2 GB | pass |
| model size (shelf / person, INT8) | **0.75 MB** / **4.03 MB** | ≤ 25 MB | pass |
| frames leaving the device | **0** (socket-ban test, 55 frames) | 0 | pass |
| cloud-scale baseline (4× model, accuracy only, FP32) | 0.2837 product mAP@0.5 on 400 images, 2 epochs × 600 images | reference | budget-limited, stated as such |

Numbers come from `results/*.json`; each row's producing command is recorded in
[docs/RESULTS.md](docs/RESULTS.md). Figures: `results/figures/` (gap example, queue trace,
latency, dashboard screenshot, data overview, label synthesis).


---

## Repository map

```
retail-intelligence/
  configs/        default.yaml + device_dev.yaml + device_pi5.yaml (extends chain)
  docs/           ARCHITECTURE, FILES, METRICS, DATASETS, PRIVACY, DECISIONS, RUNBOOK,
                  RESULTS, WALKTHROUGH
  src/retail_intel/
    config.py logging_setup.py metrics.py cli.py
    io/           video_source (file/camera/RTSP + ring buffer), image_ops (letterbox)
    models/       arch (TinyDet), loss, postprocess, base (Detector ABC),
                  detector_onnx, detector_torch, export, registry
    tasks/shelf/  sku110k_dataset, labels (gap synthesis), shelf_geometry, gap_detect, shelf_model
    tasks/queue/  crowd_dataset, roi, tracker, counter, queue_model
    tasks/forecast/ features, stockout
    pipeline/     frame_result (frozen schema), pipeline, scheduler, metrics_runtime
    storage/      db (schema+migrations), events (gap events, samples, alerts)
    server/       app (FastAPI + /ws), ws_hub, static/ (dashboard)
  scripts/        download_data, prep_skus, make_gap_labels, make_queue_labels,
                  make_sample_clip, benchmark_device, train_cloud_baseline,
                  gen_files_table, make_figures, run_e2e_demo.sh
  tests/          27 modules, including the two privacy checks and the frozen-schema test
  notebooks/      01 data exploration · 02 gap label synthesis · 03 error analysis
```

The per-file table — purpose, key functions, inputs/outputs, how to run or test — is
[docs/FILES.md](docs/FILES.md), generated from the files' own docstrings by `make docs`.

---

## Configuration

`configs/default.yaml` holds every path, threshold, ROI polygon, model id and device knob.
Device files `extends:` it and override what they need:

```yaml
# configs/device_pi5.yaml
extends: default.yaml
infer: {input_size: 640, precision: int8, num_threads: 2}
video: {fps_cap: 15, ring_size: 4}
```

Any leaf can be overridden from the environment without editing files:

```bash
RETAIL_INTEL__INFER__SCORE_THRESH=0.42 make serve
```

Unknown keys and inconsistent values are rejected at load time with a precise message
(`ConfigError: unknown keys in 'infer': ['scor_thresh']`), because a silently ignored
threshold is worse than a crash.

---

## Privacy in one paragraph

The inference process reads frames, writes a local SQLite file and serves a loopback
dashboard that renders **boxes, counts and polygons** — no image is ever sent anywhere,
not even to the browser. Two independent checks back the claim: a static scan proving no
module on the serving path can even name an HTTP client, and a run of 55 frames with every
non-loopback socket call patched to raise, asserted to complete with zero attempts. Details,
including the threat model this does *not* cover, are in [docs/PRIVACY.md](docs/PRIVACY.md).

---

## License and data

Code: MIT (this repository). Datasets keep their own terms: SKU-110K (research use,
arXiv:1904.00853), MOT17 (MOTChallenge terms, arXiv:1603.00831), MOT20 (arXiv:2003.09003).
Full licences, URLs, checksums and citations: [docs/DATASETS.md](docs/DATASETS.md).
