# Runbook

Every command needed to go from a fresh checkout to a running dashboard, in the order you
need them, with what to expect. All commands are run from the repository root
(`retail-intelligence/`). Numbers quoted as *expected* come from this project's own runs;
the measured values are in [RESULTS.md](RESULTS.md).

---

## 0. Environment

```bash
make setup-train        # .venv + [infer,dev] + torch CPU wheels (≈2.5 GB download)
# or, to run only the dashboard + benchmark on already-exported models:
make setup              # .venv + [infer,dev], no torch
```

`make setup-train` needs PyPI once. Everything after this can run offline.

Sanity check:

```bash
.venv/bin/python -c "import retail_intel, onnxruntime, torch; print(retail_intel.__version__, onnxruntime.__version__, torch.__version__)"
# 0.1.0 1.32.0 2.15.0+cpu
```

---

## 1. Data (needs the network once)

```bash
make data                                   # download + checksum + print citations
.venv/bin/python scripts/download_data.py --verify   # re-hash + re-resolve URLs
```

Expected: `[verify] all files match the manifest`, ~6.9 GB under `data/raw/`, 2888 tracked
files. Idempotent — a second `make data` downloads nothing.

Then the derived splits (CPU-heavy; ~5 min for the parquet conversion, ~4 min per split for
the gap-label synthesis on 12 cores):

```bash
make data-gap        # sku110k parquet -> COCO, then hold-out gap labels + erased pixels
make data-queue      # MOT17 person indices + held-out clips with GT counts
.venv/bin/python scripts/make_sample_clip.py    # the bundled offline demo clip
```

Expected at the end of `make data-gap`:

```
[make_gap_labels] train: {'images': 2165, 'products': 282268, 'gaps': 14068,
                          'gaps_per_image': 6.5, 'heldout_frac_realised': 0.1099, 'selfcheck': {'problems': []}}
[make_gap_labels] val:   {'images': 588,  'products': 81251,  'gaps': 3814, ...}
[make_gap_labels] test:  {'images': 2935, 'products': ..., 'gaps': 19127, ...}
```

---

## 2. Train

```bash
make train-shelf     # product detector: 16 epochs, 1400 images, 512 px  (~2-3 h on 12 CPU cores)
make train-queue     # person detector:  14 epochs,  934 frames, 640 px  (~1.5-2 h)
```

Each prints a per-epoch line and writes `artifacts/<task>/tinydet_<task>_history.json` plus
`tinydet_<task>_best.pt` / `_last.pt`. Checkpoint selection uses product mAP@0.5 on the
held-out gap-validation split (48 fixed images) for the shelf model and person mAP@0.5 on
the held-out MOT17-13 slice for the queue model.

Fast wiring check (seconds, not hours):

```bash
.venv/bin/python -m retail_intel.cli train --task shelf --smoke
.venv/bin/python -m retail_intel.cli train --task queue --smoke
```

Cloud-scale accuracy baseline (4× the model, same data/recipe, accuracy only):

```bash
.venv/bin/python scripts/train_cloud_baseline.py --config configs/device_dev.yaml
# prints: [cloud] width_mult=1.0 input=512 params=1,473,215 images=900 epochs=4 batch=4
```

---

## 3. Export + quantise

```bash
make export          # torch -> ONNX (FP32), with calibration from the TRAIN split
make quantize        # additionally emits the INT8 graphs
```

One-shot with both, plus the parity check:

```bash
.venv/bin/python -m retail_intel.cli export --task shelf --config configs/device_dev.yaml
.venv/bin/python -m retail_intel.cli export --task queue --config configs/device_dev.yaml
```

Expected output (per task): a JSON report with

```
"size_fp32_mb": …, "size_int8_mb": …, "compression": ~2,
"calibration": {"method": "Entropy", "format": "QDQ", "n_images": 128},
"parity": {"max_abs_dev": <small>, "fp32_max_abs_dev": <smaller>}
```

`parity.max_abs_dev` is the maximum absolute output difference between the torch model and
the quantised ONNX graph on the calibration set. If it jumps from ~1e-6 (FP32) to something
large, the export or the calibration is broken — check before benchmarking.

---

## 4. Evaluate

```bash
make eval            # product mAP + gap mAP + queue MAE/RMSE, writes results/eval_*.json
```

Or separately, per precision (this is how the RESULTS table is produced):

```bash
.venv/bin/python -m retail_intel.cli eval --task shelf --config configs/device_dev.yaml  --precision fp32 --split test
.venv/bin/python -m retail_intel.cli eval --task shelf --config configs/device_pi5.yaml --precision int8 --split test
.venv/bin/python -m retail_intel.cli eval --task queue --config configs/device_dev.yaml  --precision fp32
.venv/bin/python -m retail_intel.cli eval --task queue --config configs/device_pi5.yaml --precision int8
```

Debug a subset with `--limit 50` (images/frames) — the numbers are then only indicative, and
the JSON records the fact through `n_images`.

---

## 5. Benchmark

```bash
make bench-all
# = scripts/benchmark_device.py on device_dev (fp32) and device_pi5 (int8, 2 threads)
#   plus a cloud-model size/accuracy note; writes results/metrics_{dev,pi5}.json
```

Expected keys in each JSON: `fps`, `fps_from_latency`, `latency_p50_ms`, `latency_p95_ms`,
`peak_rss_mb`, `stage_p50_ms.shelf_infer/queue_infer/gap_detect`, `model_files.*.size_mb`,
`environment.cpu_model`, and the exact `command` string used.

A single run: `.venv/bin/python scripts/benchmark_device.py --config configs/device_pi5.yaml --frames 300`

---

## 6. Serve / demo

```bash
make serve                                   # dashboard on the sample clip, http://127.0.0.1:8000
.venv/bin/python -m retail_intel.cli serve --source 0                 # USB camera
.venv/bin/python -m retail_intel.cli serve --source rtsp://CAM/stream # RTSP
make demo                                    # one command: offline run + dashboard
```

Open `http://127.0.0.1:8000`: shelf panel (row bands, gap boxes), queue panel (count, wait
estimate, sparkline, tracks) and the FPS/latency header. `Ctrl-C` stops it.

Useful debug switches:

```bash
.venv/bin/python -m retail_intel.cli --verbose serve --source data/samples/shelf_queue_sample.mp4
curl -s localhost:8000/api/state | head -c 400
curl -s localhost:8000/api/events?limit=5
```

---

## 7. Tests

```bash
make test            # whole suite
make test-privacy    # the egress checks only (static import scan + socket ban)
.venv/bin/python -m pytest tests/test_gap_detect.py -q          # one module
```

Expected: everything passes; the model-dependent tests skip with an explicit reason if the
artifacts have not been built yet.

---

## 8. Common failure modes

| symptom | cause | fix |
|---|---|---|
| `FileNotFoundError: checkpoint not found` | models not trained/exported | `make train-shelf` / `make export` |
| `FileNotFoundError: missing processed split …` | derived data not built | `make data-gap` / `make data-queue` |
| `ConfigError: unknown keys in …` | a typo or a stale overlay | run `cli config --print`, fix the YAML |
| dashboard shows `waiting for the first frame…` | the scheduler failed to open the source | check the server log; verify the path with `ls` |
| FPS far below the table value | another training run is occupying the CPU | stop it, or use `taskset`/`nice` |
| INT8 slower than FP32 | expected on this host (no AVX-VNNI; see RESULTS.md) | nothing to fix; it is reported |
