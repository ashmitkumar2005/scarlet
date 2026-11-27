# Datasets: sources, licences, checksums and citations

Every dataset used by this project is public, was fetched by `scripts/download_data.py`,
and is recorded with its sha256 in `data/raw/manifest.json`. This document is generated
from that manifest; re-running the generator after a fresh download reproduces it.

Retrieval date: **2026-11-15** (Asia/Calcutta). Re-verify at any time with:

```bash
python scripts/download_data.py --verify      # re-hashes every file and re-resolves every URL
```

The verify pass prints `MISSING` / `MISMATCH` per file and `url OK / DEAD` per dataset, and
exits non-zero on any problem.

---

## 1. SKU-110K — shelf products (the gap task)

| | |
|---|---|
| what it is | 11,762 supermarket shelf images with 1.7M densely packed product boxes, one image per shelf |
| used for | training the product detector, and the hold-out synthesis that creates gap ground truth |
| mirror used | Hugging Face `benjamintli/sku110k` (parquet shards: JPEG bytes + boxes) |
| mirror URL | https://huggingface.co/datasets/benjamintli/sku110k |
| upstream | https://github.com/eg4000/SKU110K_CVPR19 |
| licence (as stated upstream) | released for non-commercial research use; the mirror repackages the official release |
| citation | Goldman, E., Herzig, R., Eisenschtat, A., Goldberger, J., Riva, O., Hassner, T. "Precise Detection in Densely Packed Scenes." CVPR 2019. arXiv:1904.00853 |
| split used | the dataset's own split: 8219 train / 588 validation / 2936 test images, split **by image** so no shelf leaks across splits |
| downloaded | all 2936 test images, all 588 validation images, a 2165-image slice of train (5 of 19 shards) |
| sha256 (first shard of each group) | see the table below |

**Why a mirror rather than the original release:** the official distribution is hosted
behind Google Drive links that cannot be fetched non-interactively with a verifiable
checksum. The Hugging Face mirror exposes the same images and boxes as versioned parquet
shards with a stable URL and a per-file digest, which is what `--verify` needs. The mirror
records arXiv:1904.00853 as its source, matching the upstream paper.

### Files (grouped)

| group | files | size | first sha256 |
|---|---|---|---|

| `sku110k` | 14 file(s) | 5932.9 MB | `32ddbf051294f753…` |


---

## 2. MOT17 — pedestrians (the queue task)

| | |
|---|---|
| what it is | 14 videos (7 train sequences in three public-detection variants each) with per-frame human-annotated pedestrian boxes |
| used for | training the person detector; the held-out queue clips whose ground-truth counts come from those annotations |
| mirror used | Hugging Face `Lekim89/MOT17` (original MOTChallenge directory layout) |
| mirror URL | https://huggingface.co/datasets/Lekim89/MOT17 |
| upstream | https://motchallenge.net/data/MOT17/ |
| licence (as stated upstream) | MOTChallenge terms: research use with attribution |
| citation | Milan, A., Leal-Taixe, L., Reid, I., Roth, S., Schindler, K. "MOT16: A Benchmark for Multi-Object Tracking." arXiv:1603.00831 |
| split used by us | train sequences 02/04/09/10/11 (every 2nd frame, 934 frames after the visibility/class filters) train the detector; the last 30% of sequence 13 (112 frames) selects the checkpoint; **sequence 05 is held out entirely** and provides the queue-evaluation clip; MOT20-01 is a cross-dataset stress clip |
| GT format | `frame, id, x, y, w, h, conf, class, visibility`; we keep class 1 (pedestrian), visibility ≥ 0.25, and drop 1-pixel boxes (the MOTChallenge convention) |

**Deliberate overlap avoidance:** the person detector never sees sequence 05, so the queue
MAE is measured on a scene it was not trained on. The train/validation frame sets are
asserted disjoint inside `scripts/make_queue_labels.py` (it refuses to run if they overlap).

### Files (grouped)

| group | files | size | first sha256 |
|---|---|---|---|

| `mot17` | 2672 file(s) | 448.1 MB | `c013c83274ae1193…` |


---

## 3. MOT20 — dense crowd (cross-dataset stress clip)

| | |
|---|---|
| what it is | 8 videos of very crowded scenes (MOT20-01 has ~30 people per frame) |
| used for | one held-out 200-frame clip: a detector trained on MOT17 has never seen a crowd this dense, and reporting that MAE is more honest than hiding it |
| mirror URL | https://huggingface.co/datasets/Lekim89/MOT20 |
| upstream | https://motchallenge.net/data/MOT20/ |
| licence (as stated upstream) | MOTChallenge terms: research use with attribution |
| citation | Dendorfer, P., Rezatofighi, H., Milan, A., Shi, J., Cremers, D., Reid, I., Roth, S., Schindler, K., Leal-Taixe, L. "MOT20: A benchmark for multi object tracking in crowded scenes." arXiv:2003.09003 |

### Files (grouped)

| group | files | size | first sha256 |
|---|---|---|---|

| `mot20` | 202 file(s) | 86.0 MB | `89fd0196d67a5eb6…` |


---

## 4. What we looked for and did not use

* **A public checkout-queue clip with counts.** Searched; nothing verifiable that is a
  retail lane with per-frame counts. The queue task therefore uses MOTChallenge ROI counts
  (real human annotations) and the visual domain mismatch is reported as a limitation.
* **A large pretrained detector trained on SKU-110K.** No checkpoint with verifiable
  provenance and matching licence was found, so the cloud baseline is a wider model trained
  on the same public data by `scripts/train_cloud_baseline.py`
  (see [DECISIONS.md](DECISIONS.md#cloud-baseline)).
* **Google Drive / Baidu-hosted dataset links.** Rejected because a checksum cannot be
  verified reliably and automated re-downloads are not reproducible.

---

## 5. Bundled sample clip (not a dataset)

`data/samples/shelf_queue_sample.mp4` is a synthetic composite of a SKU-110K shelf crop and
a MOT17-05 street crop, built offline by `scripts/make_sample_clip.py`, with its provenance
recorded in `data/samples/sample_manifest.json`. It exists so the demo runs with no network
and shows both panels live. **No reported metric is measured on it.**
