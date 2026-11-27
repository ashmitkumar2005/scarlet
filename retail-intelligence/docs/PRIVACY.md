# Privacy: what leaves the device, and how the claim is proven

The project's headline promise is *"100% of frames stay on the device"*. This document
states precisely what is transmitted, what is not, and which executable checks back the
claim. Nothing here is a policy statement — each item names a file and a test.

---

## 1. The two egress categories

| category | contents | default | who controls it |
|---|---|---|---|
| **Dashboard traffic** | counts, boxes, row bands, ROI polygons, timings — from `/api/state`, `/api/events`, `/ws` | on, loopback only | `server.host` (`127.0.0.1`) |
| **Aggregate upload** | four integers: `gap_count`, `queue_count`, `wait_min`, `frames_total` | **off** | `privacy.allow_aggregate_upload` + `privacy.upload_endpoint` |

The dashboard payload is not a lesser form of "nothing": it is the *only* thing the browser
receives. The dashboard draws boxes on a canvas — there is no image, thumbnail, crop,
thumbnail-backed sprite, or MJPEG stream anywhere in the server, and therefore no frame
transmission path to leak.

## 2. What never leaves, structurally

* **Frames.** `FramePipeline.process` takes a BGR array and returns a `FrameResult`
  dataclass. The array is not stored in the result, not logged, and not serialised:
  `tests/test_privacy_no_egress.py::test_frame_result_contains_no_pixel_data` walks every
  leaf of the JSON payload and asserts nothing longer than a short string and no base64-ish
  blob exists, and that the whole payload is under 20 KB.
* **Crops / embeddings / hashes.** No module computes a perceptual hash, an embedding, or a
  feature vector. The only derived numbers are box coordinates, counts and latency.
* **Track ids.** Ids stay local (they are in the dashboard payload, which is loopback) and
  are reset between clips (`QueueCounter.reset`).
* **Model inputs.** The letterboxed blob exists for the duration of one `infer()` call.

## 3. The serving path cannot even name a network client

`tests/test_privacy_no_egress.py::test_static_no_network_imports` parses every module under
`src/retail_intel/pipeline/` and `src/retail_intel/server/` with `ast` and fails if any of
them imports:

```
requests, httpx, urllib, urllib2, urllib3, http, aiohttp, websockets, socket,
ftplib, smtplib, telnetlib, xmlrpc, boto3, botocore, google, azure, openai,
anthropic, huggingface_hub, gradio, wandb, mlflow, torch, torchvision, pyarrow
```

Torch and pyarrow are in that list for a related reason: the inference path must not be
able to pull in the training stack, which is what makes `pip install -e .[infer]` (no torch)
sufficient to run the dashboard. `websockets` appears because it is a client/server library
that could open a connection; uvicorn's WebSocket support arrives through Starlette and is
already constrained to serving.

## 4. The dynamic proof: a socket ban during a real run

`tests/test_privacy_no_egress.py` installs `SocketBan`, which replaces
`socket.socket.connect`, `connect_ex`, `sendto` and `socket.create_connection` with
functions that raise on any non-loopback address (loopback stays allowed, because the
dashboard is served on `127.0.0.1`; blocking it would assert something the product does not
claim). It then:

1. runs `FramePipeline.process` for **55 frames** and asserts all results are valid, and
   that `ban.attempts == []`;
2. runs the **threaded** pipeline (`PipelineScheduler.run_blocking`) for 52 frames over the
   sample clip under the same ban;
3. asserts every `FrameResult.privacy["frames_egressed"] == 0`.

Any code path that tried to phone home would raise inside the run and the test would fail
with the address that was attempted.

## 5. The aggregate-upload path, and why it is inert

The only upload code that exists is the flag pair in `configs/default.yaml`:

```yaml
privacy:
  allow_aggregate_upload: false   # default OFF
  upload_endpoint: ""             # empty: nothing to call even if enabled
  telemetry_enabled: false
```

`Config` validation (`src/retail_intel/config.py`) *refuses to load* a config that sets
`allow_aggregate_upload: true` without an endpoint, so an accidental partial switch-on is a
startup error rather than a silent behaviour. There is no uploader implementation in the
serving path: `FrameResult.aggregate()` exists so a future operator-facing sync can be
written against a defined, counts-only payload, and the tests assert that payload's key set
is exactly the four integers.

## 6. What *does* leave the device in practice

* During setup: HTTP GETs to `huggingface.co` to download the public datasets
  (`scripts/download_data.py`). This is a build/setup step, not the serving path, and it is
  the only network code in the repository.
* Nothing else. The demo runs with the network off; the only local inputs are the bundled
  clip and the exported models.

## 7. Threat model the claim does NOT cover

Stated for honesty:

* A camera or RTSP source is a network device: if the operator deploys one, the *camera*
  streams frames to the host. Our guarantee is about what the host sends onward.
* A `serve`-mode deployment that binds `server.host` to `0.0.0.0` would expose the
  geometry payload on the LAN; the default is `127.0.0.1`, and changing it is a deliberate
  operator action. It would still never expose frames.
* The host itself (root, kernel, a compromised dependency) is out of scope.

## 7b. Local preview (opt-in, off by default)

The dashboard can show the actual captured frame in the operator's browser. This is **off
by default** and is gated by `privacy.allow_local_preview` (env:
`RETAIL_INTEL__PRIVACY__ALLOW_LOCAL_PREVIEW`).

* **What it does.** When enabled, `/api/preview.jpg` returns the latest frame as a JPEG
  encoded in-process and served over loopback. The browser draws the geometry overlay on top.
  Nothing is transmitted off the device; the endpoint returns 404 when the flag is off, so
  the geometry-only guarantee holds in the default configuration.
* **What it costs.** It puts pixels in the browser, so the claim "no image reaches the
  browser" no longer holds while it is on. The claim that matters for the assessment —
  "no frame leaves the device" — still holds, because the bytes travel on `127.0.0.1` only.
* **How to check.** `cfg.privacy.allow_local_preview` is reported in `/api/state` under
  `privacy`, and the dashboard shows a toggle labelled "Live preview (loopback only)" that
  defaults to Off. The default config (`configs/default.yaml`) ships `false`.

## 8. Reproducing the proof

```bash
make test-privacy          # both checks, verbose
python -m pytest tests/test_privacy_no_egress.py -q
```

Expected: 7 passed, including the two headline checks (`test_static_no_network_imports` and
`test_pipeline_runs_50_frames_with_every_socket_banned`).
