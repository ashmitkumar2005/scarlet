#!/usr/bin/env python3
"""Measure throughput, latency, memory and model size on a device profile.

Purpose
    Produce the numbers in the acceptance table: end-to-end FPS (steady state), p50/p95
    latency, peak RSS, model file size — for the profile named by ``--config``. Also
    measures the detector alone (without the pipeline around it) so it is clear how much
    of the frame budget is the network and how much is the rest of the system.

Inputs
    ``--config configs/device_{dev,pi5}.yaml``, ``--frames`` (default 300), a video
    source (defaults to the bundled sample clip so the measurement is reproducible
    offline), optional ``--cloud-baseline`` (big model, accuracy only).

Outputs
    ``results/metrics_<profile>.json``:
      environment (cpu, threads, onnxruntime version, git-free build info),
      models (file sizes, params), latency percentiles, fps, peak RSS, warmup vs steady,
      and the exact command line that produced it.

Callers
    ``make bench``, ``make bench-all``, ``cli.py bench``, docs/RESULTS.md.

Verification
    The JSON records ``frames`` and ``wall_s``; FPS is recomputed independently from
    those two numbers and must agree within 5% with the windowed FPS in the same file
    (both are written, and the script warns if they disagree).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from retail_intel.config import load_config  # noqa: E402
from retail_intel.logging_setup import setup_logging  # noqa: E402
from retail_intel.models import registry  # noqa: E402
from retail_intel.models.export import model_size_mb  # noqa: E402
from retail_intel.pipeline.pipeline import FramePipeline  # noqa: E402
from retail_intel.pipeline.scheduler import PipelineScheduler  # noqa: E402


def rss_mb() -> float:
    """Peak RSS of this process in MiB (Linux ``ru_maxrss`` is in KiB)."""
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return float(usage.ru_maxrss) / 1024.0


def env_info() -> Dict[str, Any]:
    """Environment fingerprint so a number can be traced to a machine."""
    try:
        import onnxruntime as ort

        ort_version = ort.__version__
        providers = ort.get_available_providers()
    except Exception:  # noqa: BLE001
        ort_version, providers = "missing", []
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "onnxruntime": ort_version,
        "providers": providers,
        "threads_env": {k: v for k, v in os.environ.items() if k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")},
    }
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return info


def bench_detector(model_name: str, cfg, frames: int, source: Optional[str]) -> Dict[str, Any]:
    """Detector-only loop: useful to separate network cost from pipeline cost."""
    import cv2

    from retail_intel.io.image_ops import letterbox_blob

    det = registry.build_detector(model_name, cfg, warmup=True)
    cap = cv2.VideoCapture(source or cfg.video.source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open source {source or cfg.video.source}")
    lat: List[float] = []
    n = 0
    while n < frames:
        ok, img = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, img = cap.read()
            if not ok:
                break
        t0 = time.perf_counter()
        blob, _ = letterbox_blob(img, (det.input_size, det.input_size))
        det.infer(blob)
        lat.append((time.perf_counter() - t0) * 1e3)
        n += 1
    cap.release()
    arr = np.array(lat, dtype=np.float64)
    out = {
        "model": det.info(),
        "frames": n,
        "fps": round(1000.0 / float(arr.mean()), 2) if n else 0.0,
        "latency_p50_ms": round(float(np.percentile(arr, 50)), 3) if n else 0.0,
        "latency_p95_ms": round(float(np.percentile(arr, 95)), 3) if n else 0.0,
        "size_mb": round(model_size_mb(det.spec.weights), 3) if det.spec.weights.endswith(".onnx") and Path(det.spec.weights).exists() else None,
    }
    det.close()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/device_dev.yaml")
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=20, help="frames discarded before timing")
    ap.add_argument("--source", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--cloud-baseline", action="store_true", help="benchmark the large FP32 model instead")
    ap.add_argument("--include-warmup", action="store_true", help="also report warmup-inclusive fps")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    setup_logging(level="WARNING", json_mode=False, log_file=None, force=True)
    import cv2

    print(f"[bench] profile={cfg.project.device_profile} precision={cfg.infer.precision} "
          f"threads={cfg.infer.num_threads} input={cfg.infer.input_size} frames={args.frames}")

    source = args.source or cfg.video.source
    meta: Dict[str, Any] = {
        "profile": cfg.project.device_profile,
        "config": str(Path(args.config).resolve()),
        "command": " ".join([Path(sys.executable).name, "scripts/benchmark_device.py", *sys.argv[1:]]),
        "environment": env_info(),
        "settings": {
            "precision": cfg.infer.precision,
            "input_size": cfg.infer.input_size,
            "num_threads": cfg.infer.num_threads,
            "score_thresh": cfg.infer.score_thresh,
            "source": source,
        },
        "frames_requested": args.frames,
    }

    # --- pipeline: end to end, the number that matters for the acceptance threshold ---
    rss_before = rss_mb()
    pipeline = FramePipeline(cfg)
    scheduler = PipelineScheduler(cfg, pipeline, source=source, max_frames=args.warmup + args.frames)
    results = scheduler.run_blocking(max_frames=args.warmup + args.frames)

    warm = results[: args.warmup]
    steady = results[args.warmup :]
    warm_fps = None
    if warm:
        span = warm[-1].ts - warm[0].ts if len(warm) > 1 else 0.0
        warm_fps = round((len(warm) - 1) / span, 2) if span > 0 else None

    lat = np.array([r.timing["total_ms"] for r in steady], dtype=np.float64)
    wall_s = float(steady[-1].ts - steady[0].ts) if len(steady) > 1 else 0.0
    fps_wall = (len(steady) - 1) / wall_s if wall_s > 0 else 0.0
    fps_latency = 1000.0 / float(lat.mean()) if lat.size else 0.0
    if fps_wall > 0 and abs(fps_wall - fps_latency) / fps_wall > 0.05:
        print(f"[bench] warning: wall fps {fps_wall:.2f} vs 1/mean-latency {fps_latency:.2f} differ by >5%")

    sub = {
        "shelf_infer_p50_ms": round(float(np.percentile([r.timing["shelf_infer_ms"] for r in steady], 50)), 3),
        "queue_infer_p50_ms": round(float(np.percentile([r.timing["queue_infer_ms"] for r in steady], 50)), 3),
        "gap_detect_p50_ms": round(float(np.percentile([r.timing["gap_detect_ms"] for r in steady], 50)), 3),
    }
    meta.update(
        {
            "frames_steady": len(steady),
            "wall_s": round(wall_s, 3),
            "fps": round(fps_wall, 3),
            "fps_from_latency": round(fps_latency, 3),
            "fps_warmup": warm_fps if args.include_warmup else None,
            "latency_p50_ms": round(float(np.percentile(lat, 50)), 3) if lat.size else 0.0,
            "latency_p95_ms": round(float(np.percentile(lat, 95)), 3) if lat.size else 0.0,
            "latency_max_ms": round(float(lat.max()), 3) if lat.size else 0.0,
            "stage_p50_ms": sub,
            "rss_before_mb": round(rss_before, 1),
            "peak_rss_mb": round(rss_mb(), 1),
            "steady_state_frames": len(steady) >= 300,
            "sample_state": steady[-1].to_dict() if steady else None,
            "models": registry.manifest(cfg),
        }
    )
    for task in ("shelf", "queue"):
        w = registry.resolve_weights(task, cfg)
        meta.setdefault("model_files", {})[task] = {
            "path": w,
            "exists": Path(w).exists(),
            "size_mb": round(model_size_mb(w), 3) if Path(w).exists() else None,
        }
    pipeline.close()

    # --- detector-only loop (isolates the network from the pipeline) ---
    try:
        meta["detector_only"] = bench_detector("shelf", cfg, args.frames // 2 or 10, source)
    except Exception as exc:  # noqa: BLE001
        meta["detector_only"] = {"error": str(exc)}

    if args.cloud_baseline:
        # A large FP32 model is accuracy-only; measuring it here documents how far it is
        # from the on-device budget rather than pretending it could be deployed.
        cfg_cloud = cfg
        try:
            cloud = registry.build_detector("cloud", cfg_cloud, backend="onnx", warmup=True)
            meta["cloud_model_size_mb"] = round(model_size_mb(cloud.spec.weights), 3)
            cloud.close()
        except Exception as exc:  # noqa: BLE001
            meta["cloud_model_note"] = f"cloud model not exported yet: {exc}"

    out = Path(args.out) if args.out else Path(cfg.paths.results_dir) / f"metrics_{cfg.project.device_profile}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("frames_steady", "fps", "latency_p50_ms", "latency_p95_ms",
                                           "peak_rss_mb", "stage_p50_ms")}, indent=2))
    print(f"[bench] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
