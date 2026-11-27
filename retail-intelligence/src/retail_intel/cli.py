"""Command-line interface: train | eval | export | bench | serve | demo | data | config.

Purpose
    One entry point for every operation a grader or an operator performs. Each
    subcommand loads the config, sets up logging, calls into the library and prints a
    compact machine-readable summary (so the numbers in RESULTS.md can be regenerated
    and diffed).

Inputs
    ``--config configs/device_*.yaml`` (default ``configs/device_dev.yaml``) and
    subcommand flags. Everything else comes from the config file.

Outputs
    stdout summaries, JSON files under ``results/``, checkpoints under ``artifacts/``,
    and (for ``serve``/``demo``) an HTTP server on ``server.host:server.port``.

Callers
    ``make`` targets, ``scripts/run_e2e_demo.sh``, ``python -m retail_intel.cli``.

Verification
    ``tests/test_cli.py`` invokes ``--help`` for every subcommand, runs ``config``, and
    runs ``demo --frames 3 --no-browser`` against the sample clip end to end.

Subcommands
    data    download/verify public datasets (delegates to scripts/download_data.py)
    prep    parquet -> COCO, gap labels, queue clips (delegates to the prep scripts)
    train   train the shelf or queue detector
    export  torch -> ONNX (FP32) and optionally INT8
    eval    product/gap mAP, or queue MAE/RMSE
    bench   throughput/latency/RSS on the current device profile
    serve   live dashboard on a video file, camera or RTSP stream
    demo    one command: run the pipeline offline, write results, open the dashboard
    config  print the resolved config as YAML
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _repo_path(*parts: str) -> Path:
    """Resolve a path relative to the repository root (works from anywhere)."""
    return REPO_ROOT.joinpath(*parts)


def _load(args) -> Any:
    """Load the config from ``--config``; ``.venv`` python is the caller's job."""
    from .config import load_config
    from .logging_setup import setup_logging

    cfg = load_config(args.config)
    if args.verbose:
        cfg = load_config(args.config)  # re-read so --verbose can raise the level below
    setup_logging(
        level="DEBUG" if args.verbose else cfg.logging.level,
        json_mode=cfg.logging.json,
        log_file=cfg.logging.log_file,
        force=True,
    )
    return cfg


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))


# --------------------------------------------------------------------------- #
# Subcommands
# --------------------------------------------------------------------------- #


def cmd_config(args) -> int:
    """Print the fully resolved configuration (after ``extends`` and env overrides)."""
    from .config import dump_config

    cfg = _load(args)
    if args.print_config:
        print(dump_config(cfg))
        return 0
    _print(
        {
            "profile": cfg.project.device_profile,
            "precision": cfg.infer.precision,
            "input_size": cfg.infer.input_size,
            "threads": cfg.infer.num_threads,
            "source": cfg.video.source,
            "shelf_model": cfg.model.shelf.name,
            "queue_model": cfg.model.queue.name,
            "config_path": str(Path(args.config).resolve()),
        }
    )
    return 0


def cmd_data(args) -> int:
    """Download + checksum the public datasets (thin wrapper over the script)."""
    cmd = [sys.executable, str(_repo_path("scripts", "download_data.py"))]
    if args.verify:
        cmd.append("--verify")
    elif args.dataset:
        for d in args.dataset:
            cmd += ["--dataset", d]
    else:
        cmd.append("--all")
    cmd += ["--workers", str(args.workers)]
    return subprocess.call(cmd, cwd=str(REPO_ROOT))


def cmd_prep(args) -> int:
    """Run the processing scripts (parquet->COCO, gap labels, queue clips)."""
    steps: List[str] = []
    if args.which in ("all", "skus"):
        steps.append("prep_skus.py")
    if args.which in ("all", "gap"):
        steps.append("make_gap_labels.py")
    if args.which in ("all", "queue"):
        steps.append("make_queue_labels.py")
    if args.which in ("all", "sample"):
        steps.append("make_sample_clip.py")
    rc = 0
    for step in steps:
        print(f"== {step}", flush=True)
        rc |= subprocess.call([sys.executable, str(_repo_path("scripts", step)), "--config", args.config],
                              cwd=str(REPO_ROOT))
    return rc


def cmd_train(args) -> int:
    """Train the shelf product detector or the queue person detector."""
    cfg = _load(args)
    if args.task == "shelf":
        from .tasks.shelf.shelf_model import train_shelf

        result = train_shelf(cfg, epochs=args.epochs, max_images=args.max_images, smoke=args.smoke)
    elif args.task == "queue":
        from .tasks.queue.queue_model import train_queue

        result = train_queue(cfg, epochs=args.epochs, max_images=args.max_images, smoke=args.smoke)
    else:
        raise SystemExit(f"unknown task {args.task!r}")
    _print(result)
    return 0


def cmd_export(args) -> int:
    """Export the checkpoint to ONNX and (by default) quantize to INT8."""
    cfg = _load(args)
    from .models.detector_torch import load_checkpoint
    from .models.export import export_and_quantize
    from .tasks.shelf.sku110k_dataset import Sku110kDataset
    from .tasks.queue.crowd_dataset import PersonFramesDataset, load_person_index

    spec = cfg.model.task(args.task)
    family = getattr(spec, "family", "tinydet")
    ckpt = cfg.path(spec.ckpt)
    if family.startswith("ssd"):
        # A pretrained torchvision family has no checkpoint of ours to load: the weights come
        # from torchvision's published COCO release, and the calibration images still come
        # from our training split (never the test split) so nothing leaks.
        model = None
        out_dir = str(cfg.path(spec.onnx_fp32).parent)
    else:
        if not ckpt.exists():
            raise SystemExit(f"checkpoint missing: {ckpt} (run `make train-{args.task}` first)")
        model, meta = load_checkpoint(str(ckpt))
        out_dir = str(ckpt.parent)

    # Calibration images come from the *training* split: calibrating on the test split
    # would let test statistics leak into the deployed model's activation ranges.
    import cv2

    calib_images = []
    n_calib = int(args.calibration)
    if family.startswith("ssd"):
        index = cfg.path(cfg.paths.processed_dir) / "mot17" / "det_train.json"
        paths = [Path(p) for p, _ in load_person_index(index)[:n_calib]]
    elif args.task == "shelf":
        gap_train = cfg.path(cfg.paths.processed_dir) / "sku110k_gap" / "train" / "annotations_train.json"
        ds = Sku110kDataset(str(gap_train), input_size=cfg.infer.input_size, augment=False,
                            max_images=n_calib, seed=cfg.project.seed)
        paths = [Path(ds.images_dir) / str(ds.images[i]["file_name"]) for i in range(min(len(ds), n_calib))]
    for path in paths:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is not None:
            calib_images.append(img)
    if not calib_images:
        raise SystemExit("no calibration images found; run `make data-gap` / `make data-queue` first")

    report = export_and_quantize(
        task=args.task,
        ckpt_path=str(ckpt),
        out_dir=out_dir,
        input_size=cfg.infer.input_size,
        calibration_images=calib_images,
        calibration_limit=int(args.calibration),
        opset=int(args.opset),
        quantize=not args.no_quantize,
        quant_format=args.quant_format,
        calibrate_method=args.calibrate_method,
        verify=not args.no_verify,
        torch_model=model,
        fp32_name=Path(spec.onnx_fp32).name,
        int8_name=Path(spec.onnx_int8).name,
        family=family,
    )
    _print(report.as_dict())
    return 0


def cmd_eval(args) -> int:
    """Evaluate the shelf task (product + gap mAP) or the queue task (MAE/RMSE)."""
    cfg = _load(args)
    out: Dict[str, Any] = {}
    if args.task == "shelf":
        from .tasks.shelf.shelf_model import evaluate_shelf

        out = evaluate_shelf(cfg, split=args.split, limit=args.limit, precision=args.precision,
                             weights=args.weights, backend=args.backend)
    elif args.task == "queue":
        from .tasks.queue.queue_model import evaluate_queue

        out = evaluate_queue(cfg, limit=args.limit, precision=args.precision, clip_limit=args.clip_limit)
    else:
        from .tasks.forecast.stockout import run_forecast_eval

        out = run_forecast_eval(cfg.forecast)
    results_dir = cfg.path(cfg.paths.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"eval_{args.task}_{args.precision or cfg.infer.precision}.json"
    out_path.write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
    out["written_to"] = str(out_path)
    _print(out)
    return 0


def cmd_bench(args) -> int:
    """Measure throughput, latency, RSS and model size on the current profile."""
    cfg = _load(args)
    cmd = [
        sys.executable,
        str(_repo_path("scripts", "benchmark_device.py")),
        "--config", args.config,
        "--frames", str(args.frames),
        "--out", args.out or str(cfg.path(cfg.paths.results_dir) / f"metrics_{cfg.project.device_profile}.json"),
    ]
    if args.cloud_baseline:
        cmd.append("--cloud-baseline")
    if args.include_warmup:
        cmd.append("--include-warmup")
    return subprocess.call(cmd, cwd=str(REPO_ROOT))


def cmd_serve(args) -> int:
    """Serve the dashboard (blocking)."""
    cfg = _load(args)
    import uvicorn

    from .server.app import create_app

    app = create_app(cfg, source=args.source, max_frames=args.frames, auto_start=True)
    print(f"dashboard: http://{cfg.server.host}:{cfg.server.port}  (source: {args.source or cfg.video.source})")
    uvicorn.run(app, host=cfg.server.host, port=cfg.server.port, log_level="warning")
    return 0


def cmd_demo(args) -> int:
    """Offline end-to-end demo: run N frames, save the first FrameResult, serve.

    Also proves the "single command, no internet" requirement: the only file it reads is
    the bundled sample clip and the local artifacts.
    """
    cfg = _load(args)
    results_dir = cfg.path(cfg.paths.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    from .models import registry
    from .pipeline.pipeline import FramePipeline
    from .pipeline.scheduler import PipelineScheduler

    pipeline = FramePipeline(cfg)
    scheduler = PipelineScheduler(cfg, pipeline, source=args.source, max_frames=args.frames)
    results: List[Any] = []
    t0 = time.time()
    scheduler.run_blocking(max_frames=args.frames)
    snap = scheduler.metrics.snapshot()
    sample = scheduler.last_result
    if sample is not None:
        (results_dir / "sample_frame.json").write_text(sample.to_json(compact=False) + "\n", encoding="utf-8")
    summary = {
        "source": args.source or cfg.video.source,
        "frames": snap["frames"],
        "fps": snap["fps"],
        "latency_p50_ms": snap["latency_p50_ms"],
        "latency_p95_ms": snap["latency_p95_ms"],
        "precision": cfg.infer.precision,
        "threads": cfg.infer.num_threads,
        "gap_count": sample.shelf.gap_count if sample else None,
        "queue_count": sample.queue.count if sample else None,
        "wait_min": sample.queue.wait_min if sample else None,
        "wall_s": round(time.time() - t0, 2),
        "config": str(Path(args.config).resolve()),
        "models": registry.manifest(cfg),
    }
    (results_dir / "demo_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    _print(summary)
    pipeline.close()
    if args.serve:
        return cmd_serve(args)
    return 0


# --------------------------------------------------------------------------- #
# Argument parser
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    """Build the full CLI parser (kept in one function so ``--help`` is complete).

    ``--config``/``--verbose`` are accepted both before and after the subcommand, because
    both orders appear in the Makefile, the docs and muscle memory. The trick is
    ``default=argparse.SUPPRESS`` on the per-subcommand copy: a value supplied *before*
    the subcommand is then left untouched instead of being reset by the subparser default.
    """
    ap = argparse.ArgumentParser(prog="retail-intel", description="G25 on-device retail intelligence")
    ap.add_argument("--config", default="configs/device_dev.yaml", help="config yaml (device profile)")
    ap.add_argument("--verbose", action="store_true", help="DEBUG logging")
    sub = ap.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=argparse.SUPPRESS, help="config yaml (device profile)")
    common.add_argument("--verbose", action="store_true", default=argparse.SUPPRESS, help="DEBUG logging")

    p = sub.add_parser("config", parents=[common], help="print the resolved configuration")
    p.add_argument("--print", dest="print_config", action="store_true", help="dump full YAML")
    p.set_defaults(func=cmd_config)

    p = sub.add_parser("data", parents=[common], help="download + verify the public datasets")
    p.add_argument("--dataset", action="append", choices=["sku110k", "mot17", "mot20"])
    p.add_argument("--verify", action="store_true")
    p.add_argument("--workers", type=int, default=12)
    p.set_defaults(func=cmd_data)

    p = sub.add_parser("prep", parents=[common], help="build processed splits (coco, gap labels, queue clips)")
    p.add_argument("--which", default="all", choices=["all", "skus", "gap", "queue", "sample"])
    p.set_defaults(func=cmd_prep)

    p = sub.add_parser("train", parents=[common], help="train a detector")
    p.add_argument("--task", required=True, choices=["shelf", "queue"])
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--max-images", dest="max_images", type=int, default=None)
    p.add_argument("--smoke", action="store_true", help="1 epoch, 8 images (wiring check)")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("export", parents=[common], help="torch -> ONNX (+ INT8)")
    p.add_argument("--task", required=True, choices=["shelf", "queue"])
    p.add_argument("--calibration", type=int, default=128)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--no-quantize", action="store_true")
    p.add_argument("--no-verify", action="store_true")
    p.add_argument("--quant-format", default="QDQ", choices=["QDQ", "QOperator"])
    p.add_argument("--calibrate-method", default="Entropy", choices=["Entropy", "MinMax", "Percentile"])
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("eval", parents=[common], help="evaluate a task")
    p.add_argument("--task", required=True, choices=["shelf", "queue", "forecast"])
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=None, help="images/frames to cap at (debug)")
    p.add_argument("--clip-limit", dest="clip_limit", type=int, default=None)
    p.add_argument("--precision", default=None, choices=["fp32", "int8"])
    p.add_argument("--weights", default=None,
                   help="evaluate a specific ONNX file (e.g. the cloud-baseline export)")
    p.add_argument("--backend", default="auto", choices=["auto", "onnx", "torch"])
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("bench", parents=[common], help="throughput/latency/RSS measurement")
    p.add_argument("--frames", type=int, default=300)
    p.add_argument("--out", default=None)
    p.add_argument("--cloud-baseline", action="store_true")
    p.add_argument("--include-warmup", action="store_true")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("serve", parents=[common], help="serve the dashboard")
    p.add_argument("--source", default=None, help="video file, camera index or rtsp url")
    p.add_argument("--frames", type=int, default=None)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("demo", parents=[common], help="offline end-to-end demo (pipeline + dashboard)")
    p.add_argument("--source", default=None)
    p.add_argument("--frames", type=int, default=60)
    p.add_argument("--serve", action="store_true", help="also start the dashboard after the run")
    p.set_defaults(func=cmd_demo)

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parse and dispatch; returns a process exit code."""
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())