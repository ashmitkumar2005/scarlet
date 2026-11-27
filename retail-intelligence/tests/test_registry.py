"""Model registry: weight selection per (task, precision), manifest and build errors.

Purpose
    The registry is the only place that decides which artifact file backs which task;
    a wrong pick silently benchmarks the wrong model, so each (task, precision) pair is
    asserted against the literal filename in ``configs/default.yaml``.
Inputs
    The real dev/pi5 configs. No checkpoints are loaded and none are required: the
    failure path is exercised with a path that cannot exist.
Outputs
    Assertions only.
Callers
    ``make test``.
Verification
    This *is* the verification for ``models/registry.py``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from retail_intel.config import Config, ConfigError, load_config
from retail_intel.models.base import DetectorSpec
from retail_intel.models.registry import TASK_NAMES, build_detector, manifest, resolve_weights, task_spec


@pytest.fixture(scope="module")
def pi5_cfg(repo_root: Path) -> Config:
    """The int8 device profile (infer.precision == 'int8')."""
    return load_config(repo_root / "configs" / "device_pi5.yaml", apply_env=False)


def test_task_names_are_frozen():
    """The three served names are exactly what the CLI and dashboard expect."""
    assert TASK_NAMES == ("shelf", "queue", "cloud")


def test_int8_precision_picks_int8_weights(pi5_cfg: Config):
    """precision='int8' -> the .int8.onnx artifact, for both deployed tasks."""
    spec = task_spec("shelf", pi5_cfg, precision="int8")
    assert isinstance(spec, DetectorSpec)
    assert spec.weights.endswith(Path(pi5_cfg.model.shelf.onnx_int8).name)
    assert spec.precision == "int8"
    # The pi5 profile's thread cap and input size flow into the spec.
    assert spec.num_threads == 2
    assert spec.input_size == 640
    assert spec.score_thresh == pytest.approx(0.25)
    assert spec.max_dets == 250
    assert spec.classes == ("product",)
    assert os.path.isabs(spec.weights)

    queue_spec = task_spec("queue", pi5_cfg, precision="int8")
    # The person detector's file name follows the config's model name, which changed when the
    # shipped detector became a COCO-pretrained SSDLite (docs/DECISIONS.md#person-detector).
    # Asserting the *rule* (the config's int8 path, resolved to an absolute path) keeps the
    # test meaningful across that change instead of pinning a file name.
    assert queue_spec.weights.endswith(Path(pi5_cfg.model.queue.onnx_int8).name)
    assert queue_spec.precision == "int8"
    assert queue_spec.classes == ("person",)


def test_fp32_precision_picks_fp32_weights(cfg: Config):
    """precision='fp32' -> the .fp32.onnx artifact, even on the pi5 config."""
    spec = task_spec("shelf", cfg, precision="fp32")
    assert spec.weights.endswith(Path(cfg.model.shelf.onnx_fp32).name)
    assert spec.precision == "fp32"
    assert spec.num_threads == cfg.infer.num_threads
    assert spec.score_thresh == pytest.approx(0.30)
    assert spec.iou_thresh == pytest.approx(0.50)
    assert spec.max_dets == 400
    assert spec.strides == (8, 16, 32)


def test_precision_defaults_to_config(pi5_cfg: Config, cfg: Config):
    """Omitting ``precision`` uses infer.precision from the config, not a constant."""
    assert task_spec("shelf", pi5_cfg).precision == "int8"
    assert task_spec("shelf", pi5_cfg).weights.endswith("tinydet_shelf.int8.onnx")
    assert task_spec("shelf", cfg).precision == "fp32"
    assert task_spec("shelf", cfg).weights.endswith("tinydet_shelf.fp32.onnx")


def test_cloud_is_always_fp32(cfg: Config):
    """The accuracy baseline is FP32 by construction, whatever precision is asked for."""
    for asked in ("int8", "fp32"):
        spec = task_spec("cloud", cfg, precision=asked)
        assert spec.precision == "fp32"
        assert spec.weights.endswith("artifacts/cloud/tinydet_cloud.fp32.onnx")
        assert spec.input_size == 512        # cloud's own input_size wins over infer.*
        assert spec.name == "cloud"          # cloud has no explicit `name` in default.yaml


def test_call_overrides_beat_config(cfg: Config):
    """Explicit arguments beat config values without mutating the config."""
    spec = task_spec("shelf", cfg, num_threads=3, score_thresh=0.9, iou_thresh=0.1, max_dets=7)
    assert (spec.num_threads, spec.max_dets) == (3, 7)
    assert spec.score_thresh == pytest.approx(0.9)
    assert spec.iou_thresh == pytest.approx(0.1)
    assert cfg.infer.score_thresh == pytest.approx(0.30)   # frozen dataclass untouched


def test_unknown_task_raises_value_error(cfg: Config):
    """An unknown task name lists the legal ones instead of guessing."""
    with pytest.raises(ValueError, match="unknown task 'shelfX'"):
        task_spec("shelfX", cfg)
    # config.ModelCfg.task is the same guard one layer down (ConfigError is a ValueError).
    with pytest.raises(ConfigError, match="unknown model task"):
        cfg.model.task("cloudy")


def test_resolve_weights_returns_absolute_path(cfg: Config, repo_root: Path):
    """resolve_weights returns a usable absolute path under the repository root."""
    path = resolve_weights("shelf", cfg)
    assert os.path.isabs(path)
    assert path == str((repo_root / "artifacts/shelf/tinydet_shelf.fp32.onnx").resolve())
    assert resolve_weights("shelf", cfg, "int8").endswith("tinydet_shelf.int8.onnx")
    assert resolve_weights("cloud", cfg, "int8").endswith("tinydet_cloud.fp32.onnx")
    # The helper does not require the file to exist (export may not have run yet).
    assert isinstance(path, str)


def test_manifest_lists_artifacts_per_task(cfg: Config):
    """manifest() reports ckpt/onnx_fp32/onnx_int8 for shelf and queue, and cloud's two."""
    inv = manifest(cfg)
    assert set(inv) == set(TASK_NAMES)
    assert set(inv["shelf"]["files"]) == {"ckpt", "onnx_fp32", "onnx_int8"}
    assert set(inv["queue"]["files"]) == {"ckpt", "onnx_fp32", "onnx_int8"}
    # cloud has no INT8 export, so the key is absent rather than a phantom entry.
    assert set(inv["cloud"]["files"]) == {"ckpt", "onnx_fp32"}
    assert inv["shelf"]["classes"] == ["product"]
    assert inv["shelf"]["width_mult"] == pytest.approx(0.5)
    assert inv["cloud"]["width_mult"] == pytest.approx(1.0)

    entry = inv["shelf"]["files"]["ckpt"]
    assert entry["path"].endswith("artifacts/shelf/tinydet_shelf.pt")
    assert os.path.isabs(entry["path"])
    assert entry["exists"] is Path(entry["path"]).exists()
    if entry["exists"]:
        assert entry["size_mb"] > 0.0
    else:
        assert entry["size_mb"] == 0.0


def test_build_detector_torch_raises_for_missing_checkpoint(cfg: Config, tmp_path: Path):
    """A missing torch checkpoint is a FileNotFoundError naming the path and the fix."""
    missing = tmp_path / "no_such_checkpoint.pt"
    with pytest.raises(FileNotFoundError) as excinfo:
        build_detector("shelf", cfg, backend="torch", weights=str(missing), warmup=False)
    message = str(excinfo.value)
    assert "checkpoint not found" in message
    assert str(missing) in message
    assert "make train-shelf" in message


def test_build_detector_rejects_unknown_backend(cfg: Config):
    """A typo'd backend name fails fast instead of falling through to a default."""
    with pytest.raises(ValueError, match="unknown backend"):
        build_detector("shelf", cfg, backend="tensorrt", warmup=False)