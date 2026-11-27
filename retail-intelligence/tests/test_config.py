"""Config loading, ``extends`` merging, env overrides and validation tests.

Purpose
    Pin the contract of ``retail_intel.config``: a device overlay only states what it
    changes, an env var can override any leaf, and an illegal config raises
    ``ConfigError`` instead of being silently accepted.
Inputs
    The real ``configs/*.yaml`` files plus tiny throw-away configs written into
    ``tmp_path`` (each one ends up rooted in ``tmp_path`` so nothing is written into
    the repository).
Outputs
    Assertions only.
Callers
    ``make test``.
Verification
    This *is* the verification for ``config.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from retail_intel.config import ConfigError, dump_config, load_config, to_dict


def _write_cfg(tmp_path: Path, name: str, body: dict) -> Path:
    """Write ``body`` as ``tmp_path/configs/<name>`` so ``load_config``'s mkdirs stay in tmp."""
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    path = cfg_dir / name
    path.write_text(yaml.safe_dump(body, sort_keys=True), encoding="utf-8")
    return path


def test_dev_profile_is_fp32_and_inherits_default(repo_root: Path):
    """device_dev.yaml sets fp32/0 threads and still carries every default.yaml section."""
    cfg = load_config(repo_root / "configs" / "device_dev.yaml", apply_env=False)
    assert cfg.project.device_profile == "dev"
    assert cfg.infer.precision == "fp32"
    # 6 = physical cores, not 0 (onnxruntime's auto = logical count, which measured 2-3x
    # slower here: docs/DECISIONS.md#thread-cap). The dev profile's job is to use the whole
    # machine sensibly.
    assert cfg.infer.num_threads == 6
    assert cfg.infer.score_thresh == pytest.approx(0.30)
    assert cfg.infer.max_dets == 400
    # fps_cap is a throughput knob, set to what the pipeline actually delivers on this host
    # (see docs/RESULTS.md); the *structure* is what this test guards, not the number.
    assert cfg.video.fps_cap > 0
    assert cfg.server.state_hz == 4
    # Sections device_dev.yaml never mentions come from default.yaml through `extends`.
    # Values here are structural, not tuning knobs: the training budget (epochs/images)
    # changes with the hardware available and must not break the config contract test.
    assert cfg.shelf.holdout_frac == pytest.approx(0.12)
    assert cfg.shelf.train_size == 512
    assert cfg.queue.smooth_window == 9
    assert cfg.server.port == 8000
    assert cfg.privacy.allow_aggregate_upload is False
    assert cfg.storage.queue_sample_every_s == 2
    # `path()` resolves against the repository root, i.e. the parent of configs/.
    assert cfg.path("artifacts") == (repo_root / "artifacts").resolve()


def test_pi5_profile_overrides_int8_and_two_threads(repo_root: Path):
    """device_pi5.yaml flips int8 + 2 threads and keeps the inherited thresholds."""
    cfg = load_config(repo_root / "configs" / "device_pi5.yaml", apply_env=False)
    assert cfg.project.device_profile == "pi5"
    assert cfg.infer.precision == "int8"
    assert cfg.infer.num_threads == 2
    assert cfg.infer.input_size == 640
    assert cfg.infer.score_thresh == pytest.approx(0.25)   # pi5 relaxes it
    assert cfg.infer.max_dets == 250
    assert cfg.video.fps_cap == 15
    assert cfg.video.ring_size == 4
    assert cfg.server.state_hz == 2
    # Inheritance: values only default.yaml defines (the training budget in
    # default.yaml is deliberately NOT asserted — it is a tuned knob, and pinning it here
    # would turn every budget change into a test failure instead of a config change).
    assert cfg.shelf.holdout_frac == pytest.approx(0.12)
    assert cfg.shelf.gap_min_width_frac == pytest.approx(0.75)
    assert cfg.queue.smooth_window == 9
    assert cfg.model.shelf.onnx_int8 == "artifacts/shelf/tinydet_shelf.int8.onnx"
    assert cfg.logging.level == "INFO"


def test_env_override_changes_leaf(repo_root: Path, monkeypatch: pytest.MonkeyPatch):
    """RETAIL_INTEL__INFER__SCORE_THRESH wins over the YAML value."""
    base = load_config(repo_root / "configs" / "device_dev.yaml", apply_env=False)
    assert base.infer.score_thresh == pytest.approx(0.30)

    monkeypatch.setenv("RETAIL_INTEL__INFER__SCORE_THRESH", "0.42")
    monkeypatch.setenv("RETAIL_INTEL__INFER__NUM_THREADS", "1")
    overridden = load_config(repo_root / "configs" / "device_dev.yaml")
    assert overridden.infer.score_thresh == pytest.approx(0.42)
    assert overridden.infer.num_threads == 1
    # Everything else is untouched by the override.
    assert overridden.infer.precision == "fp32"
    assert overridden.infer.iou_thresh == pytest.approx(0.50)


def test_env_float_for_int_field_is_coerced(repo_root: Path, monkeypatch: pytest.MonkeyPatch):
    """A float-valued env override for an int field is coerced to int.

    This used to be an xfail: ``_replace_cfg`` compared ``isinstance(f.type, str)`` and,
    because ``from __future__ import annotations`` makes every ``f.type`` the *string*
    ``"int"``, the coercion branch never ran. It now compares against the default's type.
    """
    monkeypatch.setenv("RETAIL_INTEL__INFER__NUM_THREADS", "2.5")
    cfg = load_config(repo_root / "configs" / "device_dev.yaml")
    assert isinstance(cfg.infer.num_threads, int)
    assert cfg.infer.num_threads == 2


def test_unknown_key_raises(tmp_path: Path):
    """A typo'd field inside a known section is an error, never a silent no-op."""
    path = _write_cfg(tmp_path, "typo.yaml", {"infer": {"score_treshold": 0.3}})
    with pytest.raises(ConfigError, match=r"unknown keys in `infer`"):
        load_config(path, apply_env=False)


def test_unknown_section_raises(tmp_path: Path):
    """A typo'd section name is an error."""
    path = _write_cfg(tmp_path, "section.yaml", {"inferr": {"input_size": 640}})
    with pytest.raises(ConfigError, match="unknown config sections"):
        load_config(path, apply_env=False)


def test_input_size_must_be_multiple_of_32(tmp_path: Path):
    """The three stride levels (8/16/32) require input_size % 32 == 0."""
    path = _write_cfg(tmp_path, "bad_size.yaml", {"infer": {"input_size": 100}})
    with pytest.raises(ConfigError, match="multiple of 32"):
        load_config(path, apply_env=False)


def test_even_smooth_window_rejected(tmp_path: Path):
    """queue.smooth_window must be odd so the running median is centred."""
    path = _write_cfg(tmp_path, "even_window.yaml", {"queue": {"smooth_window": 8}})
    with pytest.raises(ConfigError, match="smooth_window must be odd"):
        load_config(path, apply_env=False)


def test_upload_without_endpoint_rejected(tmp_path: Path):
    """allow_aggregate_upload=true with no endpoint is the exact config we refuse."""
    path = _write_cfg(tmp_path, "upload.yaml", {"privacy": {"allow_aggregate_upload": True}})
    with pytest.raises(ConfigError, match="requires privacy.upload_endpoint"):
        load_config(path, apply_env=False)

    # The same flag with an endpoint is legal (private-by-default, not never-upload).
    ok = _write_cfg(
        tmp_path,
        "upload_ok.yaml",
        {"privacy": {"allow_aggregate_upload": True, "upload_endpoint": "https://example.invalid/agg"}},
    )
    cfg = load_config(ok, apply_env=False)
    assert cfg.privacy.upload_endpoint == "https://example.invalid/agg"


def test_to_dict_and_dump_config_roundtrip(repo_root: Path):
    """to_dict drops only source_path; dump_config re-reads back to the same dict."""
    cfg = load_config(repo_root / "configs" / "device_dev.yaml", apply_env=False)
    d = to_dict(cfg)
    assert "source_path" not in d
    assert set(d) == {
        "project", "paths", "logging", "video", "model", "infer", "shelf",
        "queue", "forecast", "privacy", "storage", "server",
    }
    assert d["infer"]["precision"] == "fp32"
    assert d["model"]["shelf"]["classes"] == ["product"]

    text = dump_config(cfg)
    assert isinstance(text, str)
    assert yaml.safe_load(text) == d
    # Sorted keys: `forecast` is alphabetically first among the sections.
    assert text.startswith("forecast:")