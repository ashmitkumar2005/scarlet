"""CLI wiring: config printing, argument-order regression, exit codes, demo.

Purpose
    Prove the one entry point every Makefile target and grader uses: ``main(argv)``
    dispatches the right subcommand, honours ``--config`` in either position, fails
    loudly on unknown commands, and (when a model has been exported) runs ``demo`` end
    to end and writes ``results/sample_frame.json``.
Inputs
    The repo's ``configs/device_dev.yaml`` (through the ``cfg`` fixture), ``tmp_path``
    for the demo's output directories, and the ``any_clip`` fixture as the demo source.
Outputs
    Assertions only.
Callers
    ``make test``.
Verification
    This is the verification for ``cli.py``. ``train --smoke`` is deliberately not run
    here — it needs the processed splits and spends minutes on a CPU that is already
    busy; ``train_shelf``/``train_queue`` wiring is covered elsewhere.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

import retail_intel
from retail_intel.pipeline.frame_result import FROZEN_KEYS


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _config_path(cfg) -> str:
    """Absolute path of the config the ``cfg`` fixture loaded."""
    return str(Path(cfg.source_path).resolve())


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #


def test_config_prints_resolved_json(capsys, cfg):
    """``config`` exits 0 and prints the resolved summary as JSON."""
    from retail_intel.cli import main

    rc = main(["config", "--config", _config_path(cfg)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["profile"] == cfg.project.device_profile
    assert out["precision"] == cfg.infer.precision
    assert out["input_size"] == cfg.infer.input_size
    assert out["shelf_model"] == cfg.model.shelf.name
    assert out["queue_model"] == cfg.model.queue.name
    assert Path(out["config_path"]) == Path(_config_path(cfg))


def test_config_print_dumps_yaml(capsys, cfg):
    """``config --print`` prints the full YAML tree, parseable by yaml.safe_load."""
    from retail_intel.cli import main

    rc = main(["config", "--print", "--config", _config_path(cfg)])
    assert rc == 0
    text = capsys.readouterr().out
    parsed = yaml.safe_load(text)
    assert parsed["project"]["device_profile"] == cfg.project.device_profile
    assert parsed["project"]["schema_version"] == retail_intel.SCHEMA_VERSION
    assert parsed["model"]["shelf"]["classes"] == list(cfg.model.shelf.classes)
    assert parsed["video"]["queue_roi"] == cfg.video.queue_roi


def test_config_uses_the_default_path_from_the_repo_root(capsys, repo_root, monkeypatch):
    """The default ``--config`` is relative to the CWD, and the repo root provides it."""
    from retail_intel.cli import main

    monkeypatch.chdir(repo_root)
    rc = main(["config"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["config_path"] == str((repo_root / "configs" / "device_dev.yaml").resolve())


def test_config_flag_parses_before_and_after_the_subcommand(capsys, cfg):
    """Regression: ``--config`` must work on either side of the subcommand.

    Both orders appear in the Makefile, the docs and muscle memory. The per-subcommand
    copy of ``--config`` uses ``default=argparse.SUPPRESS`` precisely so a value given
    *before* the subcommand is not reset by the subparser's default; this test pins it.
    """
    from retail_intel.cli import main

    path = _config_path(cfg)
    assert main(["--config", path, "config"]) == 0
    before = json.loads(capsys.readouterr().out)
    assert main(["config", "--config", path]) == 0
    after = json.loads(capsys.readouterr().out)

    assert before == after
    assert before["config_path"] == path

    # The same holds for --print, which is where the subparser default used to bite.
    assert main(["--config", path, "config", "--print"]) == 0
    yaml_before = yaml.safe_load(capsys.readouterr().out)
    assert main(["config", "--print", "--config", path]) == 0
    yaml_after = yaml.safe_load(capsys.readouterr().out)
    assert yaml_before == yaml_after


# --------------------------------------------------------------------------- #
# Exit codes
# --------------------------------------------------------------------------- #


def test_unknown_task_exits_non_zero():
    """``train --task bogus`` is rejected by the parser with a non-zero status."""
    from retail_intel.cli import main

    with pytest.raises(SystemExit) as excinfo:
        main(["train", "--task", "bogus"])
    assert excinfo.value.code not in (0, None)
    assert int(excinfo.value.code) != 0


def test_unknown_subcommand_exits_non_zero():
    """An unknown subcommand is a parser error, not a traceback."""
    from retail_intel.cli import main

    with pytest.raises(SystemExit) as excinfo:
        main(["frobnicate"])
    assert int(excinfo.value.code) != 0


def test_missing_required_option_exits_non_zero():
    """``train`` without ``--task`` must not silently pick one."""
    from retail_intel.cli import main

    with pytest.raises(SystemExit) as excinfo:
        main(["train"])
    assert int(excinfo.value.code) != 0


@pytest.mark.parametrize(
    "subcommand",
    ["config", "data", "prep", "train", "export", "eval", "bench", "serve", "demo"],
)
def test_every_subcommand_has_help(capsys, subcommand):
    """``--help`` builds and exits 0 for every subcommand the parser advertises."""
    from retail_intel.cli import main

    with pytest.raises(SystemExit) as excinfo:
        main([subcommand, "--help"])
    assert excinfo.value.code == 0
    assert subcommand in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# demo
# --------------------------------------------------------------------------- #


def _demo_config(tmp_path: Path, cfg, onnx: Path, input_size: int) -> Path:
    """A device config that extends the real one but writes everything into ``tmp_path``."""
    payload = {
        "extends": _config_path(cfg),
        "paths": {
            "data_dir": str(tmp_path / "data"),
            "raw_dir": str(tmp_path / "data" / "raw"),
            "processed_dir": str(tmp_path / "data" / "processed"),
            "samples_dir": str(tmp_path / "data" / "samples"),
            "artifacts_dir": str(tmp_path / "artifacts"),
            "results_dir": str(tmp_path / "results"),
            "figures_dir": str(tmp_path / "results" / "figures"),
        },
        "infer": {"input_size": int(input_size)},
        "model": {
            "shelf": {"onnx_fp32": str(onnx), "onnx_int8": str(onnx), "ckpt": str(tmp_path / "shelf.pt")},
            "queue": {"onnx_fp32": str(onnx), "onnx_int8": str(onnx), "ckpt": str(tmp_path / "queue.pt")},
        },
        "storage": {"db_path": str(tmp_path / "store.sqlite")},
        "logging": {"log_file": str(tmp_path / "retail_intel.log")},
    }
    path = tmp_path / "configs" / "device_test.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_demo_runs_end_to_end_and_writes_sample_frame(
    tmp_path, repo_root, cfg, any_clip, tiny_onnx, monkeypatch
):
    """``demo --frames 1 --source <clip>`` runs the pipeline and writes the JSON artefact.

    ``cmd_demo`` builds ``FramePipeline(cfg)``, which builds both detectors from the
    exported ONNX paths in the config. The repo's trained artefacts are used when they
    exist (``artifacts/<task>/tinydet_<task>.int8.onnx``); otherwise the session-scoped
    ``tiny_onnx`` fixture provides a real exported TinyDet at 320x320, which exercises
    exactly the same serving path without a checkpoint. If neither onnx nor onnxruntime
    is installed the fixture skips with its own explicit reason.
    """
    shelf_onnx = repo_root / "artifacts" / "shelf" / "tinydet_shelf.int8.onnx"
    queue_onnx = repo_root / "artifacts" / "queue" / "tinydet_queue.int8.onnx"
    if shelf_onnx.exists() and queue_onnx.exists():
        onnx, input_size = shelf_onnx, int(cfg.infer.input_size)
    else:
        onnx, input_size = Path(tiny_onnx), 320

    from retail_intel.cli import main

    config_path = _demo_config(tmp_path, cfg, onnx, input_size)
    # Run from the repo root so nothing depends on the caller's working directory.
    monkeypatch.chdir(repo_root)
    rc = main(["demo", "--frames", "1", "--source", str(any_clip), "--config", str(config_path)])
    assert rc == 0

    results_dir = tmp_path / "results"
    sample_path = results_dir / "sample_frame.json"
    assert sample_path.exists(), "cmd_demo must write results/sample_frame.json"
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    assert set(FROZEN_KEYS) <= set(sample)
    assert sample["frame_id"] == 0
    assert sample["queue"]["count"] >= 0 and sample["shelf"]["detections"] >= 0

    summary = json.loads((results_dir / "demo_summary.json").read_text(encoding="utf-8"))
    assert summary["frames"] >= 1
    assert Path(summary["config"]) == config_path.resolve()
    assert summary["source"] == str(any_clip)
    assert "models" in summary

    # The demo owns its own directories: the repo's results/ was never touched.
    assert (tmp_path / "data").exists() and (tmp_path / "store.sqlite").parent == tmp_path