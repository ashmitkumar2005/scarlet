"""Structured logging: JSON fields, handler idempotency and reset behaviour.

Purpose
    The dashboard timeline and every grep-by-frame_id workflow depend on two things
    holding: one handler set no matter how many components boot, and JSON lines that
    carry ``frame_id`` / ``stage`` at the top level.
Inputs
    ``setup_logging`` / ``reset_logging_for_tests`` and a temporary log file in
    ``tmp_path``; no stdio assertions (pytest already captures it).
Outputs
    Assertions only.
Callers
    ``make test``.
Verification
    This *is* the verification for ``logging_setup.py``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from retail_intel.logging_setup import (
    frame_ctx,
    get_logger,
    reset_logging_for_tests,
    setup_logging,
)


@pytest.fixture(autouse=True)
def _clean_root_logger():
    """Start and end each test with no root handlers and _CONFIGURED cleared."""
    reset_logging_for_tests()
    yield
    reset_logging_for_tests()


def test_setup_logging_twice_keeps_one_handler():
    """Second call with force=False is a no-op: the root handler set does not grow."""
    setup_logging(level="INFO")
    first = len(logging.getLogger().handlers)
    assert first == 1

    setup_logging(level="DEBUG")
    assert len(logging.getLogger().handlers) == first
    # ...and the level set by the first call is not re-applied (early return).
    assert logging.getLogger().level == logging.INFO


def test_force_replaces_handlers_and_adds_file_handler(tmp_path: Path):
    """force=True rebuilds the handler set; a log_file adds exactly one file handler."""
    setup_logging(level="INFO")
    log_path = tmp_path / "logs" / "run.log"
    setup_logging(level="INFO", log_file=str(log_path), force=True)
    handlers = logging.getLogger().handlers
    assert len(handlers) == 2
    assert sum(isinstance(h, logging.FileHandler) for h in handlers) == 1
    assert log_path.exists()


def test_json_record_carries_frame_id_and_stage(tmp_path: Path):
    """A JSON-mode record carries the caller's extra fields at the top level."""
    log_path = tmp_path / "run.jsonl"
    setup_logging(level="INFO", json_mode=True, log_file=str(log_path), force=True)

    get_logger("pipeline.capture").info(
        "frame processed", extra=frame_ctx(12, "infer", latency_ms=41.5)
    )
    logging.getLogger().handlers[-1].flush()

    payloads = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
    target = [p for p in payloads if p["msg"] == "frame processed"]
    assert len(target) == 1
    record = target[0]
    assert record["frame_id"] == 12
    assert record["stage"] == "infer"
    assert record["latency_ms"] == pytest.approx(41.5)
    assert record["logger"] == "retail_intel.pipeline.capture"
    assert record["level"] == "INFO"
    # The envelope keys are present so a consumer never has to guess.
    assert {"ts", "iso", "level", "logger", "msg"} <= set(record)


def test_extra_fields_reach_the_record():
    """Non-JSON mode keeps the correlation fields as record attributes."""
    setup_logging(level="INFO", json_mode=False, force=True)
    rec = get_logger("pipeline").makeRecord(
        "retail_intel.pipeline", logging.INFO, __file__, 1, "hello", (), None,
        extra=frame_ctx(7, "track"),
    )
    line = logging.Formatter("%(name)s %(message)s").format(rec)
    assert line == "retail_intel.pipeline hello"
    assert rec.frame_id == 7 and rec.stage == "track"


def test_get_logger_child_naming():
    """get_logger prefixes the retail_intel namespace exactly once."""
    assert get_logger("shelf.gap").name == "retail_intel.shelf.gap"
    assert get_logger("shelf.gap").parent.name == "retail_intel"
    assert get_logger("retail_intel.server.app").name == "retail_intel.server.app"
    assert get_logger("retail_intel").name == "retail_intel"
    # Same dotted name -> same logger object (loggers are process-wide singletons).
    assert get_logger("queue") is get_logger("queue")


def test_reset_clears_handlers_and_configured_flag():
    """After reset, handlers are gone and a fresh setup_logging installs one again."""
    setup_logging(level="INFO")
    assert len(logging.getLogger().handlers) == 1
    reset_logging_for_tests()
    root = logging.getLogger()
    assert root.handlers == []
    # If _CONFIGURED had survived the reset, this call would return early and leave
    # the root logger handler-less; one handler proves the flag was cleared.
    setup_logging(level="WARNING")
    assert len(root.handlers) == 1
    assert root.level == logging.WARNING


def test_frame_ctx_merges_extras():
    """frame_ctx is the documented builder for the extra= dict."""
    ctx = frame_ctx(3, "capture", track_id=5, client_id="abc")
    assert ctx == {"frame_id": 3, "stage": "capture", "track_id": 5, "client_id": "abc"}