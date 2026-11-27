"""Structured logging with frame-id correlation for retail-intelligence.

Purpose
    Give every subsystem the same logger factory so a single run can be grepped
    by ``frame_id`` / ``track_id`` across capture, inference, storage and the
    WebSocket hub. JSON mode is what ``scripts/run_e2e_demo.sh`` consumes to draw
    the throughput timeline in the walkthrough.

Inputs
    ``LoggingCfg`` from :mod:`retail_intel.config`; per-call ``extra`` fields such
    as ``frame_id``, ``stage``, ``latency_ms``.

Outputs
    Human-readable or JSON-lines log records on stderr and, optionally, appended
    to ``logging.log_file``.

Callers
    ``cli.py`` (setup at start-up), every module via :func:`get_logger`.

Verification
    ``tests/test_logging_setup.py`` asserts that a JSON record carries the
    ``frame_id`` and ``stage`` keys and that repeated ``setup_logging`` calls do
    not duplicate handlers.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

_CONFIGURED = False

# Fields that are already part of the message envelope; everything else the caller
# passes through ``extra=`` shows up under "fields" so JSON stays flat and stable.
_RESERVED = set(
    logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys()
) | {"message", "asctime", "taskName"}


class _JsonFormatter(logging.Formatter):
    """One JSON object per line, with frame correlation fields promoted to top level."""

    def format(self, record: logging.LogRecord) -> str:  # noqa: A003 - logging API
        payload: Dict[str, Any] = {
            "ts": round(record.created, 3),
            "iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key in _RESERVED or key.startswith("_"):
                continue
            try:
                json.dumps(value)
                payload[key] = value
            except TypeError:
                payload[key] = repr(value)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


class _HumanFormatter(logging.Formatter):
    """Compact console format: ``HH:MM:SS LEVEL logger [frame=12 stage=capture] msg``."""

    def format(self, record: logging.LogRecord) -> str:  # noqa: A003
        stamp = time.strftime("%H:%M:%S", time.localtime(record.created))
        context = []
        for key in ("frame_id", "stage", "track_id", "client_id", "latency_ms"):
            if hasattr(record, key):
                context.append(f"{key}={getattr(record, key)}")
        # Every other structured field the caller passed (loss, val_map50, fps, …) is
        # appended too: dropping them was hiding the per-epoch training metrics from the
        # console, which is exactly what an operator watches during a long run.
        for key, value in record.__dict__.items():
            if key in _RESERVED or key.startswith("_") or key in (
                "frame_id", "stage", "track_id", "client_id", "latency_ms"
            ):
                continue
            context.append(f"{key}={value}")
        ctx = f" [{' '.join(context)}]" if context else ""
        base = f"{stamp} {record.levelname:<7} {record.name}{ctx} {record.getMessage()}"
        if record.exc_info:
            base += "\n" + self.formatException(record.exc_info)
        return base


def setup_logging(
    level: str = "INFO",
    json_mode: bool = False,
    log_file: Optional[str] = None,
    force: bool = False,
) -> logging.Logger:
    """Install handlers on the root logger once; returns the ``retail_intel`` logger.

    Idempotent: calling it twice with ``force=False`` reuses the existing handler
    set, which matters because the CLI, the FastAPI app and the benchmark script
    all call it in the same process.
    """
    global _CONFIGURED
    if _CONFIGURED and not force:
        return logging.getLogger("retail_intel")

    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)

    fmt: logging.Formatter = _JsonFormatter() if json_mode else _HumanFormatter()
    stream = logging.StreamHandler(stream=sys.stderr)
    stream.setFormatter(fmt)
    root.addHandler(stream)

    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(_JsonFormatter())
        root.addHandler(file_handler)

    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    # Third-party chatty loggers: keep them at WARNING so our own lines dominate.
    for noisy in ("uvicorn.access", "uvicorn.error", "asyncio", "watchfiles", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True
    logger = logging.getLogger("retail_intel")
    logger.debug("logging initialised", extra={"stage": "setup", "json": json_mode})
    return logger


def safe_extra(fields: Dict[str, Any]) -> Dict[str, Any]:
    """Drop keys that would collide with ``LogRecord`` attributes.

    ``logging`` raises ``KeyError: Attempt to overwrite 'name' in LogRecord`` when an
    ``extra=`` dict contains a reserved attribute — which is exactly what happened when an
    export report (with a "name" field) was logged. Callers pass arbitrary dicts, so the
    filtering belongs here rather than in every call site.
    """
    reserved = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys())
    return {k: v for k, v in fields.items() if k not in reserved and not k.startswith("_")}


def get_logger(name: str) -> logging.Logger:
    """Child logger under the ``retail_intel`` namespace (``get_logger("shelf.gap")``)."""
    if name.startswith("retail_intel"):
        return logging.getLogger(name)
    return logging.getLogger(f"retail_intel.{name}")


def frame_ctx(frame_id: int, stage: str, **extra: Any) -> Dict[str, Any]:
    """Build the ``extra=`` dict for a frame-scoped log call."""
    ctx: Dict[str, Any] = {"frame_id": frame_id, "stage": stage}
    ctx.update(extra)
    return ctx


def reset_logging_for_tests() -> None:
    """Drop handlers and the configured flag so tests can re-init cleanly."""
    global _CONFIGURED
    root = logging.getLogger()
    for handler in list(root.handlers):
        handler.close()
        root.removeHandler(handler)
    _CONFIGURED = False
