"""retail-intelligence: on-device retail store intelligence (G25, CSE276 CA-1).

Purpose
    Package root. Exposes the version, the project schema version and the two
    task names so that callers never hard-code strings.

Inputs
    none (import side effects are limited to defining constants).

Outputs
    ``__version__``, ``SCHEMA_VERSION``, ``TASKS``.

Callers
    Everything in ``src/retail_intel`` and the test-suite.

Verification
    ``tests/test_pipeline_smoke.py`` asserts ``SCHEMA_VERSION`` equals the
    ``schema_version`` recorded in every emitted FrameResult.
"""

from __future__ import annotations

__version__ = "0.1.0"

# FrameResult JSON schema version. Bump on any breaking field change; the test
# suite freezes it so a live dashboard can never be silently broken by a refactor.
SCHEMA_VERSION = 1

TASKS = ("shelf", "queue")

__all__ = ["__version__", "SCHEMA_VERSION", "TASKS"]
