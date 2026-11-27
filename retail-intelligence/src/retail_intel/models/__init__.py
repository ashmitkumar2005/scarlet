"""Model subpackage: architecture, losses, backends, export.

Purpose
    Namespace marker. The heavy backends (torch, onnxruntime) are deliberately NOT
    re-exported here: ``import retail_intel.models`` must stay cheap and must not pull
    torch into a serving process. Import ``retail_intel.models.registry`` (specs) or a
    concrete backend module instead.

Inputs
    none.
Outputs
    ``arch``, ``base``, ``loss``, ``postprocess`` are importable as submodules.
Callers
    ``retail_intel.cli``, ``tasks.*``, ``pipeline.*``.
Verification
    ``tests/test_privacy_no_egress.py`` imports the pipeline and server packages and
    asserts ``torch`` never appears in ``sys.modules`` afterwards; that test fails if
    this file starts re-exporting backends.
"""

from __future__ import annotations

__all__ = ["arch", "base", "loss", "postprocess"]
