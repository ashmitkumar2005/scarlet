"""Subpackage marker.

Purpose
    Namespace package; see the sibling modules for the actual work. Kept empty of
    imports on purpose so that importing one subpackage never drags in the others.
Inputs
    none.
Outputs
    none.
Callers
    every module under this package.
Verification
    ``make test`` imports the whole tree; a stale import here fails the suite.
"""

from __future__ import annotations
