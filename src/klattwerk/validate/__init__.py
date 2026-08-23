"""Conformance validation harness: compare, suite, sweep, and report generation.

The public names are loaded lazily so importing the command entry point can explain how
to install the optional analyzer instead of failing during package initialization.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "CaseArtifacts",
    "ValidationProfile",
    "compare_analysis",
    "load_profile",
    "profile_sha256",
    "run_case",
    "run_suite",
    "run_sweep",
]

_EXPORTS = {
    "CaseArtifacts": (".runner", "CaseArtifacts"),
    "ValidationProfile": (".profile", "ValidationProfile"),
    "compare_analysis": (".compare", "compare_analysis"),
    "load_profile": (".profile", "load_profile"),
    "profile_sha256": (".profile", "profile_sha256"),
    "run_case": (".runner", "run_case"),
    "run_suite": (".runner", "run_suite"),
    "run_sweep": (".sweep", "run_sweep"),
}


def __getattr__(name: str) -> Any:
    """Load one validation symbol on first access."""
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(name) from exc
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value
