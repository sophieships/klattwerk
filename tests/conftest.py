"""Repository-wide test policy fixtures."""

from __future__ import annotations

import json
import os
import platform

import numpy as np
import pytest
import scipy

_THREAD_PIN_KEYS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
_REFERENCE_ENVIRONMENT = {
    "system": "Darwin",
    "release": "25.5.0",
    "machine": "arm64",
    "macos": "26.5.2",
    "python": "3.14.2",
    "numpy": "2.5.1",
    "scipy": "1.18.0",
    "thread_pins_enforced": True,
}
_OBSERVED_ENVIRONMENT = {
    "system": platform.system(),
    "release": platform.release(),
    "machine": platform.machine(),
    "macos": platform.mac_ver()[0],
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "thread_pins_enforced": all(os.environ.get(key) == "1" for key in _THREAD_PIN_KEYS),
}
_DETERMINISM_MODE = "exact" if _OBSERVED_ENVIRONMENT == _REFERENCE_ENVIRONMENT else "portable"


@pytest.fixture(scope="session")
def reference_build() -> bool:
    """Whether exact hashes are required by reference-platform-v1."""
    return _DETERMINISM_MODE == "exact"


def pytest_terminal_summary(terminalreporter) -> None:
    collect_only = bool(getattr(terminalreporter.config.option, "collectonly", False))
    passed = len(terminalreporter.stats.get("passed", ()))
    failed = len(terminalreporter.stats.get("failed", ()))
    evidence = {
        "mode": _DETERMINISM_MODE,
        "environment": _OBSERVED_ENVIRONMENT,
        "collect_only": collect_only,
        "passed": passed,
        "failed": failed,
    }
    terminalreporter.write_line(f"determinism: {json.dumps(evidence, sort_keys=True)}")
