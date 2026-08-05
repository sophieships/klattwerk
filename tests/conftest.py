"""Repository-wide test policy fixtures."""

from __future__ import annotations

import platform
import sys

import numpy as np
import pytest
import scipy


@pytest.fixture(scope="session")
def reference_build() -> bool:
    """Whether exact hashes are required by reference-platform-v1."""
    return (
        platform.system() == "Darwin"
        and platform.machine() == "arm64"
        and platform.mac_ver()[0] == "26.5.2"
        and sys.version_info[:3] == (3, 14, 2)
        and np.__version__ == "2.5.1"
        and scipy.__version__ == "1.18.0"
    )
