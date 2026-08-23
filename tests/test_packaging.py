"""Tests for the core/optional dependency boundary."""

from __future__ import annotations

import subprocess
import sys


def test_core_modules_import_without_optional_packages() -> None:
    script = """
import sys

for name in ("fastapi", "uvicorn", "klattwerk_analysis"):
    sys.modules[name] = None

import klattwerk.model
import klattwerk.presets
import klattwerk.spec
import klattwerk.synth
import klattwerk.validate.cli
"""
    subprocess.run([sys.executable, "-c", script], check=True)
