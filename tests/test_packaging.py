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


def test_render_api_imports_and_renders_with_numpy_only() -> None:
    """The render entry point never touches SciPy, SoundFile or the CLI/config stack."""
    script = """
import sys

# A None entry makes any import of that module raise ImportError.
for name in ("scipy", "soundfile", "jsonschema", "yaml", "typer", "rich", "fastapi"):
    sys.modules[name] = None

import klattwerk

config = klattwerk.SynthConfig()
track = klattwerk.vowel_track(klattwerk.PROFILES["fem"], "a", 0.1, ramp=0.04)
wav = klattwerk.render_wav_bytes(klattwerk.synthesize(track, config, seed=0), config.sample_rate)
assert wav[:4] == b"RIFF" and len(wav) == 44 + 2 * 4410, len(wav)
try:
    klattwerk.hnr
except ImportError:
    pass
else:
    raise AssertionError("analysis helper loaded without SciPy")
"""
    subprocess.run([sys.executable, "-c", script], check=True)
