"""Tests for installed runtime resources and the core/optional dependency boundary."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import yaml

from klattwerk.model.constants import SUPPORTED_OVERSAMPLE_FACTORS
from klattwerk.model.render import render_voice
from klattwerk.model.resample import design_decimator
from klattwerk.spec.loader import load_voice_spec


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


def test_installed_wheel_renders_with_frozen_decimators(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    dist = tmp_path / "dist"
    installed = tmp_path / "installed"
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(dist)], cwd=repo, check=True,
    )
    wheel, = dist.glob("*.whl")
    subprocess.run(
        ["uv", "pip", "install", "--no-deps", "--target", str(installed), str(wheel)],
        check=True,
    )
    document = yaml.safe_load(
        (repo / "fixtures/voices/v-close23-tilt-12db-44k1.yaml").read_text(encoding="utf-8")
    )
    document["render"]["duration_s"] = 0.1
    documents = []
    expected = []
    for factor in SUPPORTED_OVERSAMPLE_FACTORS:
        document["render"]["source_oversample_factor"] = factor
        text = json.dumps(document)
        documents.append(text)
        result = render_voice(load_voice_spec(text))
        expected.append([
            design_decimator(factor).sha256,
            hashlib.sha256(result.waveform.astype("<f8").tobytes()).hexdigest(),
        ])
    script = """
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import klattwerk
from klattwerk.model.render import render_voice
from klattwerk.model.resample import design_decimator
from klattwerk.spec.loader import load_voice_spec

assert Path(klattwerk.__file__).is_relative_to(sys.argv[1])
actual = []
for text in json.load(sys.stdin):
    result = render_voice(load_voice_spec(text))
    actual.append([
        design_decimator(result.oversample_factor).sha256,
        hashlib.sha256(result.waveform.astype("<f8").tobytes()).hexdigest(),
    ])
print(json.dumps(actual))
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-c", script, str(installed)],
        input=json.dumps(documents), text=True, capture_output=True, cwd=tmp_path, check=True,
    )
    assert json.loads(completed.stdout) == expected
