"""CLI tests: drive every command through the real engine with CliRunner.

Render commands run at short durations (0.2-0.3 s) for speed and every WAV
is verified by reading it back with soundfile. ``demo`` runs once at its
fixed suite durations (~23 s of audio; synthesis is much faster than
realtime), and ``validate`` runs the real analysis-by-synthesis grid.
"""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from click import unstyle
from click.testing import Result
from typer.testing import CliRunner

from klattwerk.cli import app
from klattwerk.presets import PROFILES, VOWEL_IPA, vowel_track

runner = CliRunner()
SR = 44100

DEMO_FILES = (
    "morph_masc_to_fem_a.wav",
    "morph_masc_to_androgynous_a.wav",
    "morph_creaky_to_breathy_e.wav",
    "glide_iau_masc.wav",
    "glide_uoaei_fem.wav",
    "masc_a.wav",
    "masc_i.wav",
    "masc_u.wav",
    "fem_a.wav",
    "fem_i.wav",
    "fem_u.wav",
    "breathy_fem_a.wav",
    "creaky_masc_a.wav",
    "androgynous_a.wav",
)


def output_text(result: Result) -> str:
    """stdout plus stderr (stderr capture varies across click versions)."""
    text = result.output
    with contextlib.suppress(AttributeError, ValueError):
        text += result.stderr
    if result.exception is not None:
        text += repr(result.exception)
    return text


def assert_wav(path: Path, min_seconds: float) -> None:
    """The file exists, is mono 44.1 kHz, long enough, and audibly non-silent."""
    assert path.exists(), f"missing {path}"
    data, sr = sf.read(str(path))
    assert sr == SR
    assert data.ndim == 1
    assert len(data) >= int(min_seconds * sr)
    assert float(np.max(np.abs(data))) > 0.05


# --------------------------------------------------------------------------- #
# Render commands
# --------------------------------------------------------------------------- #


def test_vowel_renders_wav(tmp_path: Path):
    out = tmp_path / "fem_a.wav"
    result = runner.invoke(
        app, ["vowel", "a", "--voice", "fem", "--duration", "0.25", "--seed", "1", "-o", str(out)]
    )
    assert result.exit_code == 0, output_text(result)
    assert_wav(out, 0.2)
    assert "fem_a.wav" in result.output


def test_vowel_derives_output_name(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["vowel", "a", "--duration", "0.2"])
    assert result.exit_code == 0, output_text(result)
    assert_wav(tmp_path / "masc_a.wav", 0.15)


def test_glide_renders_wav(tmp_path: Path):
    out = tmp_path / "glide.wav"
    result = runner.invoke(
        app, ["glide", "i", "a", "u", "--voice", "fem", "--duration", "0.3", "-o", str(out)]
    )
    assert result.exit_code == 0, output_text(result)
    assert_wav(out, 0.25)


def test_morph_renders_wav(tmp_path: Path):
    out = tmp_path / "morph.wav"
    result = runner.invoke(
        app, ["morph", "masc", "fem", "--vowel", "i", "--duration", "0.3", "-o", str(out)]
    )
    assert result.exit_code == 0, output_text(result)
    assert_wav(out, 0.25)


def test_render_round_trips_handwritten_track(tmp_path: Path):
    payload = {
        "duration": 0.25,
        "params": {
            "f0": [[0.0, 120.0], [0.25, 100.0]],
            "av": [[0.0, 0.0], [0.03, 60.0], [0.22, 60.0], [0.25, 0.0]],
        },
    }
    src = tmp_path / "track.json"
    src.write_text(json.dumps(payload))
    out = tmp_path / "rendered.wav"
    result = runner.invoke(app, ["render", str(src), "-o", str(out)])
    assert result.exit_code == 0, output_text(result)
    assert_wav(out, 0.2)


def test_render_default_output_sits_next_to_json(tmp_path: Path):
    src = tmp_path / "fem_i.json"
    src.write_text(vowel_track(PROFILES["fem"], "i", 0.2).to_json())
    result = runner.invoke(app, ["render", str(src)])
    assert result.exit_code == 0, output_text(result)
    assert_wav(tmp_path / "fem_i.wav", 0.15)


def test_render_missing_file_fails():
    result = runner.invoke(app, ["render", "/nonexistent/track.json"])
    assert result.exit_code != 0


def test_render_rejects_bad_json(tmp_path: Path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    result = runner.invoke(app, ["render", str(bad)])
    assert result.exit_code != 0
    assert "Could not load" in output_text(result)


@pytest.mark.parametrize(
    ("document", "error"),
    [
        ('{"duration": 0.1, "parameters": {"f0": [[0, 250]]}}', "'parameters'"),
        ('{"duration": 0.1, "params": []}', '"params"'),
        ('{"duration": 0.1, "params": {"gain": [[0, "NaN"]]}}', "must be finite"),
    ],
)
def test_render_rejects_invalid_track(tmp_path: Path, document: str, error: str) -> None:
    track_json = tmp_path / "track.json"
    track_json.write_text(document)

    result = runner.invoke(app, ["render", str(track_json)])

    assert result.exit_code == 2
    output = output_text(result)
    assert "Could not load" in output
    assert error in output
    assert not track_json.with_suffix(".wav").exists()


# --------------------------------------------------------------------------- #
# Listening suite (fixed durations: runs once, ~23 s of audio)
# --------------------------------------------------------------------------- #


def test_demo_renders_full_suite(tmp_path: Path):
    out_dir = tmp_path / "demos"
    result = runner.invoke(app, ["demo", "-o", str(out_dir)])
    assert result.exit_code == 0, output_text(result)
    assert sorted(p.name for p in out_dir.iterdir()) == sorted(DEMO_FILES)
    for name in DEMO_FILES:
        assert_wav(out_dir / name, 0.5)
    assert "masc_a.wav" in result.output


# --------------------------------------------------------------------------- #
# Validation grid
# --------------------------------------------------------------------------- #


def test_validate_grid_passes():
    result = runner.invoke(app, ["validate", "--duration", "0.6"])
    assert result.exit_code == 0, output_text(result)
    assert "PASS" in result.output
    assert "FAIL" not in result.output


# --------------------------------------------------------------------------- #
# Introspection and help
# --------------------------------------------------------------------------- #


def test_info_lists_profiles_and_vowels():
    result = runner.invoke(app, ["info"])
    assert result.exit_code == 0, output_text(result)
    for name in PROFILES:
        assert name in result.output
    for key in VOWEL_IPA:
        assert key in result.output


def test_help_lists_all_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("vowel", "glide", "morph", "render", "demo", "validate", "info", "serve"):
        assert command in result.output


def test_serve_help_does_not_import_web():
    result = runner.invoke(app, ["serve", "--help"])
    assert result.exit_code == 0
    assert "--port" in unstyle(result.output)
    assert not any(name.startswith("klattwerk.web") for name in sys.modules)


# --------------------------------------------------------------------------- #
# Error paths
# --------------------------------------------------------------------------- #


def test_unknown_vowel_fails_cleanly(tmp_path: Path):
    result = runner.invoke(app, ["vowel", "zz", "-o", str(tmp_path / "x.wav")])
    assert result.exit_code != 0
    assert "Unknown vowel" in output_text(result)
    assert not (tmp_path / "x.wav").exists()


def test_unknown_voice_fails_cleanly(tmp_path: Path):
    out = str(tmp_path / "x.wav")
    result = runner.invoke(app, ["vowel", "a", "--voice", "baritone", "-o", out])
    assert result.exit_code != 0
    assert "Unknown voice" in output_text(result)


def test_glide_unknown_vowel_fails(tmp_path: Path):
    result = runner.invoke(app, ["glide", "i", "zz", "-o", str(tmp_path / "x.wav")])
    assert result.exit_code != 0
    assert "Unknown vowel" in output_text(result)


def test_morph_unknown_profile_fails(tmp_path: Path):
    result = runner.invoke(app, ["morph", "masc", "nope", "-o", str(tmp_path / "x.wav")])
    assert result.exit_code != 0
    assert "Unknown voice" in output_text(result)
