"""CLI tests: JSON output, --json file writing, and the error envelope."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import lfilter
from typer.testing import CliRunner

from klattwerk_analysis.cli import app

_FS = 44100

runner = CliRunner()


def _voiced_signal(duration_s: float = 0.5) -> np.ndarray:
    """Small inline pulse train through one resonator; enough to analyze."""
    n = int(round(duration_s * _FS))
    excitation = np.zeros(n, dtype=np.float64)
    excitation[np.arange(0, n, 315)] = 1.0  # 140 Hz at 44100 Hz
    r = math.exp(-math.pi * 90.0 / _FS)
    theta = 2.0 * math.pi * 700.0 / _FS
    filtered = lfilter([1.0 - r], [1.0, -2.0 * r * math.cos(theta), r * r], excitation)
    rng = np.random.default_rng(3)
    return filtered + 1e-4 * rng.standard_normal(n)


@pytest.fixture(scope="module")
def wav_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("cli") / "voiced.wav"
    sf.write(path, _voiced_signal(), _FS, subtype="FLOAT")
    return path


def test_stdout_json(wav_path: Path) -> None:
    result = runner.invoke(app, [str(wav_path)])
    assert result.exit_code == 0, result.output
    document = json.loads(result.stdout)
    assert document["analysis_version"] == "klattwerk.analysis/v1"
    assert document["analyzer"]["name"] == "klattwerk-analysis"
    assert document["input"]["sample_rate_hz"] == _FS
    assert document["integrity"]["status"] == "ok"
    for key in (
        "f0_hz",
        "jitter_local_pct",
        "shimmer_local_pct",
        "hnr_db",
        "formants",
        "tilt_db_at_3khz",
    ):
        assert key in document["estimates"], key


def test_json_flag_writes_file(wav_path: Path, tmp_path: Path) -> None:
    out_path = tmp_path / "analysis.json"
    result = runner.invoke(app, [str(wav_path), "--json", str(out_path)])
    assert result.exit_code == 0, result.output
    document = json.loads(out_path.read_text(encoding="utf-8"))
    assert document["analysis_version"] == "klattwerk.analysis/v1"
    # Stdout carries a one-line summary instead of the document.
    assert result.stdout.count("\n") == 1
    assert str(out_path) in result.stdout


def test_profile_options_are_recorded(wav_path: Path) -> None:
    result = runner.invoke(
        app,
        [str(wav_path), "--n-formants", "3", "--profile-name", "custom-label"],
    )
    assert result.exit_code == 0, result.output
    document = json.loads(result.stdout)
    assert document["profile"]["n_formants"] == 3
    assert document["profile"]["profile_name"] == "custom-label"
    assert len(document["estimates"]["formants"]["frequencies_hz"]) == 3


def test_missing_file_error_envelope(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist.wav"
    result = runner.invoke(app, [str(missing)])
    assert result.exit_code == 1
    envelope = json.loads(result.stderr)
    assert set(envelope) == {"error"}
    assert envelope["error"]["path"] == str(missing)
    assert envelope["error"]["type"]
    assert envelope["error"]["message"]


def test_garbage_file_error_envelope(tmp_path: Path) -> None:
    garbage = tmp_path / "garbage.wav"
    garbage.write_bytes(b"this is not a wav file")
    result = runner.invoke(app, [str(garbage)])
    assert result.exit_code == 1
    envelope = json.loads(result.stderr)
    assert set(envelope) == {"error"}


def _corrupt_wav(tmp_path: Path) -> Path:
    path = tmp_path / "corrupt.wav"
    sf.write(path, np.full(4410, np.nan), _FS, subtype="FLOAT")
    return path


def test_corrupt_audio_with_impossible_profile_exits_1(tmp_path: Path) -> None:
    # Whether a configuration is impossible must not depend on audio content:
    # corrupt audio plus an absurd profile is the same invalid_input envelope
    # as clean audio plus that profile, never a successful failed-slot document.
    result = runner.invoke(app, [str(_corrupt_wav(tmp_path)), "--n-formants", "50"])
    assert result.exit_code == 1
    envelope = json.loads(result.stderr)
    assert envelope["error"]["type"] == "invalid_input"
    assert "n_formants" in envelope["error"]["message"]


def test_corrupt_audio_with_valid_profile_still_succeeds(tmp_path: Path) -> None:
    result = runner.invoke(app, [str(_corrupt_wav(tmp_path))])
    assert result.exit_code == 0, result.output
    document = json.loads(result.stdout)
    assert document["integrity"]["status"] == "failed"


def test_json_into_missing_directory_error_envelope(wav_path: Path, tmp_path: Path) -> None:
    out_path = tmp_path / "no" / "such" / "dir" / "analysis.json"
    result = runner.invoke(app, [str(wav_path), "--json", str(out_path)])
    assert result.exit_code == 1
    envelope = json.loads(result.stderr)
    assert envelope["error"]["type"] == "unwritable_output"
    assert envelope["error"]["path"] == str(out_path)
