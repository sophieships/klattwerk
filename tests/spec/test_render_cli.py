"""Gate 3 CLI suite: ``klattwerk-render`` check / canonicalize / render.

The CLI is the artifact layer, so the contract under test is boundary behaviour:

- ``check`` prints the canonical SHA-256 for a valid document and a structured JSON
  envelope (stable code, JSON pointer, exit 1) for a rejected one — never a traceback;
- ``canonicalize`` emits exactly the byte stream ``spec_sha256`` hashes, idempotently;
- ``render`` writes the WAV and a schema-valid manifest beside it, with the manifest's
  ``wav_sha256`` binding the file actually on disk;
- render refusals exit 2 with the model's error code in the envelope;
- the §15.1 release policy lives here: 4x oversampling is refused with
  ``DEV_OVERSAMPLING_IN_RELEASE`` unless ``--dev`` is passed.

Fixtures come from the Gate 0 corpus (``fixtures/voices``, ``fixtures/invalid``) so the
CLI is exercised on exactly the documents the schema suite froze.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from klattwerk.model import manifest as manifest_module
from klattwerk.spec.canonical import canonicalize as canonical_text
from klattwerk.spec.canonical import spec_sha256
from klattwerk.spec.cli import app
from klattwerk.spec.loader import load_voice_spec
from klattwerk.spec.schema import validate_render_manifest

FIXTURE_ROOT = Path(__file__).resolve().parents[2] / "fixtures"
VALID_SPEC = FIXTURE_ROOT / "voices" / "v-a-minimal-constant-48k.yaml"
INVALID_SPEC = FIXTURE_ROOT / "invalid" / "value_out_of_range__f0_above_envelope.yaml"

runner = CliRunner()


def test_check_prints_the_canonical_hash() -> None:
    """A valid document: exit 0 and ``OK <sha256>`` with the canonical digest."""
    result = runner.invoke(app, ["check", str(VALID_SPEC)])
    assert result.exit_code == 0, result.output
    match = re.fullmatch(r"OK ([0-9a-f]{64})\n", result.stdout)
    assert match is not None, result.stdout
    assert match.group(1) == spec_sha256(load_voice_spec(VALID_SPEC))


def test_check_rejection_is_a_structured_envelope() -> None:
    """An invalid document: exit 1 and a JSON envelope with the stable code."""
    result = runner.invoke(app, ["check", str(INVALID_SPEC)])
    assert result.exit_code == 1
    envelope = json.loads(result.stderr)
    assert envelope["error"]["layer"] == "spec"
    assert envelope["error"]["code"] == "value_out_of_range"
    assert envelope["error"]["pointer"].startswith("/")


def test_canonicalize_emits_the_hashed_byte_stream(tmp_path) -> None:
    """stdout and --output agree with the canonical serialization, idempotently."""
    expected = canonical_text(load_voice_spec(VALID_SPEC))
    to_stdout = runner.invoke(app, ["canonicalize", str(VALID_SPEC)])
    assert to_stdout.exit_code == 0
    assert to_stdout.stdout == expected + "\n"

    out = tmp_path / "canonical.json"
    to_file = runner.invoke(app, ["canonicalize", str(VALID_SPEC), "--output", str(out)])
    assert to_file.exit_code == 0
    assert out.read_text(encoding="utf-8") == expected
    assert hashlib.sha256(expected.encode("utf-8")).hexdigest() == spec_sha256(
        load_voice_spec(VALID_SPEC)
    )


def test_render_writes_wav_and_binding_manifest(tmp_path) -> None:
    """``render`` produces the WAV plus a schema-valid manifest hashing those bytes."""
    wav_path = tmp_path / "voice.wav"
    result = runner.invoke(app, ["render", str(VALID_SPEC), "--output", str(wav_path)])
    assert result.exit_code == 0, result.output

    manifest_path = tmp_path / "voice.wav.manifest.json"
    assert wav_path.exists() and manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_render_manifest(manifest)
    assert manifest["hashes"]["wav_sha256"] == hashlib.sha256(wav_path.read_bytes()).hexdigest()
    assert manifest["hashes"]["input_spec_sha256"] == spec_sha256(load_voice_spec(VALID_SPEC))
    spec = load_voice_spec(VALID_SPEC)
    assert manifest["render"]["n_output_samples"] == round(
        spec.render.duration_s * spec.render.sample_rate_hz
    )


def test_render_rejects_invalid_spec_with_exit_1(tmp_path) -> None:
    """The spec layer refuses before any file is written."""
    wav_path = tmp_path / "voice.wav"
    result = runner.invoke(app, ["render", str(INVALID_SPEC), "--output", str(wav_path)])
    assert result.exit_code == 1
    assert not wav_path.exists()
    assert json.loads(result.stderr)["error"]["layer"] == "spec"


def test_installed_render_leaves_no_wav_without_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(manifest_module, "_repo_root", lambda: None)
    monkeypatch.delenv("KLATTWERK_GIT_COMMIT", raising=False)
    wav_path = tmp_path / "voice.wav"

    result = runner.invoke(app, ["render", str(VALID_SPEC), "--output", str(wav_path)])

    assert result.exit_code == 1
    assert isinstance(result.exception, ValueError)
    assert "set KLATTWERK_GIT_COMMIT" in str(result.exception)
    assert not wav_path.exists()


def test_dev_oversampling_is_refused_without_the_flag(tmp_path) -> None:
    """4x artifacts need --dev; the refusal carries the §17 code, writes nothing."""
    wav_path = tmp_path / "voice.wav"
    refused = runner.invoke(
        app,
        ["render", str(VALID_SPEC), "--output", str(wav_path), "--oversample", "4"],
    )
    assert refused.exit_code == 2
    envelope = json.loads(refused.stderr)
    assert envelope["error"]["layer"] == "model"
    assert envelope["error"]["code"] == "dev_oversampling_in_release"
    assert not wav_path.exists()

    permitted = runner.invoke(
        app,
        [
            "render",
            str(VALID_SPEC),
            "--output",
            str(wav_path),
            "--oversample",
            "4",
            "--dev",
        ],
    )
    assert permitted.exit_code == 0, permitted.output
    assert wav_path.exists()
    manifest = json.loads((tmp_path / "voice.wav.manifest.json").read_text(encoding="utf-8"))
    assert manifest["render"]["source_oversample_factor"] == 4
