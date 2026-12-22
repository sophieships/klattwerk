"""``klattwerk-render`` — the conformance-stack CLI: check, canonicalize, render.

This is the *artifact layer*: the boundary where validated specifications become files on
disk. Three commands, mirroring the contract layers:

- ``check`` — load and validate a specification, print its canonical SHA-256;
- ``canonicalize`` — emit the canonical serialization (the byte stream ``spec_sha256``
  hashes), to stdout or a file;
- ``render`` — render the waveform, write the §16.2 float32 WAV, and write the
  §16.3 manifest beside it.

Failures are structured, never bare tracebacks: a specification rejection or a model
refusal is printed to stderr as a one-object JSON envelope carrying the stable error code,
and the exit status distinguishes the layer (1 = specification rejected, 2 = render
refused). This realizes the §17 rule that the error *envelope* is owned by the CLI layer
while the codes and trigger conditions are owned by the model.

Release-conformance policy (model-v1 §15.1, §17): ``oversample_factor = 4`` is
development-only. Because this command is what produces artifacts, the refusal lives here:
rendering an artifact at 4× requires ``--dev``, and the manifest then records the factor
truthfully; without the flag the render is refused with ``DEV_OVERSAMPLING_IN_RELEASE``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import typer

from klattwerk.model.errors import ModelError, ModelErrorCode
from klattwerk.model.manifest import build_manifest
from klattwerk.model.render import render_voice
from klattwerk.model.wav import encode_float32_wav
from klattwerk.spec.canonical import canonicalize as canonical_text
from klattwerk.spec.canonical import spec_sha256
from klattwerk.spec.errors import SpecError
from klattwerk.spec.loader import load_voice_spec
from klattwerk.spec.model import VoiceSpec

app = typer.Typer(
    name="klattwerk-render",
    help="Validate, canonicalize, and render klattwerk.voice/v1 specifications.",
    add_completion=False,
    pretty_exceptions_enable=False,
)

#: Exit statuses by failing layer: the specification contract vs. the render model.
_EXIT_SPEC_REJECTED = 1
_EXIT_RENDER_REFUSED = 2

#: The development-only oversampling factor (model-v1 §15.1).
_DEV_OVERSAMPLE_FACTOR = 4


def _fail(payload: dict[str, object], exit_code: int) -> None:
    """Print one structured JSON error envelope to stderr and exit."""
    print(json.dumps({"error": payload}, sort_keys=True), file=sys.stderr)
    raise typer.Exit(code=exit_code)


def _fail_spec(error: SpecError) -> None:
    """Structured envelope for a specification rejection (exit 1)."""
    _fail({"layer": "spec", **error.to_dict()}, _EXIT_SPEC_REJECTED)


def _fail_model(error: ModelError) -> None:
    """Structured envelope for a render refusal (exit 2)."""
    _fail({"layer": "model", **error.to_dict()}, _EXIT_RENDER_REFUSED)


def _load(spec_path: Path) -> VoiceSpec:
    """Load a specification or exit with the structured spec envelope."""
    try:
        return load_voice_spec(spec_path)
    except SpecError as error:
        _fail_spec(error)
        raise AssertionError("unreachable") from error


@app.command()
def check(
    spec_path: Annotated[Path, typer.Argument(help="Voice specification (JSON or YAML).")],
) -> None:
    """Validate a specification and print its canonical SHA-256."""
    spec = _load(spec_path)
    print(f"OK {spec_sha256(spec)}")


@app.command()
def canonicalize(
    spec_path: Annotated[Path, typer.Argument(help="Voice specification (JSON or YAML).")],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write to this file instead of stdout."),
    ] = None,
) -> None:
    """Emit the canonical serialization that spec_sha256 hashes."""
    spec = _load(spec_path)
    text = canonical_text(spec)
    if output is None:
        print(text)
    else:
        output.write_text(text, encoding="utf-8")


@app.command()
def render(
    spec_path: Annotated[Path, typer.Argument(help="Voice specification (JSON or YAML).")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Output WAV path.")] = Path(
        "render.wav"
    ),
    manifest_path: Annotated[
        Path | None,
        typer.Option(
            "--manifest",
            help="Manifest path (default: the WAV path with a .manifest.json suffix).",
        ),
    ] = None,
    oversample: Annotated[
        int | None,
        typer.Option(help="Override the spec's source oversampling factor (4, 8, 16)."),
    ] = None,
    per_sample: Annotated[
        bool,
        typer.Option(
            "--per-sample",
            help="Use the per-sample reference cascade path instead of the block path.",
        ),
    ] = False,
    dev: Annotated[
        bool,
        typer.Option(
            "--dev",
            help="Permit the development-only 4x oversampling factor (model-v1 §15.1).",
        ),
    ] = False,
) -> None:
    """Render a specification to a float32 WAV with its manifest beside it."""
    spec = _load(spec_path)
    factor = spec.render.source_oversample_factor if oversample is None else oversample
    if factor == _DEV_OVERSAMPLE_FACTOR and not dev:
        _fail_model(
            ModelError(
                ModelErrorCode.DEV_OVERSAMPLING_IN_RELEASE,
                "oversample_factor 4 is development-only and must not produce a"
                " release-conformance artifact; pass --dev to render anyway"
                " (model-v1 §15.1)",
                {"oversample_factor": factor},
            )
        )
    try:
        result = render_voice(
            spec,
            oversample_factor=oversample,
            cascade_mode="per_sample" if per_sample else "block",
        )
    except ModelError as error:
        _fail_model(error)
        raise AssertionError("unreachable") from error

    wav_bytes = encode_float32_wav(result.waveform, spec.render.sample_rate_hz)
    target = (
        manifest_path
        if manifest_path is not None
        else output.with_suffix(output.suffix + ".manifest.json")
    )
    manifest = build_manifest(spec, result, wav_bytes)
    output.write_bytes(wav_bytes)
    target.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"rendered {output} ({result.waveform.size} samples,"
        f" {spec.render.sample_rate_hz} Hz, M={result.oversample_factor});"
        f" manifest {target}"
    )
