"""Command-line entry point: ``klattwerk-analyze``.

Analyzes one mono WAV file and emits the ``analysis.json`` document on
stdout, or writes it to a file with ``--json`` and prints a one-line summary
instead.

Design invariant — target blindness
-----------------------------------
This CLI accepts *no* expected or reference parameter values. Its options are
generic search ranges (F0 bounds, formant count and ceiling) plus a free-text
profile label; nothing on the command line can tell the analyzer what answer
to find, so an analysis can never be steered toward a hoped-for result.

Exit codes
----------
- ``0`` — analysis completed; inconclusive estimates are still success.
- ``1`` — the input file was unreadable or malformed, the options formed an
  impossible analysis configuration, or the ``--json`` output path could not
  be written; a one-object JSON error envelope is printed to stderr.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import soundfile as sf
import typer

from .analyze import AnalysisProfile, analyze_wav

__all__ = ["app"]

app = typer.Typer(add_completion=False)


def _fail(kind: str, message: str, path: Path) -> None:
    """Print a one-object JSON error envelope to stderr and exit 1."""
    envelope = {"error": {"type": kind, "message": message, "path": str(path)}}
    print(json.dumps(envelope), file=sys.stderr)
    raise typer.Exit(code=1)


@app.command()
def main(
    wav_path: Annotated[Path, typer.Argument(help="Mono WAV file to analyze.")],
    json_path: Annotated[
        Path | None,
        typer.Option(
            "--json",
            help="Write the analysis document here instead of stdout.",
        ),
    ] = None,
    f0_min: Annotated[float, typer.Option(help="Lowest trackable F0 in Hz.")] = 50.0,
    f0_max: Annotated[float, typer.Option(help="Highest trackable F0 in Hz.")] = 500.0,
    n_formants: Annotated[int, typer.Option(help="Number of formant slots to report.")] = 5,
    ceiling_hz: Annotated[
        float, typer.Option(help="Highest admissible formant frequency in Hz.")
    ] = 5500.0,
    profile_name: Annotated[
        str,
        typer.Option(help="Free-text label recorded in the document; affects no estimate."),
    ] = "generic",
) -> None:
    """Analyze a mono WAV file and emit the analysis.json document.

    The analyzer is target-blind: only the audio, its sample rate, and the
    generic search options above go in — never expected parameter values.
    """
    profile = AnalysisProfile(
        f0_min_hz=f0_min,
        f0_max_hz=f0_max,
        n_formants=n_formants,
        formant_ceiling_hz=ceiling_hz,
        profile_name=profile_name,
    )
    try:
        result = analyze_wav(wav_path, profile=profile)
    except sf.LibsndfileError as error:
        _fail("unreadable_input", str(error), wav_path)
    except ValueError as error:
        # Malformed input (e.g. non-mono audio) or an impossible analysis
        # configuration (e.g. an F0 ceiling above Nyquist for this file).
        _fail("invalid_input", str(error), wav_path)

    document = result.to_document()
    serialized = json.dumps(document, indent=2, allow_nan=False)

    if json_path is None:
        print(serialized)
        return

    try:
        json_path.write_text(serialized + "\n", encoding="utf-8")
    except OSError as error:
        _fail("unwritable_output", str(error), json_path)
    f0_doc = document["estimates"]["f0_hz"]
    f0_text = f"{f0_doc['value']:.2f} hz" if f0_doc["value"] is not None else f0_doc["status"]
    print(
        f"wrote {json_path} "
        f"(integrity={document['integrity']['status']}, f0={f0_text}, "
        f"duration={document['input']['duration_s']:.3f} s)"
    )
