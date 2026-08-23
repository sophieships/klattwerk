"""Command-line interface: render, demo, validate, inspect, serve.

This Typer application is installed as the ``klattwerk`` entry point. The
render commands (``vowel``, ``glide``, ``morph``, ``render``) build tracks
with :mod:`klattwerk.presets` (or load them from JSON), drive
:func:`klattwerk.synth.synthesize`, and write normalized 16-bit WAV files.
``demo`` renders the recommended listening suite, ``validate`` runs the
analysis-by-synthesis grid as a user-facing check, ``info`` lists the
shipped voices and vowels, and ``serve`` starts the web control room.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from klattwerk import presets
from klattwerk.analyze import measure_f0, measure_formants
from klattwerk.params import ParamTrack, SynthConfig, VoiceProfile
from klattwerk.synth import synthesize
from klattwerk.util import write_wav

__all__ = ["app"]

app = typer.Typer(
    name="klattwerk",
    help="A modern Klatt-style parametric voice synthesizer.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()

_CONFIG = SynthConfig()
_DEMO_DIR = Path("demos")

# Validation-grid tolerances; these mirror tests/test_synth.py exactly.
_F0_TOL = 0.03
_F12_TOL = 0.08
_F3_TOL = 0.10
_LOW_F1_TOL = 0.12
_LOW_F1_CELLS = {("masc", "i"), ("masc", "u"), ("fem", "u")}
_GRID_PROFILES = ("masc", "fem")
_GRID_VOWELS = ("a", "i", "u")


def _require_lab_extra() -> None:
    """Exit with an actionable hint when the optional web lab is unavailable."""
    try:
        import fastapi  # noqa: F401
        import uvicorn  # noqa: F401
    except ImportError as exc:
        typer.echo("The control room requires: pip install 'klattwerk[lab]'", err=True)
        raise typer.Exit(code=1) from exc

VoiceOption = Annotated[
    str, typer.Option("--voice", help="Voice profile name; see 'klattwerk info'.")
]
SeedOption = Annotated[
    int, typer.Option("--seed", help="Synthesis RNG seed; identical seeds give identical audio.")
]
OutputOption = Annotated[
    Path | None,
    typer.Option("--output", "-o", help="Output WAV path (default: derived from the arguments)."),
]


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #


def _resolve_profile(name: str) -> VoiceProfile:
    """Look up a voice profile by name.

    Parameters
    ----------
    name : str
        A key of ``presets.PROFILES``.

    Returns
    -------
    VoiceProfile
        The matching profile.

    Raises
    ------
    typer.BadParameter
        If the name is unknown (exits with a usage error).
    """
    profile = presets.PROFILES.get(name)
    if profile is None:
        known = ", ".join(presets.PROFILES)
        raise typer.BadParameter(f"Unknown voice {name!r}. Available voices: {known}.")
    return profile


def _resolve_vowel(vowel: str) -> str:
    """Validate a vowel key against the preset table.

    Parameters
    ----------
    vowel : str
        A key of ``presets.VOWEL_NAMES``.

    Returns
    -------
    str
        The vowel, unchanged.

    Raises
    ------
    typer.BadParameter
        If the vowel is unknown (exits with a usage error).
    """
    if vowel not in presets.VOWEL_NAMES:
        known = ", ".join(presets.VOWEL_NAMES)
        raise typer.BadParameter(f"Unknown vowel {vowel!r}. Available vowels: {known}.")
    return vowel


def _render_to(track: ParamTrack, seed: int, output: Path) -> None:
    """Synthesize a track, write it as WAV, and print a confirmation line.

    Parameters
    ----------
    track : ParamTrack
        The utterance to render.
    seed : int
        Seed for the synthesis RNG.
    output : Path
        Destination WAV path; parent directories are created by the writer.
    """
    samples = synthesize(track, _CONFIG, seed=seed)
    path = write_wav(output, samples, _CONFIG.sample_rate)
    console.print(
        f"Wrote {path} ({track.duration:.2f} s, {_CONFIG.sample_rate} Hz)", soft_wrap=True
    )


# --------------------------------------------------------------------------- #
# Render commands
# --------------------------------------------------------------------------- #


@app.command()
def vowel(
    vowel: Annotated[str, typer.Argument(help="Vowel key; see 'klattwerk info'.")],
    voice: VoiceOption = "masc",
    duration: Annotated[float, typer.Option(min=0.01, help="Length in seconds.")] = 0.8,
    seed: SeedOption = 0,
    output: OutputOption = None,
) -> None:
    """Render a sustained vowel in one voice."""
    profile = _resolve_profile(voice)
    _resolve_vowel(vowel)
    track = presets.vowel_track(profile, vowel, duration)
    _render_to(track, seed, output or Path(f"{voice}_{vowel}.wav"))


@app.command()
def glide(
    vowels: Annotated[
        list[str], typer.Argument(help="Vowel keys to glide through, in order.")
    ],
    voice: VoiceOption = "masc",
    duration: Annotated[float, typer.Option(min=0.01, help="Total length in seconds.")] = 2.0,
    seed: SeedOption = 0,
    output: OutputOption = None,
) -> None:
    """Glide smoothly through a sequence of vowels in one voice."""
    profile = _resolve_profile(voice)
    for name in vowels:
        _resolve_vowel(name)
    track = presets.glide_track(profile, vowels, duration)
    _render_to(track, seed, output or Path(f"{voice}_glide_{'-'.join(vowels)}.wav"))


@app.command()
def morph(
    voice_a: Annotated[str, typer.Argument(help="Starting voice profile.")],
    voice_b: Annotated[str, typer.Argument(help="Ending voice profile.")],
    vowel: Annotated[
        str, typer.Option("--vowel", help="Vowel held throughout the morph.")
    ] = "a",
    duration: Annotated[float, typer.Option(min=0.01, help="Length in seconds.")] = 4.0,
    seed: SeedOption = 0,
    output: OutputOption = None,
) -> None:
    """Sustain one vowel while the voice sweeps from VOICE_A to VOICE_B."""
    a = _resolve_profile(voice_a)
    b = _resolve_profile(voice_b)
    _resolve_vowel(vowel)
    track = presets.morph_track(a, b, vowel, duration)
    _render_to(track, seed, output or Path(f"morph_{voice_a}_to_{voice_b}_{vowel}.wav"))


@app.command()
def render(
    track_json: Annotated[
        Path,
        typer.Argument(
            exists=True,
            dir_okay=False,
            readable=True,
            help='Track JSON: {"duration": ..., "params": {"f0": [[t, v], ...], ...}}.',
        ),
    ],
    seed: SeedOption = 0,
    output: OutputOption = None,
) -> None:
    """Render a parameter track saved as JSON (see ParamTrack.to_json)."""
    try:
        track = ParamTrack.load(track_json)
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise typer.BadParameter(f"Could not load {track_json}: {exc}") from exc
    _render_to(track, seed, output or track_json.with_suffix(".wav"))


# --------------------------------------------------------------------------- #
# Listening suite
# --------------------------------------------------------------------------- #


def _demo_suite() -> list[tuple[str, str, ParamTrack]]:
    """The recommended listening suite as (filename, description, track) triples.

    Returns
    -------
    list of tuple
        Morphs first (the headline renders), then the two glides, the masc/fem
        vowel grid, and one sustained vowel per remaining profile.
    """
    p = presets.PROFILES
    ipa = presets.VOWEL_IPA
    suite: list[tuple[str, str, ParamTrack]] = [
        (
            "morph_masc_to_fem_a.wav",
            f"masc to fem morph on {ipa['a']}, 4.0 s -- the headline resonance shift",
            presets.morph_track(p["masc"], p["fem"], "a", 4.0),
        ),
        (
            "morph_masc_to_androgynous_a.wav",
            f"masc to androgynous morph on {ipa['a']}, 3.0 s -- the voice-training target",
            presets.morph_track(p["masc"], p["androgynous"], "a", 3.0),
        ),
        (
            "morph_creaky_to_breathy_e.wav",
            f"creaky_masc to breathy_fem morph on {ipa['e']}, 4.0 s -- widest quality sweep",
            presets.morph_track(p["creaky_masc"], p["breathy_fem"], "e", 4.0),
        ),
        (
            "glide_iau_masc.wav",
            "i-a-u glide, masc, 2.0 s",
            presets.glide_track(p["masc"], ["i", "a", "u"], 2.0),
        ),
        (
            "glide_uoaei_fem.wav",
            "u-o-a-e-i glide, fem, 2.5 s",
            presets.glide_track(p["fem"], ["u", "o", "a", "e", "i"], 2.5),
        ),
    ]
    for voice_name in ("masc", "fem"):
        for vowel_name in ("a", "i", "u"):
            suite.append(
                (
                    f"{voice_name}_{vowel_name}.wav",
                    f"sustained {ipa[vowel_name]}, {voice_name}, 0.8 s",
                    presets.vowel_track(p[voice_name], vowel_name, 0.8),
                )
            )
    for voice_name in ("breathy_fem", "creaky_masc", "androgynous"):
        suite.append(
            (
                f"{voice_name}_a.wav",
                f"sustained {ipa['a']}, {voice_name}, 0.8 s",
                presets.vowel_track(p[voice_name], "a", 0.8),
            )
        )
    return suite


@app.command()
def demo(
    output_dir: Annotated[
        Path, typer.Option("--output-dir", "-o", help="Directory for the rendered suite.")
    ] = _DEMO_DIR,
) -> None:
    """Render the recommended listening suite.

    Writes the headline morphs, two vowel glides, the masc/fem vowel grid, and
    one sustained vowel per remaining voice, then lists what each file
    demonstrates.
    """
    table = Table(title="klattwerk listening suite")
    table.add_column("File", no_wrap=True)
    table.add_column("Description")
    suite = _demo_suite()
    total = 0.0
    for filename, description, track in suite:
        write_wav(output_dir / filename, synthesize(track, _CONFIG, seed=0), _CONFIG.sample_rate)
        table.add_row(filename, description)
        total += track.duration
    console.print(table)
    console.print(
        f"Wrote {len(suite)} files ({total:.1f} s of audio) to {output_dir}", soft_wrap=True
    )


# --------------------------------------------------------------------------- #
# Validation grid
# --------------------------------------------------------------------------- #


def _measurement_cell(target: float, measured: float, tolerance: float) -> tuple[str, bool]:
    """Format one target-vs-measured comparison for the validation table.

    Parameters
    ----------
    target : float
        The value the track was built from.
    measured : float
        What the analyzer read back; may be NaN.
    tolerance : float
        Maximum acceptable relative error.

    Returns
    -------
    tuple of (str, bool)
        The rendered cell text and whether the cell passes.
    """
    if not math.isfinite(measured):
        return "[red]unmeasurable[/red]", False
    error = (measured - target) / target
    ok = abs(error) < tolerance
    text = f"{target:.0f} -> {measured:.0f} ({error:+.1%})"
    return (text if ok else f"[red]{text}[/red]"), ok


@app.command()
def validate(
    duration: Annotated[
        float,
        typer.Option(
            min=0.01,
            help=(
                "Seconds per grid cell. Below ~0.5 s the analyzer has few frames, so "
                "tolerances are only guaranteed at the 0.8 s default; lower values are "
                "fine for quick runs."
            ),
        ),
    ] = 0.8,
    seed: SeedOption = 0,
) -> None:
    """Round-trip the masc/fem x a/i/u grid through the independent analyzer.

    Each cell is rendered by the synthesis engine and measured back by the
    analysis module, which shares no code with synthesis. f0 and F1-F3 must
    land within the shipped tolerances: f0 3%; F1/F2 8% (12% F1 on the known
    low-F1 LPC-bias cells masc-i, masc-u, fem-u); F3 10%. Exits 1 if any
    cell fails.
    """
    table = Table(title=f"Analysis-by-synthesis grid ({duration:.2f} s per cell, seed {seed})")
    table.add_column("Cell", no_wrap=True)
    for name in ("f0 (Hz)", "F1 (Hz)", "F2 (Hz)", "F3 (Hz)"):
        table.add_column(name, justify="right")
    table.add_column("Status")
    failures = 0
    for profile_name in _GRID_PROFILES:
        profile = presets.PROFILES[profile_name]
        for vowel_name in _GRID_VOWELS:
            track = presets.vowel_track(profile, vowel_name, duration)
            audio = synthesize(track, _CONFIG, seed=seed)
            cells: list[str] = []
            passed = True
            text, ok = _measurement_cell(
                profile.f0, measure_f0(audio, _CONFIG.sample_rate), _F0_TOL
            )
            cells.append(text)
            passed = passed and ok
            targets = presets.vowel_formants(profile, vowel_name)
            measured = measure_formants(audio, _CONFIG.sample_rate, n_formants=3)
            f1_tol = _LOW_F1_TOL if (profile_name, vowel_name) in _LOW_F1_CELLS else _F12_TOL
            for got, want, tol in zip(measured, targets, (f1_tol, _F12_TOL, _F3_TOL), strict=True):
                text, ok = _measurement_cell(want, got, tol)
                cells.append(text)
                passed = passed and ok
            status = "[green]PASS[/green]" if passed else "[red]FAIL[/red]"
            table.add_row(f"{profile_name}-{vowel_name}", *cells, status)
            if not passed:
                failures += 1
    console.print(table)
    n_cells = len(_GRID_PROFILES) * len(_GRID_VOWELS)
    if failures:
        console.print(f"{failures} of {n_cells} cells out of tolerance.")
        raise typer.Exit(1)
    console.print(f"All {n_cells} cells within tolerance.")


# --------------------------------------------------------------------------- #
# Introspection and serving
# --------------------------------------------------------------------------- #


@app.command()
def info() -> None:
    """List the shipped voice profiles and vowel formant targets."""
    profiles = Table(title="Voice profiles")
    profiles.add_column("Name", no_wrap=True)
    for name in ("f0 (Hz)", "OQ", "Tilt (dB)", "Asp (dB)", "Jitter (%)", "Shimmer (%)"):
        profiles.add_column(name, justify="right")
    for name, p in presets.PROFILES.items():
        profiles.add_row(
            name,
            f"{p.f0:.0f}",
            f"{p.oq:.2f}",
            f"{p.tl:.0f}",
            f"{p.ah:.0f}",
            f"{p.jitter:.1f}",
            f"{p.shimmer:.1f}",
        )
    vowels = Table(title="Vowels (F1 / F2 / F3, Hz)")
    vowels.add_column("Key", no_wrap=True)
    vowels.add_column("IPA")
    vowels.add_column("masc", justify="right")
    vowels.add_column("fem", justify="right")
    for key in presets.VOWEL_NAMES:
        vowels.add_row(
            key,
            presets.VOWEL_IPA[key],
            " / ".join(f"{f:.0f}" for f in presets.VOWELS["masc"][key]),
            " / ".join(f"{f:.0f}" for f in presets.VOWELS["fem"][key]),
        )
    console.print(profiles)
    console.print(vowels)


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Interface to bind.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to bind.")] = 8641,
    reload: Annotated[
        bool, typer.Option("--reload", help="Restart on code changes (development).")
    ] = False,
) -> None:
    """Start the web control room (FastAPI served by uvicorn)."""
    _require_lab_extra()
    import uvicorn

    if reload:
        # uvicorn needs an import string (not an app object) to support reload.
        uvicorn.run("klattwerk.web.app:create_app", factory=True, host=host, port=port, reload=True)
    else:
        from klattwerk.web.app import create_app

        uvicorn.run(create_app(), host=host, port=port)
