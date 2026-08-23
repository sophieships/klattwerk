"""``klattwerk-validate`` command-line entry point."""

from __future__ import annotations

import json
from importlib.util import find_spec
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(
    name="klattwerk-validate",
    help="Render, blindly analyze, compare, and report conformance.",
    add_completion=False,
    pretty_exceptions_enable=False,
)


def _require_validate_extra() -> None:
    """Exit with an actionable hint when the independent analyzer is unavailable."""
    if find_spec("klattwerk_analysis") is None:
        typer.echo("Validation requires: pip install 'klattwerk[validate]'", err=True)
        raise typer.Exit(code=1)


@app.command()
def profile(profile_id: Annotated[str, typer.Argument()]) -> None:
    """Print a canonical validation profile and its SHA-256."""
    _require_validate_extra()
    from .profile import load_profile, profile_sha256

    selected = load_profile(profile_id)
    document = {**selected.canonical_document(), "sha256": profile_sha256(selected)}
    print(json.dumps(document, indent=2, sort_keys=True))


@app.command()
def case(
    spec_path: Annotated[Path, typer.Argument(help="Voice specification to validate.")],
    output: Annotated[Path, typer.Option("--output", "-o")] = Path("validation-case"),
    profile_id: Annotated[str | None, typer.Option("--profile")] = None,
) -> None:
    """Run one end-to-end conformance case."""
    _require_validate_extra()
    from .runner import run_case

    artifacts = run_case(spec_path, output, profile_id=profile_id)
    print(json.dumps({"output": str(artifacts.output_dir), "passed": artifacts.passed}))
    if not artifacts.passed:
        raise typer.Exit(code=1)


@app.command()
def suite(
    specs: Annotated[list[Path], typer.Argument(help="Voice specifications.")],
    profile_id: Annotated[str, typer.Option("--profile")],
    output: Annotated[Path, typer.Option("--output", "-o")] = Path("validation-suite"),
) -> None:
    """Run several cases under one corpus-pinned generic profile."""
    _require_validate_extra()
    from .runner import run_suite

    summary = run_suite(specs, output, profile_id=profile_id)
    print(json.dumps(summary, indent=2, sort_keys=True))
    if summary["failed_cases"]:
        raise typer.Exit(code=1)


@app.command()
def sweep(
    definition: Annotated[Path, typer.Argument(help="JSON sweep definition.")],
    output: Annotated[Path, typer.Option("--output", "-o")] = Path("validation-sweep"),
) -> None:
    """Execute a deterministic Cartesian calibration sweep."""
    _require_validate_extra()
    from .sweep import run_sweep

    summary = run_sweep(definition, output)
    print(json.dumps(summary, indent=2, sort_keys=True))


@app.command()
def fuzz(
    valid_count: Annotated[int, typer.Option("--valid")] = 10000,
    invalid_count: Annotated[int, typer.Option("--invalid")] = 10000,
    render_count: Annotated[int, typer.Option("--render")] = 100,
    seed: Annotated[int, typer.Option()] = 20260804,
    output: Annotated[Path, typer.Option("--output", "-o")] = Path("fuzz-summary.json"),
) -> None:
    """Run the deterministic release fuzz harness at a declared size."""
    _require_validate_extra()
    from .fuzz import run_fuzz, write_fuzz_summary

    summary = run_fuzz(
        valid_count=valid_count,
        invalid_count=invalid_count,
        render_count=render_count,
        seed=seed,
    )
    write_fuzz_summary(summary, output)
    print(json.dumps(summary.to_document(), indent=2, sort_keys=True))
    if not summary.passed:
        raise typer.Exit(code=1)
