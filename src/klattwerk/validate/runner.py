"""Artifact-producing case and suite runners for conformance validation."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from klattwerk.model.manifest import build_manifest
from klattwerk.model.render import render_voice
from klattwerk.model.wav import encode_float32_wav
from klattwerk.spec import load_voice_spec
from klattwerk_analysis import analyze_wav

from .compare import compare_analysis
from .profile import load_profile, profile_sha256
from .report import build_report, markdown_report

__all__ = ["CaseArtifacts", "run_case", "run_suite"]


@dataclass(frozen=True, slots=True)
class CaseArtifacts:
    output_dir: Path
    report: dict[str, Any]

    @property
    def passed(self) -> bool:
        return all(
            item["status"] == "pass"
            or item["identifiability"] in {"diagnostic", "not_identifiable"}
            for item in self.report["results"]
        )


def _json_bytes(document: dict[str, Any]) -> bytes:
    return (json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def run_case(
    spec_path: str | Path,
    output_dir: str | Path,
    *,
    profile_id: str | None = None,
) -> CaseArtifacts:
    """Render, blindly analyze, compare, and archive one voice specification."""
    spec_path = Path(spec_path)
    destination = Path(output_dir)
    spec = load_voice_spec(spec_path)
    selected = profile_id or (spec.analysis_request.profile if spec.analysis_request else None)
    profile = load_profile(selected or "mvp-voice-safe-v1")
    rendered = render_voice(spec)
    wav_path = destination / "render.wav"
    wav_bytes = encode_float32_wav(rendered.waveform, spec.render.sample_rate_hz)
    manifest = build_manifest(spec, rendered, wav_bytes)
    manifest_bytes = _json_bytes(manifest)
    destination.mkdir(parents=True, exist_ok=True)
    wav_path.write_bytes(wav_bytes)
    (destination / "render.manifest.json").write_bytes(manifest_bytes)

    # The analyzer receives only the WAV and one generic, corpus-pinned profile.
    analysis = analyze_wav(wav_path, profile.analysis_profile())
    analysis_document = analysis.to_document()
    analysis_bytes = _json_bytes(analysis_document)
    (destination / "analysis.json").write_bytes(analysis_bytes)
    results = compare_analysis(spec, analysis, profile)
    report = build_report(
        spec=spec,
        profile=profile,
        manifest=manifest,
        wav_bytes=wav_bytes,
        manifest_bytes=manifest_bytes,
        analysis_bytes=analysis_bytes,
        results=results,
    )
    (destination / "validation.json").write_bytes(_json_bytes(report))
    (destination / "validation.md").write_text(
        markdown_report(report, f"Conformance: {spec_path.stem}"), encoding="utf-8"
    )
    return CaseArtifacts(destination, report)


def run_suite(
    spec_paths: Iterable[str | Path], output_dir: str | Path, *, profile_id: str
) -> dict[str, Any]:
    """Run a corpus under one profile and write an aggregate summary."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    profile = load_profile(profile_id)
    cases = []
    for path_like in sorted((Path(p) for p in spec_paths), key=lambda p: p.name):
        case = run_case(path_like, destination / path_like.stem, profile_id=profile_id)
        statuses = [item["status"] for item in case.report["results"]]
        cases.append({"case": path_like.stem, "passed": case.passed, "statuses": statuses})
    summary = {
        "suite_version": "klattwerk.validation-suite/v1",
        "profile_id": profile.profile_id,
        "profile_sha256": profile_sha256(profile),
        "planned_cases": len(cases),
        "executed_cases": len(cases),
        "passed_cases": sum(bool(case["passed"]) for case in cases),
        "failed_cases": sum(not bool(case["passed"]) for case in cases),
        "cases": cases,
    }
    (destination / "suite-summary.json").write_bytes(_json_bytes(summary))
    lines = [
        f"# Suite: {profile_id}",
        "",
        f"Executed: {len(cases)} / {len(cases)}",
        "",
        "| Case | Result |",
        "|---|---|",
    ]
    lines.extend(f"| `{case['case']}` | {'pass' if case['passed'] else 'fail'} |" for case in cases)
    (destination / "suite-summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
