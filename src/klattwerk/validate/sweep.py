"""Deterministic Cartesian parameter sweeps and calibration summaries."""

from __future__ import annotations

import copy
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np

from klattwerk.model.errors import ModelError
from klattwerk.spec import canonicalize, load_voice_spec
from klattwerk.spec.errors import SpecError

from .runner import run_case

__all__ = ["run_sweep"]


def _set_pointer(document: dict[str, Any], pointer: str, value: Any) -> None:
    if not pointer.startswith("/"):
        raise ValueError(f"sweep axis must be a JSON pointer, got {pointer!r}")
    parts = [part.replace("~1", "/").replace("~0", "~") for part in pointer[1:].split("/")]
    current: Any = document
    for part in parts[:-1]:
        current = current[int(part)] if isinstance(current, list) else current[part]
    final = parts[-1]
    if isinstance(current, list):
        current[int(final)] = value
    else:
        current[final] = value


def _metric_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    errors = [abs(float(item["error"])) for item in results if item["error"] is not None]
    return {
        "observations": len(results),
        "pass": sum(item["status"] == "pass" for item in results),
        "fail": sum(item["status"] == "fail" for item in results),
        "inconclusive": sum(item["status"] == "inconclusive" for item in results),
        "median_absolute_error": None if not errors else float(np.median(errors)),
        "p95_absolute_error": None if not errors else float(np.percentile(errors, 95)),
        "max_absolute_error": None if not errors else float(np.max(errors)),
    }


def _markdown(summary: dict[str, Any]) -> str:
    lines = [
        f"# Calibration sweep: {summary['sweep_id']}",
        "",
        f"Profile: `{summary['profile_id']}`",
        "",
        f"Executed: {summary['executed_cases']} / {summary['planned_cases']}",
        "",
        "| Metric | Pass | Fail | Inconclusive | Median abs. error | P95 abs. error |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for metric, values in summary["metrics"].items():
        median = values["median_absolute_error"]
        p95 = values["p95_absolute_error"]
        lines.append(
            f"| `{metric}` | {values['pass']} | {values['fail']} |"
            f" {values['inconclusive']} | {median if median is not None else '—'} |"
            f" {p95 if p95 is not None else '—'} |"
        )
    lines.extend(
        [
            "",
            "Failed and inconclusive observations are retained. This run reports its actual",
            "cardinality and must not be described as a larger release-scale sweep.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_sweep(definition_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Run every Cartesian point in a checked-in JSON sweep definition."""
    definition_path = Path(definition_path)
    definition = json.loads(definition_path.read_text(encoding="utf-8"))
    required = {"sweep_id", "profile_id", "base_fixture", "axes"}
    missing = required - definition.keys()
    if missing:
        raise ValueError(f"sweep definition missing keys: {sorted(missing)}")
    base_path = (definition_path.parent / definition["base_fixture"]).resolve()
    base_spec = load_voice_spec(base_path)
    base_document = base_spec.to_document()
    axes = definition["axes"]
    pointers = sorted(axes)
    values = [axes[pointer] for pointer in pointers]
    combinations = list(itertools.product(*values))
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    by_metric: dict[str, list[dict[str, Any]]] = {}
    cases: list[dict[str, Any]] = []
    for index, combination in enumerate(combinations):
        document = copy.deepcopy(base_document)
        coordinates = dict(zip(pointers, combination, strict=True))
        for pointer, value in coordinates.items():
            _set_pointer(document, pointer, value)
        case_dir = destination / f"case-{index:04d}"
        case_dir.mkdir(parents=True, exist_ok=True)
        spec_path = case_dir / "spec.json"
        spec_path.write_text(canonicalize(document) + "\n", encoding="utf-8")
        try:
            artifacts = run_case(
                spec_path,
                case_dir,
                profile_id=definition["profile_id"],
            )
        except (ModelError, SpecError, ValueError) as error:
            failure = {
                "case": index,
                "coordinates": coordinates,
                "passed": False,
                "error_type": type(error).__name__,
                "error": str(error),
            }
            (case_dir / "failure.json").write_text(
                json.dumps(failure, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            cases.append(failure)
            continue
        for result in artifacts.report["results"]:
            by_metric.setdefault(result["metric"], []).append(result)
        cases.append({"case": index, "coordinates": coordinates, "passed": artifacts.passed})
    summary = {
        "sweep_version": "klattwerk.calibration-sweep/v1",
        "sweep_id": definition["sweep_id"],
        "profile_id": definition["profile_id"],
        "planned_cases": len(combinations),
        "executed_cases": len(cases),
        "axes": axes,
        "metrics": {metric: _metric_summary(items) for metric, items in sorted(by_metric.items())},
        "cases": cases,
    }
    (destination / "calibration-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (destination / "calibration-summary.md").write_text(_markdown(summary), encoding="utf-8")
    return summary
