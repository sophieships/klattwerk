from __future__ import annotations

import importlib.util
import itertools
import json
import subprocess
import sys
from pathlib import Path

import pytest

RUNNER = Path(__file__).resolve().parents[2] / "tools" / "generate_release_report.py"
SPEC = importlib.util.spec_from_file_location("klattwerk_release_report", RUNNER)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_markdown_preserves_candidate_and_blocker_state() -> None:
    report = {
        "git": {"commit": "abc123"},
        "generated_at_utc": "2026-08-04T00:00:00+00:00",
        "candidate_checks_passed": True,
        "exact_reference_verified": False,
        "public_release_ready": False,
        "open_p1_blockers": 1,
        "checks": [{"id": "tests", "status": "pass", "duration_s": 1.25}],
        "blockers": [
            {"id": "RB-001", "severity": "P1", "status": "open", "summary": "Choose."},
            {"id": "RB-999", "severity": "P2", "status": "closed", "summary": "Done."},
        ],
    }
    rendered = MODULE.render_markdown(report)
    assert "Candidate checks passed: **true**" in rendered
    assert "Public release ready: **false**" in rendered
    assert "RB-001 (P1)" in rendered
    assert "RB-999" not in rendered


def test_release_builds_and_smokes_the_same_distribution_directory() -> None:
    checks = MODULE._checks(1, 1, 1, Path("out/release evidence"), False)
    package = next(check for check in checks if check.check_id == "package-smoke")

    plan = subprocess.run(
        [*package.command, "--dry-run"],
        cwd=RUNNER.parents[1],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()

    assert plan[-3:] == [
        'uv build --wheel python/klattwerk-lite --out-dir "out/release evidence/dist/lite"',
        'uv build --all-packages --out-dir "out/release evidence/dist"',
        'uv run python tools/package_smoke.py "out/release evidence/dist"',
    ]


@pytest.mark.parametrize(
    (
        "mode",
        "macos",
        "return_code",
        "collect_only",
        "passed",
        "candidate_passed",
        "exact_verified",
    ),
    [
        ("exact", "26.5.2", 0, False, 71, True, True),
        ("exact", "26.5.2", 0, True, 0, False, False),
        ("portable", "27.0.1", 0, False, 71, True, False),
        ("exact", "26.5.2", 1, False, 0, False, False),
        (None, "27.0.1", 0, False, 71, False, False),
    ],
)
def test_release_readiness_requires_passing_exact_reference_evidence(
    mode: str | None,
    macos: str,
    return_code: int,
    collect_only: bool,
    passed: int,
    candidate_passed: bool,
    exact_verified: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blockers = tmp_path / "blockers.json"
    blockers.write_text('{"blockers": []}', encoding="utf-8")
    monkeypatch.setattr(MODULE, "BLOCKERS_PATH", blockers)
    command = ("pytest",)
    check = MODULE.Check("determinism-repeat", command)
    monkeypatch.setattr(MODULE, "_checks", lambda *_: (check,))
    monkeypatch.setattr(MODULE, "_git", lambda *_: "")
    environment = {
        "system": "Darwin",
        "release": "25.5.0",
        "machine": "arm64",
        "macos": macos,
        "python": "3.14.2",
        "numpy": "2.5.1",
        "scipy": "1.18.0",
        "thread_pins_enforced": True,
    }
    evidence = (
        {
            "mode": mode,
            "environment": environment,
            "collect_only": collect_only,
            "passed": passed,
            "failed": 0,
        }
        if mode
        else None
    )
    output = f"determinism: {json.dumps(evidence)}\n" if evidence else ""
    completed = subprocess.CompletedProcess(command, return_code, output, "")
    monkeypatch.setattr(MODULE.subprocess, "run", lambda *args, **kwargs: completed)

    MODULE.generate_report(
        output_dir=tmp_path, valid_count=1, invalid_count=1, render_count=1, full_calibration=False
    )

    report = json.loads((tmp_path / "release-report.json").read_text(encoding="utf-8"))
    recorded = report["checks"][0]["determinism"]
    if mode is None:
        assert recorded is None
        assert "Determinism mode was not reported." in report["checks"][0]["output_tail"]
    else:
        assert recorded["mode"] == mode
        assert recorded["environment"]["macos"] == macos
        assert recorded["environment"]["numpy"] == "2.5.1"
        markdown = (tmp_path / "release-report.md").read_text(encoding="utf-8")
        status = "pass" if candidate_passed else "fail"
        assert f"| `determinism-repeat` | {status} ({mode}) |" in markdown
    assert report["candidate_checks_passed"] is candidate_passed
    assert report["exact_reference_verified"] is exact_verified
    assert report["public_release_ready"] is exact_verified


def test_release_calibration_definition_has_exactly_300_cases() -> None:
    definition = json.loads(
        (RUNNER.parents[1] / "experiments/sweeps/mvp-voice-calibration-release-v1.json").read_text(
            encoding="utf-8"
        )
    )
    combinations = itertools.product(*definition["axes"].values())
    assert sum(1 for _ in combinations) == 300
