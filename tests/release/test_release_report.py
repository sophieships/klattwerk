from __future__ import annotations

import importlib.util
import itertools
import json
import sys
from pathlib import Path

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


def test_release_calibration_definition_has_exactly_300_cases() -> None:
    definition = json.loads(
        (RUNNER.parents[1] / "experiments/sweeps/mvp-voice-calibration-release-v1.json").read_text(
            encoding="utf-8"
        )
    )
    combinations = itertools.product(*definition["axes"].values())
    assert sum(1 for _ in combinations) == 300
