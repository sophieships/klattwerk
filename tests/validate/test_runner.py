from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from klattwerk.model import manifest as manifest_module
from klattwerk.spec import SpecError, validate_validation_report
from klattwerk.validate import run_case, run_suite

FIXTURE = Path("fixtures/voices/v-a-minimal-constant-48k.yaml")


def test_case_archives_hash_bound_schema_valid_artifacts(tmp_path: Path) -> None:
    artifacts = run_case(FIXTURE, tmp_path / "case")
    report = artifacts.report
    validate_validation_report(report)
    for name in (
        "render.wav",
        "render.manifest.json",
        "analysis.json",
        "validation.json",
        "validation.md",
    ):
        assert (artifacts.output_dir / name).is_file()
    analysis_bytes = (artifacts.output_dir / "analysis.json").read_bytes()
    expected = hashlib.sha256(analysis_bytes).hexdigest()
    assert report["hashes"]["analysis_sha256"] == expected
    assert len(report["hashes"]["analysis_profile_sha256"]) == 64


def test_installed_case_leaves_no_wav_with_invalid_lock_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(manifest_module, "_repo_root", lambda: None)
    monkeypatch.setenv("KLATTWERK_GIT_COMMIT", "1234abc")
    monkeypatch.setenv("KLATTWERK_DEPENDENCY_LOCK_SHA256", "invalid")
    destination = tmp_path / "case"

    with pytest.raises(SpecError, match="dependency_lock_sha256"):
        run_case(FIXTURE, destination)

    assert not (destination / "render.wav").exists()


def test_suite_retains_failed_and_inconclusive_results(tmp_path: Path) -> None:
    summary = run_suite([FIXTURE], tmp_path / "suite", profile_id="mvp-voice-safe-v1")
    assert summary["planned_cases"] == summary["executed_cases"] == 1
    assert summary["passed_cases"] + summary["failed_cases"] == 1
    archived = json.loads((tmp_path / "suite" / "suite-summary.json").read_text())
    assert archived["cases"][0]["statuses"]
