"""Regenerate consolidated, truth-preserving MVP release-candidate evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "out" / "release"
BLOCKERS_PATH = ROOT / "release" / "blockers-v1.json"
DETERMINISTIC_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


@dataclass(frozen=True, slots=True)
class Check:
    check_id: str
    command: tuple[str, ...]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def _run_check(check: Check) -> dict[str, Any]:
    started = time.monotonic()
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"}
    completed = subprocess.run(
        check.command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={**clean_env, **DETERMINISTIC_ENV},
    )
    output = (completed.stdout + completed.stderr).strip().splitlines()
    result = {
        "id": check.check_id,
        "command": list(check.command),
        "status": "pass" if completed.returncode == 0 else "fail",
        "return_code": completed.returncode,
        "duration_s": round(time.monotonic() - started, 3),
        "output_tail": output[-20:],
    }
    if check.check_id == "determinism-repeat":
        prefix = "determinism: "
        evidence = next(
            (json.loads(line.removeprefix(prefix)) for line in output if line.startswith(prefix)),
            None,
        )
        result["determinism"] = evidence
        if evidence is None:
            result["status"] = "fail"
            result["output_tail"] = [*output[-19:], "Determinism mode was not reported."]
        elif (
            evidence.get("collect_only")
            or int(evidence.get("passed", 0)) <= 0
            or int(evidence.get("failed", 0)) != 0
        ):
            result["status"] = "fail"
            result["output_tail"] = [
                *output[-19:],
                "Determinism check did not execute and pass tests.",
            ]
    return result


def _checks(
    valid_count: int,
    invalid_count: int,
    render_count: int,
    output_dir: Path,
    full_calibration: bool,
) -> tuple[Check, ...]:
    release = output_dir
    return (
        Check("static", ("make", "check")),
        Check("tests", ("uv", "run", "pytest", "-q", "-n", "auto")),
        Check(
            "determinism-repeat",
            (
                "uv",
                "run",
                "pytest",
                "-q",
                "tests/model/test_golden_renders.py",
                "tests/model/test_rng.py",
                "tests/model/test_resample.py",
            ),
        ),
        Check(
            "package-smoke",
            ("make", "package-smoke", f"DIST_DIR={release / 'dist'}"),
        ),
        Check(
            "conformance",
            (
                "uv",
                "run",
                "klattwerk-validate",
                "case",
                "fixtures/voices/v-a-minimal-constant-48k.yaml",
                "--profile",
                "mvp-voice-safe-v1",
                "--output",
                str(release / "conformance"),
            ),
        ),
        Check(
            "calibration-release" if full_calibration else "calibration-reduced",
            ("make", "calibrate-release" if full_calibration else "calibrate"),
        ),
        Check(
            "fuzz",
            (
                "uv",
                "run",
                "klattwerk-validate",
                "fuzz",
                "--valid",
                str(valid_count),
                "--invalid",
                str(invalid_count),
                "--render",
                str(render_count),
                "--output",
                str(release / "fuzz-summary.json"),
            ),
        ),
    )


def render_markdown(report: dict[str, Any]) -> str:
    """Render a compact human-readable view without changing evidence semantics."""
    lines = [
        "# klattwerk MVP release-candidate report",
        "",
        f"- Commit: `{report['git']['commit']}`",
        f"- Generated: {report['generated_at_utc']}",
        f"- Candidate checks passed: **{str(report['candidate_checks_passed']).lower()}**",
        f"- Exact reference verified: **{str(report['exact_reference_verified']).lower()}**",
        f"- Public release ready: **{str(report['public_release_ready']).lower()}**",
        f"- Open P1 blockers: **{report['open_p1_blockers']}**",
        "",
        "## Executed checks",
        "",
        "| Check | Status | Duration |",
        "|---|---|---:|",
    ]
    for check in report["checks"]:
        status = check["status"]
        if evidence := check.get("determinism"):
            status = f"{status} ({evidence['mode']})"
        lines.append(f"| `{check['id']}` | {status} | {check['duration_s']:.3f} s |")
    lines.extend(["", "## Open blockers", ""])
    for blocker in report["blockers"]:
        if blocker["status"] == "open":
            lines.append(f"- **{blocker['id']} ({blocker['severity']})** — {blocker['summary']}")
    lines.extend(
        [
            "",
            "The JSON report is authoritative. A reduced run is identified by the actual fuzz",
            "counts recorded there and is never described as the full release corpus.",
            "",
        ]
    )
    return "\n".join(lines)


def generate_report(
    *,
    output_dir: Path,
    valid_count: int,
    invalid_count: int,
    render_count: int,
    full_calibration: bool,
    skip_checks: bool = False,
) -> dict[str, Any]:
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    blockers = json.loads(BLOCKERS_PATH.read_text(encoding="utf-8"))["blockers"]
    planned_checks = _checks(valid_count, invalid_count, render_count, output_dir, full_calibration)
    checks = [] if skip_checks else [_run_check(check) for check in planned_checks]
    candidate_passed = bool(checks) and all(check["status"] == "pass" for check in checks)
    exact_reference_verified = any(
        check["status"] == "pass"
        and check.get("determinism") is not None
        and check["determinism"]["mode"] == "exact"
        and not check["determinism"].get("collect_only")
        and int(check["determinism"].get("passed", 0)) > 0
        for check in checks
    )
    open_p1 = sum(
        blocker["severity"] == "P1" and blocker["status"] == "open" for blocker in blockers
    )
    report: dict[str, Any] = {
        "report_schema": "klattwerk.release-report/v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "candidate_scope": "reference-platform MVP release candidate",
        "git": {
            "commit": _git("rev-parse", "HEAD"),
            "branch": _git("branch", "--show-current"),
            "dirty": bool(_git("status", "--porcelain")),
        },
        "platform": {
            "python": sys.version.split()[0],
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "inputs": {
            "uv_lock_sha256": _sha256(ROOT / "uv.lock"),
            "validation_profiles_sha256": _sha256(
                ROOT / "src" / "klattwerk" / "validate" / "profiles-v1.json"
            ),
            "blocker_registry_sha256": _sha256(BLOCKERS_PATH),
            "requested_fuzz_counts": {
                "valid": valid_count,
                "invalid": invalid_count,
                "render": render_count,
            },
            "calibration_definition": (
                "experiments/sweeps/mvp-voice-calibration-release-v1.json"
                if full_calibration
                else "experiments/sweeps/mvp-voice-calibration-v1.json"
            ),
        },
        "checks": checks,
        "candidate_checks_passed": candidate_passed,
        "exact_reference_verified": exact_reference_verified,
        "open_p1_blockers": open_p1,
        "public_release_ready": candidate_passed and exact_reference_verified and open_p1 == 0,
        "blockers": blockers,
    }
    json_path = output_dir / "release-report.json"
    markdown_path = output_dir / "release-report.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--valid", type=int, default=200)
    parser.add_argument("--invalid", type=int, default=200)
    parser.add_argument("--render", type=int, default=20)
    parser.add_argument("--full-calibration", action="store_true")
    parser.add_argument("--skip-checks", action="store_true")
    args = parser.parse_args()
    if min(args.valid, args.invalid, args.render) < 0 or args.render > args.valid:
        parser.error("counts must be nonnegative and render <= valid")
    report = generate_report(
        output_dir=args.output,
        valid_count=args.valid,
        invalid_count=args.invalid,
        render_count=args.render,
        full_calibration=args.full_calibration,
        skip_checks=args.skip_checks,
    )
    print(
        json.dumps(
            {
                "candidate_checks_passed": report["candidate_checks_passed"],
                "exact_reference_verified": report["exact_reference_verified"],
                "open_p1_blockers": report["open_p1_blockers"],
                "public_release_ready": report["public_release_ready"],
                "report": str(args.output / "release-report.json"),
            },
            sort_keys=True,
        )
    )
    if report["checks"] and not report["candidate_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
