"""Machine-readable and human-readable conformance report assembly."""

from __future__ import annotations

import hashlib
import platform
from datetime import UTC, datetime
from typing import Any

from klattwerk import __version__ as renderer_version
from klattwerk.spec import VoiceSpec, spec_sha256, validate_validation_report
from klattwerk_analysis import __version__ as analyzer_version

from .profile import ValidationProfile, profile_sha256

__all__ = ["build_report", "markdown_report", "sha256_bytes"]


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def build_report(
    *,
    spec: VoiceSpec,
    profile: ValidationProfile,
    manifest: dict[str, Any],
    wav_bytes: bytes,
    manifest_bytes: bytes,
    analysis_bytes: bytes,
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build and validate one immutable validation report document."""
    env = manifest["environment"]
    report: dict[str, Any] = {
        "report_version": "klattwerk.validation-report/v1",
        "profile_id": profile.profile_id,
        "hashes": {
            "input_spec_sha256": spec_sha256(spec),
            "wav_sha256": sha256_bytes(wav_bytes),
            "manifest_sha256": sha256_bytes(manifest_bytes),
            "analysis_sha256": sha256_bytes(analysis_bytes),
            "analysis_profile_sha256": profile_sha256(profile),
        },
        "software": {
            "renderer_version": renderer_version,
            "analyzer_version": analyzer_version,
            "validator_version": renderer_version,
            "schema_version": spec.schema_version,
            "model_version": spec.model_version,
            "profile_version": profile.profile_version,
        },
        "environment": {
            "interpreter": env.get("interpreter", platform.python_implementation()),
            "interpreter_version": env["interpreter_version"],
            "platform": env["platform"],
            "machine": env.get("machine", platform.machine()),
            "dependency_lock_sha256": env.get("dependency_lock_sha256"),
            "threading_policy": env.get("threading_policy", "unknown"),
            "created_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        },
        "warnings": [],
        "artifacts": [
            {
                "path": "render.wav",
                "description": "Analyzed float32 render",
                "media_type": "audio/wav",
                "sha256": sha256_bytes(wav_bytes),
            },
            {
                "path": "render.manifest.json",
                "description": "Render manifest",
                "media_type": "application/json",
                "sha256": sha256_bytes(manifest_bytes),
            },
            {
                "path": "analysis.json",
                "description": "Target-blind analysis",
                "media_type": "application/json",
                "sha256": sha256_bytes(analysis_bytes),
            },
        ],
        "results": results,
    }
    if report["environment"]["dependency_lock_sha256"] is None:
        del report["environment"]["dependency_lock_sha256"]
    validate_validation_report(report)
    return report


def markdown_report(report: dict[str, Any], title: str) -> str:
    """Render a compact Markdown view without dropping failed/inconclusive rows."""
    lines = [
        f"# {title}",
        "",
        f"Profile: `{report['profile_id']}`",
        "",
        "| Metric | Target | Estimate | Error | Status |",
        "|---|---:|---:|---:|---|",
    ]
    for item in report["results"]:

        def shown(value: float | None) -> str:
            return "—" if value is None else f"{float(value):.6g}"

        target = shown(item["target"])
        estimate = shown(item["estimate"])
        error = shown(item["error"])
        lines.append(
            f"| `{item['metric']}` | {target} | {estimate} | {error} | **{item['status']}** |"
        )
    return "\n".join(lines) + "\n"
