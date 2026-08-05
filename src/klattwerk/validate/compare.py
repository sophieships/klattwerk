"""Target/estimate comparison performed only after blind analysis completes."""

from __future__ import annotations

from typing import Any

import numpy as np

from klattwerk.spec.model import Trajectory, VoiceSpec
from klattwerk_analysis import AnalysisResult
from klattwerk_analysis.result import ScalarEstimate

from .profile import MetricRule, ValidationProfile

__all__ = ["compare_analysis"]


def _trajectory_target(trajectory: Trajectory, duration_s: float) -> float:
    times = np.linspace(0.0, duration_s, 1001, dtype=np.float64)
    return float(np.median(trajectory.evaluate(times)))


def _target_and_estimate(
    metric: str, spec: VoiceSpec, analysis: AnalysisResult
) -> tuple[float | None, ScalarEstimate]:
    duration = spec.render.duration_s
    if metric == "f0_hz":
        return _trajectory_target(spec.source.f0_hz, duration), analysis.f0
    if metric == "jitter_local_pct":
        return float(spec.source.jitter.target_pct), analysis.jitter_local_pct
    if metric == "shimmer_local_pct":
        return float(spec.source.shimmer.target_pct), analysis.shimmer_local_pct
    if metric == "tilt_db_at_3khz":
        return _trajectory_target(spec.source.tilt_db_at_3khz, duration), analysis.tilt_db_at_3khz
    if metric.startswith("formant_frequency_f") and metric.endswith("_hz"):
        slot = int(metric.removeprefix("formant_frequency_f").removesuffix("_hz")) - 1
        target = _trajectory_target(spec.tract.oral_formants[slot].frequency_hz, duration)
        return target, analysis.formants.frequencies[slot]
    if metric.startswith("formant_bandwidth_b") and metric.endswith("_hz"):
        slot = int(metric.removeprefix("formant_bandwidth_b").removesuffix("_hz")) - 1
        target = _trajectory_target(spec.tract.oral_formants[slot].bandwidth_hz, duration)
        return target, analysis.formants.bandwidths[slot]
    raise ValueError(f"profile names unsupported metric {metric!r}")


def _passes(error: float, target: float, tolerance: dict[str, float | str]) -> bool:
    checks: list[bool] = []
    for name, raw_bound in tolerance.items():
        if name == "combination":
            continue
        bound = float(raw_bound)
        if name == "relative_pct":
            checks.append(target != 0.0 and abs(error) <= abs(target) * bound / 100.0)
        elif name.startswith("absolute"):
            checks.append(abs(error) <= bound)
    if not checks:
        raise ValueError("a tolerance must contain at least one numeric bound")
    return any(checks) if tolerance["combination"] == "max" else all(checks)


def _result(rule: MetricRule, spec: VoiceSpec, analysis: AnalysisResult) -> dict[str, Any]:
    target, estimate = _target_and_estimate(rule.metric, spec, analysis)
    value = None if estimate.value is None else float(estimate.value)
    error = None if target is None or value is None else value - target
    if estimate.status == "failed":
        status = "fail"
    elif estimate.status == "inconclusive":
        status = "inconclusive"
    elif target is None:
        status = "pass"
    else:
        assert error is not None
        status = "pass" if _passes(error, target, rule.tolerance) else "fail"
    notes = []
    reason = estimate.details.get("reason")
    if reason is not None:
        notes.append(str(reason))
    return {
        "metric": rule.metric,
        "scope": "blind_final_waveform",
        "target": target,
        "estimate": value,
        "error": error,
        "tolerance": dict(rule.tolerance),
        "status": status,
        "confidence": float(estimate.confidence),
        "method": estimate.method,
        "analysis_region_s": [0.0, float(spec.render.duration_s)],
        "settings_id": rule.settings_id,
        "identifiability": rule.identifiability,
        "notes": notes,
    }


def compare_analysis(
    spec: VoiceSpec, analysis: AnalysisResult, profile: ValidationProfile
) -> list[dict[str, Any]]:
    """Compare a completed target-blind analysis with its specification."""
    return [_result(rule, spec, analysis) for rule in profile.metrics]
