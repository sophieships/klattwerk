"""Structured failure model for the conformance engine.

The engine never fails with a bare exception and never degrades silently. Every refusal
carries a stable machine-readable code so that a validation report can say *why* a render
was rejected, and so that a test can assert the reason rather than merely the failure.

This matters most for the perturbation solvers: when a requested local jitter or shimmer
cannot be reached without violating its declared maximum deviation, the correct behaviour
is a structured refusal. Quietly reducing the target, or clipping individual multipliers,
would change the metric being claimed while still reporting success.

This module is coordinator-owned: subsystem agents read it and must not edit it.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any


class ModelErrorCode(StrEnum):
    """Stable identifiers for every way the engine can refuse to render.

    This enum is the canonical realization of the structured-error table in
    ``specs/model-v1.md`` §17. A spec identifier maps to a member by dropping the ``E_``
    prefix; the serialized value is the lowercase form. The members below that do not
    appear in §17 cover the section-validity rejections required by §14.4.
    """

    # Tract section validity (model-v1 §14.4)
    INVALID_RESONATOR_FREQUENCY = "invalid_resonator_frequency"
    INVALID_RESONATOR_BANDWIDTH = "invalid_resonator_bandwidth"
    FORMANT_ORDERING_VIOLATION = "formant_ordering_violation"
    NONFINITE_COEFFICIENT = "nonfinite_coefficient"
    UNSTABLE_FILTER = "unstable_filter"

    # Rates and resampling
    UNSUPPORTED_SAMPLE_RATE = "unsupported_sample_rate"
    UNSUPPORTED_OVERSAMPLE_FACTOR = "unsupported_oversample_factor"
    DECIMATOR_COEFFICIENT_MISMATCH = "decimator_coefficient_mismatch"
    DEV_OVERSAMPLING_IN_RELEASE = "dev_oversampling_in_release"

    # Source scheduling
    CYCLE_SOLVE_NONCONVERGENT = "cycle_solve_nonconvergent"
    NONPOSITIVE_INSTANTANEOUS_FREQUENCY = "nonpositive_instantaneous_frequency"
    NONPOSITIVE_PERIOD_MULTIPLIER = "nonpositive_period_multiplier"

    # Stochastic streams
    UNKNOWN_RNG_STREAM = "unknown_rng_stream"

    # Perturbation targeting
    JITTER_TARGET_INFEASIBLE = "jitter_target_infeasible"
    JITTER_CYCLE_COUNT_UNSTABLE = "jitter_cycle_count_unstable"
    JITTER_INSUFFICIENT_CYCLES = "jitter_insufficient_cycles"
    SHIMMER_TARGET_INFEASIBLE = "shimmer_target_infeasible"
    SHIMMER_INSUFFICIENT_CYCLES = "shimmer_insufficient_cycles"
    SHIMMER_METRIC_NONMONOTONE = "shimmer_metric_nonmonotone"

    # Output
    HEADROOM_EXCEEDED = "headroom_exceeded"
    NONFINITE_SAMPLE = "nonfinite_sample"


class ModelError(Exception):
    """A refusal by the conformance engine, carrying a stable code and context.

    Parameters
    ----------
    code
        Stable identifier for the failure class. Callers and tests match on this,
        never on the message text.
    message
        Human-readable explanation. Should say what was requested, what constraint it
        violated, and — where one exists — what would make the request feasible.
    context
        Machine-readable detail: the offending values, solver bounds, cycle counts.
        Everything here is expected to survive into a validation report.
    """

    def __init__(
        self,
        code: ModelErrorCode,
        message: str,
        context: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.context: dict[str, Any] = dict(context or {})

    def __str__(self) -> str:
        if not self.context:
            return f"[{self.code}] {self.message}"
        detail = ", ".join(f"{key}={value!r}" for key, value in sorted(self.context.items()))
        return f"[{self.code}] {self.message} ({detail})"

    def to_dict(self) -> dict[str, Any]:
        """Serialize for inclusion in a manifest or validation report."""
        return {"code": str(self.code), "message": self.message, "context": self.context}
