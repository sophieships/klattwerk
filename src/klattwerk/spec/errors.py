"""Structured error model for the specification layer.

Rejecting a voice specification always names a stable machine-readable code, a JSON
pointer to the offending location, a human message, and the offending value. A bare
exception is never the answer: a test asserts the *reason* a document was rejected, a CLI
prints the exact location, and a validation report records the code — none of which is
possible with unstructured failure.

These codes cover document-shape and value problems found *before* rendering starts. The
render-time refusals (infeasible solves discovered by the actual solver, nonfinite
samples, headroom) live in ``klattwerk.model.errors`` with their own identifiers; the one
deliberate overlap is :attr:`SpecErrorCode.INFEASIBLE_PERTURBATION_TARGET`, raised here
only for *provably* infeasible requests that no solver run could ever satisfy.
"""

from __future__ import annotations

import json
from enum import StrEnum
from typing import Any


class SpecErrorCode(StrEnum):
    """Stable identifiers for every way a specification document can be rejected."""

    # Document shape
    MALFORMED_DOCUMENT = "malformed_document"
    UNKNOWN_FIELD = "unknown_field"
    MISSING_REQUIRED_FIELD = "missing_required_field"
    WRONG_TYPE = "wrong_type"

    # Values
    VALUE_OUT_OF_RANGE = "value_out_of_range"
    NONFINITE_VALUE = "nonfinite_value"

    # Tract
    FORMANT_ORDERING_VIOLATION = "formant_ordering_violation"
    FORMANT_ABOVE_NYQUIST = "formant_above_nyquist"
    NONPOSITIVE_BANDWIDTH = "nonpositive_bandwidth"

    # Trajectories
    TRAJECTORY_TIMES_NOT_INCREASING = "trajectory_times_not_increasing"
    TRAJECTORY_TIME_OUTSIDE_RENDER = "trajectory_time_outside_render"
    EMPTY_TRAJECTORY = "empty_trajectory"
    UNSUPPORTED_INTERPOLATION_MODE = "unsupported_interpolation_mode"

    # Versions and rates
    UNSUPPORTED_SAMPLE_RATE = "unsupported_sample_rate"
    UNSUPPORTED_SCHEMA_VERSION = "unsupported_schema_version"
    UNSUPPORTED_MODEL_VERSION = "unsupported_model_version"

    # Perturbation
    INFEASIBLE_PERTURBATION_TARGET = "infeasible_perturbation_target"


class SpecError(Exception):
    """Rejection of a voice specification document.

    Parameters
    ----------
    code
        Stable identifier for the rejection class. Callers and tests match on this,
        never on the message text.
    pointer
        RFC 6901 JSON pointer to the offending location in the document
        (e.g. ``/source/f0_hz/points/1/0``). The empty string points at the root.
    message
        Human-readable explanation: what was found, what the contract requires.
    value
        The offending value as parsed, or ``None`` where no value exists at the
        location (e.g. a missing required field).
    """

    def __init__(
        self,
        code: SpecErrorCode,
        pointer: str,
        message: str,
        value: Any = None,
    ) -> None:
        super().__init__(f"[{code}] at {pointer or '/'}: {message}")
        self.code = code
        self.pointer = pointer
        self.message = message
        self.value = value

    def to_dict(self) -> dict[str, Any]:
        """Serialize for inclusion in a report or CLI error envelope.

        Returns
        -------
        dict
            Keys ``code``, ``pointer``, ``message``, and ``value``. A value that is not
            strictly JSON-serializable (nonfinite floats included) is replaced by its
            ``repr`` so the envelope itself always serializes.
        """
        value = self.value
        try:
            json.dumps(value, allow_nan=False)
        except (TypeError, ValueError):
            value = repr(value)
        return {
            "code": str(self.code),
            "pointer": self.pointer,
            "message": self.message,
            "value": value,
        }
