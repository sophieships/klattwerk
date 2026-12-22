"""JSON Schema loading, validation, and jsonschema-to-SpecError translation.

Validation runs in two phases. Phase one is the checked-in JSON Schema (draft 2020-12):
shape, required fields, unknown-field rejection, and every bound that is expressible
statically. Phase two applies the semantic checks a JSON Schema cannot express:

- finiteness of every number (NaN passes JSON Schema numeric bounds, because every
  comparison with NaN is false — this check must not be skipped);
- strictly increasing, unique knot times in every trajectory;
- the sample-rate-dependent formant ceiling of ``0.45 × sample_rate_hz`` (always below
  Nyquist) at every resolved time;
- strict formant ordering ``F1 < F2 < F3 < F4 < F5`` at every resolved time — checked at
  the union of frequency knot times inside the render window plus both render endpoints,
  which is sufficient because interpolation is linear (model-v1 §4.4);
- provably infeasible jitter/shimmer targets (see ``_check_feasibility``).

Every rejection, from either phase, is a :class:`~klattwerk.spec.errors.SpecError` with a
stable code and a JSON pointer. When several problems exist, the one at the
lexicographically first document location is reported.
"""

from __future__ import annotations

import functools
import json
import math
import re
from collections.abc import Iterable, Iterator, Mapping
from typing import Any, cast

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError
from jsonschema.validators import extend

from klattwerk._resources import locate_resource_dir
from klattwerk.spec.errors import SpecError, SpecErrorCode
from klattwerk.spec.model import Trajectory

_SCHEMA_DIR = locate_resource_dir("schemas")

#: Formant ceiling as a fraction of the sample rate (source spec §3.3 envelope).
FORMANT_CEILING_FRACTION = 0.45

_DEFAULT_SAMPLE_RATE_HZ = 48000
_DEFAULT_MAX_PERIOD_DEVIATION_PCT = 5.0
_DEFAULT_MAX_AMPLITUDE_DEVIATION_PCT = 20.0


def _load_schema(filename: str) -> dict[str, Any]:
    path = _SCHEMA_DIR / filename
    if not path.is_file():
        raise RuntimeError(
            f"schema file {path} not found; the klattwerk checkout must include the"
            " top-level schemas/ directory"
        )
    with path.open(encoding="utf-8") as handle:
        return cast("dict[str, Any]", json.load(handle))


@functools.cache
def _cached_schema(filename: str) -> dict[str, Any]:
    return _load_schema(filename)


def _pattern(
    validator: Any, pattern: str, instance: Any, schema: Mapping[str, Any]
) -> Iterator[ValidationError]:
    """Apply ``pattern`` with JSON Schema's ``$``, which matches only at the end of input.

    Python's ``$`` also matches before a trailing newline.
    """
    if isinstance(instance, str) and not re.search(re.sub(r"\$$", r"\\Z", pattern), instance):
        yield ValidationError(f"{instance!r} does not match {pattern!r}")


_SchemaValidator = extend(Draft202012Validator, {"pattern": _pattern})  # type: ignore[no-untyped-call]


@functools.cache
def _cached_validator(filename: str) -> Any:
    schema = _cached_schema(filename)
    _SchemaValidator.check_schema(schema)
    return _SchemaValidator(schema)


def voice_schema() -> dict[str, Any]:
    """Return a copy of the ``klattwerk.voice/v1`` JSON Schema.

    Returns
    -------
    dict
        Deep copy; mutating it cannot affect validation.
    """
    return cast("dict[str, Any]", json.loads(json.dumps(_cached_schema("voice-v1.schema.json"))))


def render_manifest_schema() -> dict[str, Any]:
    """Return a copy of the ``klattwerk.render-manifest/v1`` JSON Schema.

    Returns
    -------
    dict
        Deep copy; mutating it cannot affect validation.
    """
    return cast(
        "dict[str, Any]",
        json.loads(json.dumps(_cached_schema("render-manifest-v1.schema.json"))),
    )


def validation_report_schema() -> dict[str, Any]:
    """Return a copy of the ``klattwerk.validation-report/v1`` JSON Schema.

    Returns
    -------
    dict
        Deep copy; mutating it cannot affect validation.
    """
    return cast(
        "dict[str, Any]",
        json.loads(json.dumps(_cached_schema("validation-report-v1.schema.json"))),
    )


# ---------------------------------------------------------------------------
# jsonschema error translation
# ---------------------------------------------------------------------------


def _pointer(path: Iterable[Any]) -> str:
    parts = []
    for key in path:
        text = str(key).replace("~", "~0").replace("/", "~1")
        parts.append(text)
    return "".join(f"/{p}" for p in parts)


def _sort_key(error: ValidationError) -> tuple[Any, ...]:
    path_key = tuple(
        (0, key) if isinstance(key, int) else (1, str(key)) for key in error.absolute_path
    )
    return (*path_key, str(error.validator), error.message)


def _pick_branch(errors: list[ValidationError]) -> ValidationError:
    """Choose the most informative sub-error of a failed oneOf/anyOf.

    Prefer the deepest instance location (the branch that got furthest), and among ties
    prefer a non-``type`` error: when a scalar fails its bounds, the parallel "not an
    object" complaint from the trajectory branch is noise.
    """
    max_depth = max(len(list(e.absolute_path)) for e in errors)
    deepest = [e for e in errors if len(list(e.absolute_path)) == max_depth]
    non_type = [e for e in deepest if e.validator != "type"]
    return sorted(non_type or deepest, key=_sort_key)[0]


def _unknown_field_error(error: ValidationError, pointer: str) -> SpecError:
    schema = error.schema if isinstance(error.schema, Mapping) else {}
    known = set(schema.get("properties", {}))
    patterns = list(schema.get("patternProperties", {}))
    instance = error.instance if isinstance(error.instance, Mapping) else {}
    extras = sorted(
        key for key in instance if key not in known and not any(re.search(p, key) for p in patterns)
    )
    name = extras[0] if extras else "?"
    return SpecError(
        SpecErrorCode.UNKNOWN_FIELD,
        f"{pointer}/{name}",
        f"unknown field {name!r}; unknown fields are rejected because silently accepting"
        " a misspelled control is a scientific hazard",
        instance.get(name),
    )


def _missing_field_error(error: ValidationError, pointer: str) -> SpecError:
    required = error.validator_value if isinstance(error.validator_value, list) else []
    instance = error.instance if isinstance(error.instance, Mapping) else {}
    missing = sorted(name for name in required if name not in instance)
    name = missing[0] if missing else "?"
    return SpecError(
        SpecErrorCode.MISSING_REQUIRED_FIELD,
        f"{pointer}/{name}",
        f"required field {name!r} is missing",
        None,
    )


_ENUM_CODE_BY_FIELD = {
    "schema_version": SpecErrorCode.UNSUPPORTED_SCHEMA_VERSION,
    "model_version": SpecErrorCode.UNSUPPORTED_MODEL_VERSION,
    "sample_rate_hz": SpecErrorCode.UNSUPPORTED_SAMPLE_RATE,
    "interpolation": SpecErrorCode.UNSUPPORTED_INTERPOLATION_MODE,
}

_BOUND_KEYWORDS = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"}


def _translate(error: ValidationError) -> SpecError:
    if error.context:
        return _translate(_pick_branch(list(error.context)))

    pointer = _pointer(error.absolute_path)
    tail = next(reversed(list(error.absolute_path)), None) if pointer else None
    keyword = error.validator
    value = error.instance

    if keyword in _BOUND_KEYWORDS:
        if isinstance(value, float) and not math.isfinite(value):
            return SpecError(SpecErrorCode.NONFINITE_VALUE, pointer, "value must be finite", value)
        if "bandwidth_hz" in pointer and isinstance(value, int | float) and value <= 0:
            return SpecError(
                SpecErrorCode.NONPOSITIVE_BANDWIDTH,
                pointer,
                f"formant bandwidth must be positive (envelope 10–1500 Hz); got {value!r}",
                value,
            )
        return SpecError(
            SpecErrorCode.VALUE_OUT_OF_RANGE,
            pointer,
            f"value outside the accepted envelope: {error.message}",
            value,
        )
    if keyword == "additionalProperties":
        return _unknown_field_error(error, pointer)
    if keyword == "required":
        return _missing_field_error(error, pointer)
    if keyword in ("enum", "const"):
        code = _ENUM_CODE_BY_FIELD.get(str(tail), SpecErrorCode.VALUE_OUT_OF_RANGE)
        return SpecError(code, pointer, error.message, value)
    if keyword == "type":
        return SpecError(SpecErrorCode.WRONG_TYPE, pointer, error.message, value)
    if keyword == "minItems" and str(tail) == "points" and value == []:
        return SpecError(
            SpecErrorCode.EMPTY_TRAJECTORY,
            pointer,
            "a trajectory requires at least one [time_s, value] knot",
            value,
        )
    if keyword in ("minItems", "maxItems", "items", "prefixItems", "minProperties", "pattern"):
        return SpecError(SpecErrorCode.WRONG_TYPE, pointer, error.message, value)
    return SpecError(SpecErrorCode.MALFORMED_DOCUMENT, pointer, error.message, value)


def _first_schema_error(filename: str, doc: Any) -> SpecError | None:
    errors = sorted(_cached_validator(filename).iter_errors(doc), key=_sort_key)
    if errors:
        return _translate(errors[0])
    return None


# ---------------------------------------------------------------------------
# semantic checks
# ---------------------------------------------------------------------------


def _check_finite(node: Any, pointer: str) -> None:
    if isinstance(node, bool):
        return
    if isinstance(node, float) and not math.isfinite(node):
        raise SpecError(
            SpecErrorCode.NONFINITE_VALUE,
            pointer,
            "every numeric value must be finite; NaN and infinities are rejected everywhere",
            node,
        )
    if isinstance(node, Mapping):
        for key in sorted(node):
            _check_finite(node[key], f"{pointer}/{key}")
    elif isinstance(node, list):
        for i, item in enumerate(node):
            _check_finite(item, f"{pointer}/{i}")


def _iter_trajectories(doc: Mapping[str, Any]) -> Iterator[tuple[str, Any]]:
    """Yield ``(pointer, raw_value)`` for every trajectory-typed field present."""
    render = doc.get("render", {})
    if "output_gain_db" in render:
        yield "/render/output_gain_db", render["output_gain_db"]
    source = doc.get("source", {})
    for name in (
        "f0_hz",
        "open_quotient",
        "tilt_db_at_3khz",
        "voicing_gain_db",
        "aspiration_gain_db",
    ):
        if name in source:
            yield f"/source/{name}", source[name]
    for i, formant in enumerate(doc.get("tract", {}).get("oral_formants", [])):
        for name in ("frequency_hz", "bandwidth_hz"):
            yield f"/tract/oral_formants/{i}/{name}", formant[name]


def _check_trajectory_structure(
    pointer: str, raw: Any, duration_s: float, reject_knots_outside_render: bool
) -> None:
    if not isinstance(raw, Mapping):
        return
    times = [point[0] for point in raw["points"]]
    for i in range(1, len(times)):
        if not times[i] > times[i - 1]:
            raise SpecError(
                SpecErrorCode.TRAJECTORY_TIMES_NOT_INCREASING,
                f"{pointer}/points/{i}/0",
                f"knot times must be finite, unique, and strictly increasing; got"
                f" {times[i - 1]!r} followed by {times[i]!r}",
                times[i],
            )
    if reject_knots_outside_render:
        for i, t in enumerate(times):
            if t < 0.0 or t > duration_s:
                raise SpecError(
                    SpecErrorCode.TRAJECTORY_TIME_OUTSIDE_RENDER,
                    f"{pointer}/points/{i}/0",
                    f"knot time {t!r} s lies outside the render interval"
                    f" [0, {duration_s!r}] s (rejected only because strict knot-window"
                    " checking was requested; klattwerk.voice/v1 accepts such knots,"
                    " model-v1 §4.1 rule 7)",
                    t,
                )


def _formant_grid(trajectories: list[Trajectory], duration_s: float) -> list[float]:
    grid = {0.0, duration_s}
    for trajectory in trajectories:
        grid.update(t for t in trajectory.times_s if 0.0 <= t <= duration_s)
    return sorted(grid)


def _check_formants(doc: Mapping[str, Any], sample_rate_hz: int, duration_s: float) -> None:
    formants = doc["tract"]["oral_formants"]
    trajectories = [Trajectory.from_document(f["frequency_hz"]) for f in formants]
    grid = _formant_grid(trajectories, duration_s)
    values = [trajectory.evaluate(grid) for trajectory in trajectories]

    ceiling_hz = FORMANT_CEILING_FRACTION * sample_rate_hz
    for i, resolved in enumerate(values):
        worst = int(resolved.argmax())
        if resolved[worst] > ceiling_hz:
            raise SpecError(
                SpecErrorCode.FORMANT_ABOVE_NYQUIST,
                f"/tract/oral_formants/{i}/frequency_hz",
                f"formant {i + 1} reaches {resolved[worst]!r} Hz at t = {grid[worst]!r} s,"
                f" above the {ceiling_hz!r} Hz ceiling (0.45 × {sample_rate_hz} Hz;"
                f" Nyquist is {sample_rate_hz / 2!r} Hz)",
                float(resolved[worst]),
            )

    for i in range(len(values) - 1):
        gap = values[i + 1] - values[i]
        worst = int(gap.argmin())
        if gap[worst] <= 0.0:
            raise SpecError(
                SpecErrorCode.FORMANT_ORDERING_VIOLATION,
                f"/tract/oral_formants/{i + 1}/frequency_hz",
                f"formants must satisfy F1 < F2 < F3 < F4 < F5 strictly at every resolved"
                f" time; F{i + 1} = {float(values[i][worst])!r} Hz and"
                f" F{i + 2} = {float(values[i + 1][worst])!r} Hz at t = {grid[worst]!r} s",
                float(values[i + 1][worst]),
            )


def _is_stationary(trajectory: Trajectory, duration_s: float) -> bool:
    grid = _formant_grid([trajectory], duration_s)
    resolved = trajectory.evaluate(grid)
    return bool(resolved.max() == resolved.min())


def _check_feasibility(doc: Mapping[str, Any], duration_s: float) -> None:
    """Reject perturbation targets that no solver run could ever satisfy.

    Both perturbation metrics are bounded by their deviation constraints. With a mean-one
    multiplier sequence and ``|x_k − 1| ≤ d`` over the target cycles, every consecutive
    difference obeys ``|x_k − x_{k−1}| ≤ 2d``, so the local metric cannot exceed
    ``2 × max_deviation_pct``. For shimmer the strict target is defined on the multiplier
    sequence itself, so the bound is unconditional. For jitter the realized periods also
    carry the baseline F0 contour and flutter, so the bound is applied only when the
    baseline is stationary over the render and flutter is zero — otherwise feasibility is
    left to the render-time solver, which evaluates the metric on the realized sequence.

    Targets exactly at the bound are left to the solver: the supremum is approached only
    by degenerate alternating sequences, and rejecting it here would guess.
    """
    source = doc.get("source", {})

    shimmer = source.get("shimmer") or {}
    target = float(shimmer.get("target_pct", 0.0))
    deviation = float(
        shimmer.get("max_amplitude_deviation_pct", _DEFAULT_MAX_AMPLITUDE_DEVIATION_PCT)
    )
    if target > 0.0 and target > 2.0 * deviation:
        raise SpecError(
            SpecErrorCode.INFEASIBLE_PERTURBATION_TARGET,
            "/source/shimmer/target_pct",
            f"shimmer_local_pct = {target!r} is unreachable: with"
            f" max_amplitude_deviation_pct = {deviation!r} the local shimmer of a"
            f" mean-one multiplier sequence cannot exceed {2.0 * deviation!r}",
            target,
        )

    jitter = source.get("jitter") or {}
    target = float(jitter.get("target_pct", 0.0))
    deviation = float(jitter.get("max_period_deviation_pct", _DEFAULT_MAX_PERIOD_DEVIATION_PCT))
    flutter_pct = float((source.get("flutter") or {}).get("amount_pct", 0.0))
    if target > 0.0 and target > 2.0 * deviation:
        stationary = _is_stationary(Trajectory.from_document(source["f0_hz"]), duration_s)
        if stationary and flutter_pct == 0.0:
            raise SpecError(
                SpecErrorCode.INFEASIBLE_PERTURBATION_TARGET,
                "/source/jitter/target_pct",
                f"jitter_local_pct = {target!r} is unreachable: with a stationary"
                f" baseline F0, no flutter, and max_period_deviation_pct = {deviation!r},"
                f" the local jitter cannot exceed {2.0 * deviation!r}",
                target,
            )


def _check_semantics(doc: Mapping[str, Any], reject_knots_outside_render: bool) -> None:
    _check_finite(doc, "")
    duration_s = float(doc["render"]["duration_s"])
    sample_rate_hz = int(doc["render"].get("sample_rate_hz", _DEFAULT_SAMPLE_RATE_HZ))
    for pointer, raw in _iter_trajectories(doc):
        _check_trajectory_structure(pointer, raw, duration_s, reject_knots_outside_render)
    _check_formants(doc, sample_rate_hz, duration_s)
    _check_feasibility(doc, duration_s)


# ---------------------------------------------------------------------------
# public validation entry points
# ---------------------------------------------------------------------------


def validate_voice_document(doc: Any, *, reject_knots_outside_render: bool = False) -> None:
    """Validate a parsed ``klattwerk.voice/v1`` document.

    Runs the JSON Schema first, then the semantic checks the schema cannot express
    (finiteness, strictly increasing knot times, the rate-dependent formant ceiling,
    strict formant ordering at every resolved time, provably infeasible perturbation
    targets).

    Parameters
    ----------
    doc
        The parsed document (plain JSON types).
    reject_knots_outside_render
        When true, additionally reject knot times outside ``[0, duration_s]`` with
        :attr:`SpecErrorCode.TRAJECTORY_TIME_OUTSIDE_RENDER`. This is **not** part of
        ``klattwerk.voice/v1`` validation — model-v1 §4.1 rule 7 makes such knots legal
        (the trajectory is simply held/interpolated over the render window) — and exists
        as an opt-in lint for fixture authors who want to be told about knots the render
        can never reach.

    Raises
    ------
    SpecError
        With the code and JSON pointer of the first problem found (document order).
    """
    if not isinstance(doc, Mapping):
        raise SpecError(
            SpecErrorCode.MALFORMED_DOCUMENT,
            "",
            f"a voice specification must be a mapping, not {type(doc).__name__}",
            doc,
        )
    error = _first_schema_error("voice-v1.schema.json", doc)
    if error is not None:
        raise error
    _check_semantics(doc, reject_knots_outside_render)


def validate_render_manifest(doc: Any) -> None:
    """Validate a parsed ``klattwerk.render-manifest/v1`` document.

    Parameters
    ----------
    doc
        The parsed manifest (plain JSON types).

    Raises
    ------
    SpecError
        With the code and JSON pointer of the first problem found. All numbers must be
        finite.
    """
    if not isinstance(doc, Mapping):
        raise SpecError(
            SpecErrorCode.MALFORMED_DOCUMENT,
            "",
            f"a render manifest must be a mapping, not {type(doc).__name__}",
            doc,
        )
    error = _first_schema_error("render-manifest-v1.schema.json", doc)
    if error is not None:
        raise error
    _check_finite(doc, "")


def validate_validation_report(doc: Any) -> None:
    """Validate a parsed ``klattwerk.validation-report/v1`` document.

    Parameters
    ----------
    doc
        The parsed report (plain JSON types).

    Raises
    ------
    SpecError
        With the code and JSON pointer of the first problem found. All numbers must be
        finite.
    """
    if not isinstance(doc, Mapping):
        raise SpecError(
            SpecErrorCode.MALFORMED_DOCUMENT,
            "",
            f"a validation report must be a mapping, not {type(doc).__name__}",
            doc,
        )
    error = _first_schema_error("validation-report-v1.schema.json", doc)
    if error is not None:
        raise error
    _check_finite(doc, "")
