"""Schema and semantic validation tests for the specification layer.

Covers: the section 5.1 authoring example round-tripping through load, model, and
canonical form; every ``SpecErrorCode`` being reachable from at least one crafted
document; the render-manifest and validation-report schemas accepting complete examples
and rejecting shape violations; and ``Trajectory.evaluate`` boundary semantics.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import jsonschema
import numpy as np
import pytest
import yaml

from klattwerk.spec import (
    SpecError,
    SpecErrorCode,
    Trajectory,
    canonicalize,
    load_voice_spec,
    render_manifest_schema,
    validate_render_manifest,
    validate_validation_report,
    validate_voice_document,
    validation_report_schema,
    voice_schema,
)

EXAMPLE_YAML = """
schema_version: "klattwerk.voice/v1"
model_version: "cascade-klatt-v1"

render:
  sample_rate_hz: 48000
  duration_s: 1.000
  source_oversample_factor: 8
  seed: 7819304821
  output_gain_db: -12.0
  headroom_policy: error

source:
  f0_hz:
    interpolation: linear
    points:
      - [0.000, 120.0]
      - [1.000, 120.0]

  open_quotient:
    interpolation: linear
    points:
      - [0.000, 0.60]

  tilt_db_at_3khz: 12.0
  voicing_gain_db: -6.0
  aspiration_gain_db: -36.0

  jitter:
    metric: local
    target_pct: 0.40
    distribution: uniform
    max_period_deviation_pct: 3.0

  shimmer:
    metric: local
    target_pct: 2.00
    distribution: log_uniform
    max_amplitude_deviation_pct: 12.0

  flutter:
    model: klatt_1990_three_sine
    amount_pct: 5.0

tract:
  topology: cascade
  oral_formants:
    - frequency_hz: 700.0
      bandwidth_hz: 80.0
    - frequency_hz: 1220.0
      bandwidth_hz: 90.0
    - frequency_hz: 2600.0
      bandwidth_hz: 120.0
    - frequency_hz: 3500.0
      bandwidth_hz: 180.0
    - frequency_hz: 4500.0
      bandwidth_hz: 250.0

analysis_request:
  profile: "mvp-voice-safe-v1"
  expected_voice_range: "general_50_500_hz"
"""


def example_doc() -> dict[str, Any]:
    return yaml.safe_load(EXAMPLE_YAML)


def reject(doc: Any, **kwargs: Any) -> SpecError:
    with pytest.raises(SpecError) as info:
        validate_voice_document(doc, **kwargs)
    return info.value


# ---------------------------------------------------------------------------
# schema files and the authoring example
# ---------------------------------------------------------------------------


def test_all_three_schemas_are_valid_draft_2020_12() -> None:
    for schema in (voice_schema(), render_manifest_schema(), validation_report_schema()):
        jsonschema.Draft202012Validator.check_schema(schema)


def test_schema_identifiers_are_frozen() -> None:
    assert voice_schema()["$id"] == "klattwerk.voice/v1"
    assert render_manifest_schema()["$id"] == "klattwerk.render-manifest/v1"
    assert validation_report_schema()["$id"] == "klattwerk.validation-report/v1"


def test_authoring_example_validates() -> None:
    validate_voice_document(example_doc())


def test_authoring_example_roundtrips_through_the_model() -> None:
    spec = load_voice_spec(EXAMPLE_YAML)
    assert spec.schema_version == "klattwerk.voice/v1"
    assert spec.model_version == "cascade-klatt-v1"
    assert spec.render.sample_rate_hz == 48000
    assert spec.render.seed == 7819304821
    assert spec.source.f0_hz.times_s == (0.0, 1.0)
    assert spec.source.f0_hz.values == (120.0, 120.0)
    assert spec.source.jitter.target_pct == 0.40
    assert spec.source.shimmer.distribution == "log_uniform"
    assert spec.source.flutter.amount_pct == 5.0
    assert len(spec.tract.oral_formants) == 5
    assert spec.tract.oral_formants[1].frequency_hz.values == (1220.0,)
    assert spec.analysis_request is not None
    assert spec.analysis_request.profile == "mvp-voice-safe-v1"

    # The resolved document is itself valid and hashes identically to the source.
    resolved = spec.to_document()
    validate_voice_document(resolved)
    assert canonicalize(resolved) == canonicalize(example_doc())


def test_schema_defaults_match_the_resolver() -> None:
    """The JSON Schema's default keywords and canonical.py's resolver must agree."""
    schema = voice_schema()
    render_props = schema["properties"]["render"]["properties"]
    assert render_props["sample_rate_hz"]["default"] == 48000
    assert render_props["source_oversample_factor"]["default"] == 8
    assert render_props["headroom_policy"]["default"] == "error"

    source_props = schema["properties"]["source"]["properties"]
    jitter_props = source_props["jitter"]["properties"]
    assert jitter_props["metric"]["default"] == "local"
    assert jitter_props["target_pct"]["default"] == 0.0
    assert jitter_props["distribution"]["default"] == "uniform"
    assert jitter_props["max_period_deviation_pct"]["default"] == 5.0
    shimmer_props = source_props["shimmer"]["properties"]
    assert shimmer_props["distribution"]["default"] == "log_uniform"
    assert shimmer_props["max_amplitude_deviation_pct"]["default"] == 20.0
    flutter_props = source_props["flutter"]["properties"]
    assert flutter_props["model"]["default"] == "klatt_1990_three_sine"
    assert flutter_props["amount_pct"]["default"] == 0.0

    minimal = {
        "schema_version": "klattwerk.voice/v1",
        "model_version": "cascade-klatt-v1",
        "render": {"duration_s": 0.5, "seed": 1},
        "source": {"f0_hz": 120.0, "open_quotient": 0.6},
        "tract": {
            "oral_formants": [
                {"frequency_hz": 700.0, "bandwidth_hz": 80.0},
                {"frequency_hz": 1220.0, "bandwidth_hz": 90.0},
                {"frequency_hz": 2600.0, "bandwidth_hz": 120.0},
                {"frequency_hz": 3500.0, "bandwidth_hz": 180.0},
                {"frequency_hz": 4500.0, "bandwidth_hz": 250.0},
            ]
        },
    }
    spec = load_voice_spec(json.dumps(minimal))
    assert spec.render.sample_rate_hz == 48000
    assert spec.render.source_oversample_factor == 8
    assert spec.render.headroom_policy == "error"
    assert spec.render.output_gain_db.values == (0.0,)
    assert spec.source.tilt_db_at_3khz.values == (0.0,)
    assert spec.source.voicing_gain_db.values == (0.0,)
    assert spec.source.aspiration_gain_db.values == (-120.0,)
    assert spec.source.jitter.target_pct == 0.0
    assert spec.source.jitter.max_period_deviation_pct == 5.0
    assert spec.source.shimmer.target_pct == 0.0
    assert spec.source.shimmer.max_amplitude_deviation_pct == 20.0
    assert spec.source.flutter.amount_pct == 0.0
    assert spec.tract.topology == "cascade"
    assert spec.analysis_request is None


# ---------------------------------------------------------------------------
# every error code is reachable from a crafted document
# ---------------------------------------------------------------------------


def test_unknown_field_is_rejected_with_pointer() -> None:
    doc = example_doc()
    doc["source"]["voicng_gain_db"] = -6.0  # misspelled control: the scientific hazard
    error = reject(doc)
    assert error.code is SpecErrorCode.UNKNOWN_FIELD
    assert error.pointer == "/source/voicng_gain_db"
    assert error.value == -6.0


def test_missing_required_field() -> None:
    doc = example_doc()
    del doc["render"]["duration_s"]
    error = reject(doc)
    assert error.code is SpecErrorCode.MISSING_REQUIRED_FIELD
    assert error.pointer == "/render/duration_s"


def test_out_of_range_scalar_trajectory_value() -> None:
    doc = example_doc()
    doc["source"]["f0_hz"] = 700.0  # envelope is 50–500 Hz
    error = reject(doc)
    assert error.code is SpecErrorCode.VALUE_OUT_OF_RANGE
    assert error.pointer == "/source/f0_hz"


def test_out_of_range_plain_field() -> None:
    doc = example_doc()
    doc["render"]["duration_s"] = 120.0  # envelope is 0.05–60 s
    error = reject(doc)
    assert error.code is SpecErrorCode.VALUE_OUT_OF_RANGE
    assert error.pointer == "/render/duration_s"


def test_nonfinite_nan_slips_past_bounds_but_not_semantics() -> None:
    # NaN passes every JSON Schema bound (all comparisons are false), so this exercises
    # the mandatory semantic finiteness walk.
    doc = example_doc()
    doc["source"]["f0_hz"] = float("nan")
    error = reject(doc)
    assert error.code is SpecErrorCode.NONFINITE_VALUE
    assert error.pointer == "/source/f0_hz"


def test_nonfinite_infinity_is_reported_as_nonfinite_not_out_of_range() -> None:
    doc = example_doc()
    doc["source"]["f0_hz"] = float("inf")
    error = reject(doc)
    assert error.code is SpecErrorCode.NONFINITE_VALUE


def test_nonfinite_knot_time() -> None:
    doc = example_doc()
    doc["source"]["f0_hz"] = {
        "interpolation": "linear",
        "points": [[0.0, 120.0], [float("nan"), 130.0]],
    }
    error = reject(doc)
    assert error.code is SpecErrorCode.NONFINITE_VALUE
    assert error.pointer == "/source/f0_hz/points/1/0"


def test_wrong_type() -> None:
    doc = example_doc()
    doc["render"]["duration_s"] = "one second"
    error = reject(doc)
    assert error.code is SpecErrorCode.WRONG_TYPE


def test_formant_ordering_violation() -> None:
    doc = example_doc()
    doc["tract"]["oral_formants"][0]["frequency_hz"] = 1300.0  # F1 above F2 = 1220
    error = reject(doc)
    assert error.code is SpecErrorCode.FORMANT_ORDERING_VIOLATION
    assert error.pointer == "/tract/oral_formants/1/frequency_hz"


def test_formant_ordering_violation_from_crossing_trajectories() -> None:
    # Ordered at t = 0, crossing before t = 1: the check must look at resolved times,
    # not only at authoring order.
    doc = example_doc()
    doc["tract"]["oral_formants"][0]["frequency_hz"] = {
        "interpolation": "linear",
        "points": [[0.0, 700.0], [1.0, 1500.0]],
    }
    error = reject(doc)
    assert error.code is SpecErrorCode.FORMANT_ORDERING_VIOLATION


def test_formant_above_rate_dependent_ceiling() -> None:
    # 20000 Hz passes the static schema bound (21600 = 0.45 x 48000) but violates the
    # 44.1 kHz ceiling of 19845 Hz.
    doc = example_doc()
    doc["render"]["sample_rate_hz"] = 44100
    doc["tract"]["oral_formants"][4]["frequency_hz"] = 20000.0
    error = reject(doc)
    assert error.code is SpecErrorCode.FORMANT_ABOVE_NYQUIST
    assert error.pointer == "/tract/oral_formants/4/frequency_hz"


def test_nonpositive_bandwidth() -> None:
    doc = example_doc()
    doc["tract"]["oral_formants"][2]["bandwidth_hz"] = -5.0
    error = reject(doc)
    assert error.code is SpecErrorCode.NONPOSITIVE_BANDWIDTH


def test_small_positive_bandwidth_is_merely_out_of_range() -> None:
    doc = example_doc()
    doc["tract"]["oral_formants"][2]["bandwidth_hz"] = 5.0  # positive, below envelope
    error = reject(doc)
    assert error.code is SpecErrorCode.VALUE_OUT_OF_RANGE


def test_trajectory_times_not_strictly_increasing() -> None:
    doc = example_doc()
    doc["source"]["f0_hz"]["points"] = [[0.0, 120.0], [0.0, 130.0]]
    error = reject(doc)
    assert error.code is SpecErrorCode.TRAJECTORY_TIMES_NOT_INCREASING
    assert error.pointer == "/source/f0_hz/points/1/0"


def test_knots_outside_render_are_legal_by_default() -> None:
    # model-v1 §4.1 rule 7: knot times outside [0, duration_s] are legal.
    doc = example_doc()
    doc["source"]["f0_hz"]["points"] = [[0.0, 120.0], [5.0, 130.0]]
    validate_voice_document(doc)


def test_knots_outside_render_rejected_under_strict_lint() -> None:
    doc = example_doc()
    doc["source"]["f0_hz"]["points"] = [[0.0, 120.0], [5.0, 130.0]]
    error = reject(doc, reject_knots_outside_render=True)
    assert error.code is SpecErrorCode.TRAJECTORY_TIME_OUTSIDE_RENDER
    assert error.pointer == "/source/f0_hz/points/1/0"
    assert error.value == 5.0


def test_empty_trajectory() -> None:
    doc = example_doc()
    doc["source"]["f0_hz"] = {"interpolation": "linear", "points": []}
    error = reject(doc)
    assert error.code is SpecErrorCode.EMPTY_TRAJECTORY


def test_unsupported_sample_rate() -> None:
    doc = example_doc()
    doc["render"]["sample_rate_hz"] = 22050
    error = reject(doc)
    assert error.code is SpecErrorCode.UNSUPPORTED_SAMPLE_RATE


def test_unsupported_schema_version() -> None:
    doc = example_doc()
    doc["schema_version"] = "klattwerk.voice/v0"
    error = reject(doc)
    assert error.code is SpecErrorCode.UNSUPPORTED_SCHEMA_VERSION


def test_unsupported_model_version() -> None:
    doc = example_doc()
    doc["model_version"] = "cascade-klatt-v2"
    error = reject(doc)
    assert error.code is SpecErrorCode.UNSUPPORTED_MODEL_VERSION


def test_unsupported_interpolation_mode_step() -> None:
    # model-v1 §4.1 rule 6: no step mode exists; a document requesting one is rejected.
    doc = example_doc()
    doc["source"]["f0_hz"]["interpolation"] = "step"
    error = reject(doc)
    assert error.code is SpecErrorCode.UNSUPPORTED_INTERPOLATION_MODE
    assert error.pointer == "/source/f0_hz/interpolation"


def test_infeasible_jitter_target() -> None:
    # Local jitter of a mean-one multiplier sequence cannot exceed twice the deviation
    # bound; 4% against a 1% bound is provably unreachable for a stationary baseline
    # with no flutter (the example's 5% flutter would defer the check to the solver).
    doc = example_doc()
    doc["source"]["jitter"] = {"target_pct": 4.0, "max_period_deviation_pct": 1.0}
    del doc["source"]["flutter"]  # default amount_pct is 0
    error = reject(doc)
    assert error.code is SpecErrorCode.INFEASIBLE_PERTURBATION_TARGET
    assert error.pointer == "/source/jitter/target_pct"


def test_jitter_static_infeasibility_defers_to_solver_when_baseline_moves() -> None:
    # With a moving baseline the realized periods also carry the F0 contour, so the
    # 2 x bound does not apply statically; feasibility belongs to the render-time solver.
    doc = example_doc()
    doc["source"]["jitter"] = {"target_pct": 4.0, "max_period_deviation_pct": 1.0}
    del doc["source"]["flutter"]  # isolate the moving-baseline condition
    doc["source"]["f0_hz"] = {
        "interpolation": "linear",
        "points": [[0.0, 100.0], [1.0, 200.0]],
    }
    validate_voice_document(doc)

    # Nonzero flutter alone must likewise defer to the solver.
    doc = example_doc()
    doc["source"]["jitter"] = {"target_pct": 4.0, "max_period_deviation_pct": 1.0}
    validate_voice_document(doc)  # example flutter amount_pct is 5.0


def test_infeasible_shimmer_target() -> None:
    doc = example_doc()
    doc["source"]["shimmer"] = {"target_pct": 10.0, "max_amplitude_deviation_pct": 2.0}
    error = reject(doc)
    assert error.code is SpecErrorCode.INFEASIBLE_PERTURBATION_TARGET
    assert error.pointer == "/source/shimmer/target_pct"


def test_malformed_document_text() -> None:
    with pytest.raises(SpecError) as info:
        load_voice_spec("{unclosed")
    assert info.value.code is SpecErrorCode.MALFORMED_DOCUMENT


def test_non_mapping_document() -> None:
    with pytest.raises(SpecError) as info:
        load_voice_spec("just a scalar string")
    assert info.value.code is SpecErrorCode.MALFORMED_DOCUMENT
    error = reject(["not", "a", "mapping"])
    assert error.code is SpecErrorCode.MALFORMED_DOCUMENT


def test_every_error_code_has_a_reachability_test() -> None:
    """Every declared code appears in an assertion in this module."""
    import pathlib

    text = pathlib.Path(__file__).read_text(encoding="utf-8")
    for code in SpecErrorCode:
        assert f"SpecErrorCode.{code.name}" in text, f"no reachability test for {code.name}"


def test_spec_error_carries_structure_and_serializes() -> None:
    doc = example_doc()
    doc["source"]["f0_hz"] = float("nan")
    error = reject(doc)
    payload = error.to_dict()
    assert payload["code"] == "nonfinite_value"
    assert payload["pointer"] == "/source/f0_hz"
    json.dumps(payload)  # the envelope always serializes, even for a NaN value
    assert "nonfinite_value" in str(error)


# ---------------------------------------------------------------------------
# Trajectory.evaluate boundary semantics
# ---------------------------------------------------------------------------


def test_evaluate_holds_before_first_knot() -> None:
    trajectory = Trajectory(times_s=(0.2, 0.6), values=(100.0, 200.0))
    assert trajectory.evaluate([-1.0, 0.0, 0.1]).tolist() == [100.0, 100.0, 100.0]


def test_evaluate_holds_after_last_knot() -> None:
    trajectory = Trajectory(times_s=(0.2, 0.6), values=(100.0, 200.0))
    assert trajectory.evaluate([0.6, 0.9, 100.0]).tolist() == [200.0, 200.0, 200.0]


def test_evaluate_exactly_on_knot_returns_knot_value() -> None:
    trajectory = Trajectory(times_s=(0.2, 0.6, 0.8), values=(100.0, 200.0, 50.0))
    assert trajectory.evaluate([0.2, 0.6, 0.8]).tolist() == [100.0, 200.0, 50.0]


def test_evaluate_is_linear_between_knots() -> None:
    trajectory = Trajectory(times_s=(0.2, 0.6), values=(100.0, 200.0))
    result = trajectory.evaluate([0.3, 0.4, 0.5])
    np.testing.assert_allclose(result, [125.0, 150.0, 175.0], rtol=0, atol=1e-12)


def test_evaluate_single_knot_is_constant_everywhere() -> None:
    trajectory = Trajectory(times_s=(0.5,), values=(42.0,))
    assert trajectory.evaluate([-1.0, 0.0, 0.5, 2.0]).tolist() == [42.0] * 4


def test_evaluate_scalar_input() -> None:
    trajectory = Trajectory(times_s=(0.0, 1.0), values=(0.0, 10.0))
    assert float(trajectory.evaluate(0.25)) == 2.5


def test_trajectory_constructor_defends_its_invariants() -> None:
    with pytest.raises(SpecError) as info:
        Trajectory(times_s=(), values=())
    assert info.value.code is SpecErrorCode.EMPTY_TRAJECTORY
    with pytest.raises(SpecError) as info:
        Trajectory(times_s=(0.5, 0.5), values=(1.0, 2.0))
    assert info.value.code is SpecErrorCode.TRAJECTORY_TIMES_NOT_INCREASING
    with pytest.raises(SpecError) as info:
        Trajectory(times_s=(0.0,), values=(1.0,), interpolation="step")
    assert info.value.code is SpecErrorCode.UNSUPPORTED_INTERPOLATION_MODE
    with pytest.raises(SpecError) as info:
        Trajectory(times_s=(0.0, float("inf")), values=(1.0, 2.0))
    assert info.value.code is SpecErrorCode.NONFINITE_VALUE


# ---------------------------------------------------------------------------
# render-manifest and validation-report schemas
# ---------------------------------------------------------------------------


def _trajectory_doc(value: float) -> dict[str, Any]:
    return {"interpolation": "linear", "points": [[0.0, value]]}


def manifest_example() -> dict[str, Any]:
    stream = {
        "initial_state": [
            "9f86d081884c7d65",
            "a495991b7852b855",
            "0123456789abcdef",
            "fedcba9876543210",
        ],
        "values_consumed": 48000,
    }
    return {
        "manifest_version": "klattwerk.render-manifest/v1",
        "schema_version": "klattwerk.voice/v1",
        "model_version": "cascade-klatt-v1",
        "render": {
            "sample_rate_hz": 48000,
            "duration_s": 1.0,
            "source_oversample_factor": 8,
            "seed": 7819304821,
            "headroom_policy": "error",
            "n_output_samples": 48000,
            "block_length_samples": 8,
            "evaluation_path": "block",
        },
        "renderer": {"version": "0.1.0", "git_commit": "50fcd4d" + "0" * 33},
        "environment": {
            "interpreter": "CPython",
            "interpreter_version": "3.14.0",
            "platform": "macOS-15-arm64",
            "machine": "arm64",
            "dependency_lock_sha256": "a" * 64,
            "threading_policy": "single-thread",
        },
        "prng": {
            "algorithm": "xoshiro256**",
            "domain_string": "klattwerk-rng-stream-v1",
            "streams": {
                "aspiration": stream,
                "jitter": {**stream, "values_consumed": 121},
                "shimmer": {**stream, "values_consumed": 121},
            },
        },
        "decimator": {
            "design": "kaiser-fir-105db-v1",
            "taps": 1083,
            "group_delay_os_samples": 541,
            "coefficient_sha256": "b" * 64,
        },
        "resolved_trajectories": {
            "f0_hz": _trajectory_doc(120.0),
            "open_quotient": _trajectory_doc(0.6),
            "tilt_db_at_3khz": _trajectory_doc(12.0),
            "voicing_gain_db": _trajectory_doc(-6.0),
            "aspiration_gain_db": _trajectory_doc(-36.0),
            "output_gain_db": _trajectory_doc(-12.0),
            "oral_formants": [
                {
                    "frequency_hz": _trajectory_doc(f),
                    "bandwidth_hz": _trajectory_doc(b),
                }
                for f, b in [
                    (700.0, 80.0),
                    (1220.0, 90.0),
                    (2600.0, 120.0),
                    (3500.0, 180.0),
                    (4500.0, 250.0),
                ]
            ],
        },
        "hashes": {"input_spec_sha256": "c" * 64, "wav_sha256": "d" * 64},
        "levels": {
            "peak": 0.31,
            "true_peak": 0.32,
            "rms_full": 0.061,
            "rms_steady_state": 0.072,
            "steady_state_region_s": [0.2, 0.8],
            "dc_offset": 1.2e-06,
            "clipped_sample_count": 0,
            "nonfinite_sample_count": 0,
            "initial_trimmed_delay_os_samples": 541,
            "trailing_guard_os_samples": 541,
        },
        "perturbation": {
            "realization_region_s": [0.0, 1.0],
            "n_target_cycles": 120,
            "guard_cycle_count": 2,
            "fixed_point_iterations": 1,
            "jitter": {
                "target_pct": 0.4,
                "centering_constant": 0.0123,
                "solved_scale": 0.0051,
                "achieved_pct": 0.4,
            },
            "shimmer": {
                "target_pct": 2.0,
                "centering_constant": -0.02,
                "normalization_factor": 1.0002,
                "solved_scale": 0.017,
                "achieved_pct": 2.0,
                "mean_multiplier_error": 3.0e-16,
            },
        },
    }


def report_example() -> dict[str, Any]:
    return {
        "report_version": "klattwerk.validation-report/v1",
        "profile_id": "mvp-voice-safe-v1",
        "hashes": {
            "input_spec_sha256": "c" * 64,
            "wav_sha256": "d" * 64,
            "manifest_sha256": "e" * 64,
            "analysis_sha256": "f" * 64,
            "analysis_profile_sha256": "a" * 64,
        },
        "software": {
            "renderer_version": "0.1.0",
            "analyzer_version": "0.1.0",
            "validator_version": "0.1.0",
            "schema_version": "klattwerk.voice/v1",
            "model_version": "cascade-klatt-v1",
            "profile_version": "mvp-safe-tolerances-v1",
        },
        "environment": {
            "interpreter": "CPython",
            "interpreter_version": "3.14.0",
            "platform": "macOS-15-arm64",
            "machine": "arm64",
            "created_utc": "2026-08-02T12:00:00Z",
        },
        "warnings": ["4 cycles rejected by the boundary matcher (3.3%)"],
        "artifacts": [
            {
                "path": "report.md",
                "description": "Human-readable conformance report",
                "media_type": "text/markdown",
                "sha256": "1" * 64,
            }
        ],
        "results": [
            {
                "metric": "formant_frequency_f2_hz",
                "scope": "blind_final_waveform",
                "target": 1220.0,
                "estimate": 1207.4,
                "error": -12.6,
                "tolerance": {
                    "absolute_hz": 20.0,
                    "relative_pct": 2.0,
                    "combination": "max",
                },
                "status": "pass",
                "confidence": 0.94,
                "method": "burg_lpc_tracker_v1",
                "analysis_region_s": [0.2, 0.8],
                "settings_id": "formant-general-v1",
                "identifiability": "conditional",
                "notes": [],
            },
            {
                "metric": "shimmer_local_pct",
                "scope": "blind_final_waveform",
                "target": 2.0,
                "estimate": None,
                "error": None,
                "tolerance": {"absolute": 0.5, "combination": "max"},
                "status": "inconclusive",
                "confidence": None,
                "method": "cycle_amplitude_matcher_v1",
                "analysis_region_s": [0.2, 0.8],
                "settings_id": "perturbation-general-v1",
                "identifiability": "conditional",
                "notes": ["too few accepted cycles for a reliable estimate"],
            },
        ],
    }


def test_manifest_example_validates() -> None:
    validate_render_manifest(manifest_example())


def test_manifest_zero_target_perturbation_records_may_be_null() -> None:
    doc = manifest_example()
    doc["perturbation"]["jitter"] = None
    doc["perturbation"]["shimmer"] = None
    validate_render_manifest(doc)


def test_manifest_rejects_unknown_field() -> None:
    doc = manifest_example()
    doc["extra"] = 1
    with pytest.raises(SpecError) as info:
        validate_render_manifest(doc)
    assert info.value.code is SpecErrorCode.UNKNOWN_FIELD


def test_manifest_rejects_missing_stream() -> None:
    doc = manifest_example()
    del doc["prng"]["streams"]["shimmer"]
    with pytest.raises(SpecError) as info:
        validate_render_manifest(doc)
    assert info.value.code is SpecErrorCode.MISSING_REQUIRED_FIELD


def test_manifest_rejects_wrong_domain_string() -> None:
    doc = manifest_example()
    doc["prng"]["domain_string"] = "some-other-domain"
    with pytest.raises(SpecError):
        validate_render_manifest(doc)


def test_manifest_rejects_malformed_state_word() -> None:
    doc = manifest_example()
    doc["prng"]["streams"]["jitter"]["initial_state"][0] = "xyz"
    with pytest.raises(SpecError):
        validate_render_manifest(doc)


def test_manifest_rejects_commit_with_trailing_newline() -> None:
    doc = manifest_example()
    doc["renderer"]["git_commit"] = "1234abc\n"
    with pytest.raises(SpecError) as info:
        validate_render_manifest(doc)
    assert info.value.pointer == "/renderer/git_commit"


def test_report_example_validates() -> None:
    validate_validation_report(report_example())


def test_report_rejects_invalid_status() -> None:
    doc = report_example()
    doc["results"][0]["status"] = "maybe"
    with pytest.raises(SpecError):
        validate_validation_report(doc)


def test_report_rejects_tolerance_without_a_bound() -> None:
    doc = report_example()
    doc["results"][0]["tolerance"] = {"combination": "max"}  # no bound at all
    with pytest.raises(SpecError):
        validate_validation_report(doc)


def test_report_rejects_unknown_result_field() -> None:
    doc = report_example()
    doc["results"][0]["targe"] = 1220.0
    with pytest.raises(SpecError) as info:
        validate_validation_report(doc)
    assert info.value.code is SpecErrorCode.UNKNOWN_FIELD


def test_report_confidence_must_be_in_unit_interval() -> None:
    doc = report_example()
    doc["results"][0]["confidence"] = 1.5
    with pytest.raises(SpecError) as info:
        validate_validation_report(doc)
    assert info.value.code is SpecErrorCode.VALUE_OUT_OF_RANGE


def test_validation_does_not_mutate_the_document() -> None:
    doc = example_doc()
    snapshot = copy.deepcopy(doc)
    validate_voice_document(doc)
    assert doc == snapshot
