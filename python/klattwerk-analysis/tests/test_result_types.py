"""Tests for the shared result vocabulary in ``klattwerk_analysis.result``."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from klattwerk_analysis.result import FrameTrack, ScalarEstimate, inconclusive


def make_estimate(**overrides) -> ScalarEstimate:
    """A valid baseline estimate, overridable per test."""
    fields = {
        "value": 123.4,
        "unit": "hz",
        "confidence": 0.9,
        "status": "ok",
        "method": "yin-v1",
        "details": {"lag_samples": 357, "note": "clean periodicity", "cmnd_min": 0.04},
    }
    fields.update(overrides)
    return ScalarEstimate(**fields)


class TestScalarEstimate:
    def test_valid_ok_estimate(self) -> None:
        est = make_estimate()
        assert est.value == pytest.approx(123.4)
        assert est.status == "ok"
        assert est.details["lag_samples"] == 357

    def test_frozen(self) -> None:
        est = make_estimate()
        with pytest.raises(AttributeError):
            est.value = 99.0  # type: ignore[misc]

    def test_inconclusive_may_carry_weak_value(self) -> None:
        est = make_estimate(status="inconclusive", value=110.0, confidence=0.2)
        assert est.value == pytest.approx(110.0)

    def test_inconclusive_may_be_valueless(self) -> None:
        est = make_estimate(status="inconclusive", value=None, confidence=0.0)
        assert est.value is None

    def test_ok_requires_value(self) -> None:
        with pytest.raises(ValueError, match="ok"):
            make_estimate(value=None)

    def test_failed_forbids_value(self) -> None:
        with pytest.raises(ValueError, match="failed"):
            make_estimate(status="failed", value=1.0)

    def test_failed_valueless_is_valid(self) -> None:
        est = make_estimate(status="failed", value=None, confidence=0.0)
        assert est.status == "failed"

    @pytest.mark.parametrize("bad", ["OK", "unknown", "", None, 1])
    def test_invalid_status_rejected(self, bad) -> None:
        with pytest.raises(ValueError, match="status"):
            make_estimate(status=bad)

    @pytest.mark.parametrize("bad", [-0.001, 1.001, math.nan, math.inf, "high", True])
    def test_invalid_confidence_rejected(self, bad) -> None:
        with pytest.raises(ValueError, match="confidence"):
            make_estimate(confidence=bad)

    @pytest.mark.parametrize("edge", [0.0, 1.0])
    def test_confidence_bounds_inclusive(self, edge: float) -> None:
        assert make_estimate(confidence=edge).confidence == edge

    @pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, "123", True])
    def test_invalid_value_rejected(self, bad) -> None:
        with pytest.raises(ValueError, match="value"):
            make_estimate(value=bad)

    @pytest.mark.parametrize("bad", ["", None, 7])
    def test_invalid_unit_rejected(self, bad) -> None:
        with pytest.raises(ValueError, match="unit"):
            make_estimate(unit=bad)

    @pytest.mark.parametrize("bad", ["", None, 7])
    def test_invalid_method_rejected(self, bad) -> None:
        with pytest.raises(ValueError, match="method"):
            make_estimate(method=bad)

    def test_details_must_be_mapping(self) -> None:
        with pytest.raises(ValueError, match="details"):
            make_estimate(details=[("k", 1)])

    def test_details_rejects_non_string_key(self) -> None:
        with pytest.raises(ValueError, match="details"):
            make_estimate(details={1: "x"})

    @pytest.mark.parametrize("bad", [None, [1, 2], {"nested": 1}, True])
    def test_details_rejects_bad_value_types(self, bad) -> None:
        with pytest.raises(ValueError, match="details"):
            make_estimate(details={"k": bad})

    def test_details_rejects_nonfinite_float(self) -> None:
        with pytest.raises(ValueError, match="finite"):
            make_estimate(details={"k": math.nan})

    def test_caller_mutation_cannot_change_estimate_details(self) -> None:
        import copy
        import dataclasses
        import pickle

        diagnostics: dict[str, float | int | str] = {"lag_samples": 357}
        estimate = make_estimate(details=diagnostics)
        diagnostics["lag_samples"] = math.nan

        assert estimate.details["lag_samples"] == 357
        assert copy.deepcopy(estimate) == estimate
        assert dataclasses.asdict(estimate)["details"] == {"lag_samples": 357}
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
            unpickled = pickle.loads(pickle.dumps(estimate, protocol=protocol))
            assert unpickled == estimate
            with pytest.raises(TypeError):
                unpickled.details["lag_samples"] = math.nan  # type: ignore[index]

        # Comparison and union operands must not receive a mutable backing dict.
        class _Probe:
            seen: object = None

            def __eq__(self, other: object) -> bool:
                self.seen = other
                return False

            def __ror__(self, other: object) -> dict[str, object]:
                self.seen = other
                return {}

        probe = _Probe()
        assert (estimate.details == probe) is False
        assert not isinstance(probe.seen, dict)
        _ = estimate.details | probe  # type: ignore[operator]
        assert not isinstance(probe.seen, dict)

        restored = json.loads(json.dumps(estimate.to_document(), allow_nan=False))
        assert restored["details"]["lag_samples"] == 357

    def test_to_document_json_round_trip(self) -> None:
        est = make_estimate()
        doc = est.to_document()
        restored = json.loads(json.dumps(doc))
        assert restored == doc
        assert restored["value"] == pytest.approx(123.4)
        assert restored["unit"] == "hz"
        assert restored["confidence"] == pytest.approx(0.9)
        assert restored["status"] == "ok"
        assert restored["method"] == "yin-v1"
        assert restored["details"]["note"] == "clean periodicity"

    def test_to_document_none_value_survives_json(self) -> None:
        doc = make_estimate(status="inconclusive", value=None, confidence=0.0).to_document()
        assert json.loads(json.dumps(doc))["value"] is None

    def test_to_document_returns_independent_details_copy(self) -> None:
        est = make_estimate()
        doc = est.to_document()
        doc["details"]["injected"] = 1
        assert "injected" not in est.details


class TestInconclusiveHelper:
    def test_builds_valueless_zero_confidence_estimate(self) -> None:
        est = inconclusive("hz", "yin-v1", "signal is silence")
        assert est.value is None
        assert est.confidence == 0.0
        assert est.status == "inconclusive"
        assert est.unit == "hz"
        assert est.method == "yin-v1"
        assert est.details["reason"] == "signal is silence"

    def test_extra_details_are_recorded(self) -> None:
        est = inconclusive("hz", "yin-v1", "too short", n_samples=100, rms=0.001)
        assert est.details["n_samples"] == 100
        assert est.details["rms"] == pytest.approx(0.001)
        assert est.details["reason"] == "too short"

    def test_result_is_json_ready(self) -> None:
        doc = inconclusive("db", "hnr-v1", "noise-only", snr_db=-3.0).to_document()
        assert json.loads(json.dumps(doc)) == doc


def make_track(
    times=(0.01, 0.02, 0.03, 0.04),
    values=(100.0, 101.0, np.nan, 99.0),
    confidence=(0.9, 0.8, 0.1, 0.4),
) -> FrameTrack:
    return FrameTrack(
        times_s=np.asarray(times, dtype=np.float64),
        values=np.asarray(values, dtype=np.float64),
        confidence=np.asarray(confidence, dtype=np.float64),
    )


class TestFrameTrackValidation:
    def test_valid_track(self) -> None:
        track = make_track()
        assert track.times_s.dtype == np.float64
        assert track.values.size == 4

    def test_arrays_are_read_only_copies(self) -> None:
        source = np.array([0.01, 0.02], dtype=np.float64)
        track = FrameTrack(
            times_s=source,
            values=np.array([1.0, 2.0]),
            confidence=np.array([1.0, 1.0]),
        )
        with pytest.raises(ValueError, match="read-only"):
            track.values[0] = 5.0
        source[0] = 99.0  # mutating the caller's array must not reach the track
        assert track.times_s[0] == pytest.approx(0.01)

    def test_length_mismatch_rejected(self) -> None:
        with pytest.raises(ValueError, match="length"):
            make_track(values=(1.0, 2.0))

    def test_confidence_length_mismatch_rejected(self) -> None:
        with pytest.raises(ValueError, match="length"):
            make_track(confidence=(0.5,))

    def test_non_1d_rejected(self) -> None:
        with pytest.raises(ValueError, match="1-D"):
            FrameTrack(
                times_s=np.zeros((2, 2)),
                values=np.zeros((2, 2)),
                confidence=np.zeros((2, 2)),
            )

    @pytest.mark.parametrize(
        "times",
        [(0.02, 0.01, 0.03, 0.04), (0.01, 0.01, 0.02, 0.03)],
        ids=["descending-pair", "duplicate-time"],
    )
    def test_non_ascending_times_rejected(self, times) -> None:
        with pytest.raises(ValueError, match="ascending"):
            make_track(times=times)

    def test_nonfinite_times_rejected(self) -> None:
        with pytest.raises(ValueError, match="times_s"):
            make_track(times=(0.01, np.nan, 0.03, 0.04))

    def test_infinite_values_rejected(self) -> None:
        with pytest.raises(ValueError, match="values"):
            make_track(values=(1.0, np.inf, 2.0, 3.0))

    @pytest.mark.parametrize("bad", [-0.1, 1.1, np.nan])
    def test_out_of_range_confidence_rejected(self, bad) -> None:
        with pytest.raises(ValueError, match="confidence"):
            make_track(confidence=(0.5, bad, 0.5, 0.5))

    def test_empty_track_is_legal(self) -> None:
        track = make_track(times=(), values=(), confidence=())
        assert track.times_s.size == 0


class TestFrameTrackVoicedFraction:
    def test_counts_confident_finite_frames(self) -> None:
        # Frames: (0.9, finite) yes; (0.8, finite) yes; (0.1, nan) no; (0.4, finite) no.
        assert make_track().voiced_fraction() == pytest.approx(0.5)

    def test_threshold_is_inclusive(self) -> None:
        track = make_track(confidence=(0.5, 0.5, 0.5, 0.5))
        # The NaN frame is excluded even at confidence 0.5.
        assert track.voiced_fraction(threshold=0.5) == pytest.approx(0.75)

    def test_custom_threshold(self) -> None:
        assert make_track().voiced_fraction(threshold=0.85) == pytest.approx(0.25)

    def test_zero_threshold_still_excludes_nan(self) -> None:
        assert make_track().voiced_fraction(threshold=0.0) == pytest.approx(0.75)

    def test_empty_track_returns_zero(self) -> None:
        assert make_track(times=(), values=(), confidence=()).voiced_fraction() == 0.0


class TestFrameTrackSummarize:
    def test_median_and_mean_confidence_over_confident_frames(self) -> None:
        track = make_track(
            values=(100.0, 300.0, 102.0, 99.0),
            confidence=(0.9, 0.3, 0.8, 0.7),
        )
        summary = track.summarize()
        assert summary is not None
        median, mean_conf = summary
        # The 300.0 outlier is below threshold; median over (100, 102, 99) = 100.
        assert median == pytest.approx(100.0)
        assert mean_conf == pytest.approx((0.9 + 0.8 + 0.7) / 3)

    def test_nan_values_never_contribute(self) -> None:
        track = make_track(
            values=(np.nan, np.nan, 50.0, np.nan),
            confidence=(0.9, 0.9, 0.9, 0.9),
        )
        assert track.summarize() == (pytest.approx(50.0), pytest.approx(0.9))

    def test_none_when_no_confident_frame(self) -> None:
        track = make_track(confidence=(0.1, 0.2, 0.3, 0.49))
        assert track.summarize() is None

    def test_none_when_confident_frames_all_nan(self) -> None:
        track = make_track(
            values=(np.nan, np.nan, np.nan, np.nan),
            confidence=(0.9, 0.9, 0.9, 0.9),
        )
        assert track.summarize() is None

    def test_none_on_empty_track(self) -> None:
        assert make_track(times=(), values=(), confidence=()).summarize() is None
