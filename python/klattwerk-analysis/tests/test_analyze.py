"""End-to-end tests of the orchestrator and the analysis.json contract.

The voiced test signal is built inline — a pulse train through independent
scipy resonators plus light noise — so nothing here depends on any synthesis
code outside this package.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scipy import signal as sps

from klattwerk_analysis import AnalysisProfile, AnalysisResult, analyze

_FS = 44100
_TRUE_F0_HZ = 140.0  # period = 44100 / 140 = 315 samples exactly
_TRUE_FORMANTS_HZ = ((600.0, 80.0), (1200.0, 100.0), (2600.0, 140.0))


def _voiced_signal(duration_s: float = 1.0, noise_rms: float = 5e-4, seed: int = 7) -> np.ndarray:
    """Pulse train through a resonator cascade with light additive noise."""
    n = round(duration_s * _FS)
    period = round(_FS / _TRUE_F0_HZ)
    excitation = np.zeros(n, dtype=np.float64)
    excitation[np.arange(0, n, period)] = 1.0

    x = excitation
    for frequency, bandwidth in _TRUE_FORMANTS_HZ:
        r = math.exp(-math.pi * bandwidth / _FS)
        theta = 2.0 * math.pi * frequency / _FS
        b = [1.0 - r]
        a = [1.0, -2.0 * r * math.cos(theta), r * r]
        x = sps.lfilter(b, a, x)

    x = 0.5 * x / float(np.max(np.abs(x)))
    rng = np.random.default_rng(seed)
    x = x + noise_rms * rng.standard_normal(n)
    return x


def _pulse_train(f0_hz: float, duration_s: float = 1.0) -> np.ndarray:
    x = np.zeros(round(duration_s * _FS), dtype=np.float64)
    x[:: round(_FS / f0_hz)] = 0.5
    return x


def _noise_signal(duration_s: float = 1.0, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 0.1 * rng.standard_normal(round(duration_s * _FS))


@pytest.fixture(scope="module")
def voiced_result() -> AnalysisResult:
    return analyze(_voiced_signal(), _FS)


@pytest.fixture(scope="module")
def noise_result() -> AnalysisResult:
    return analyze(_noise_signal(), _FS)


class TestVoicedEndToEnd:
    def test_integrity_ok(self, voiced_result: AnalysisResult) -> None:
        assert voiced_result.integrity.status == "ok"

    def test_f0_ok_and_near_truth(self, voiced_result: AnalysisResult) -> None:
        assert voiced_result.f0.status == "ok"
        assert voiced_result.f0.value == pytest.approx(_TRUE_F0_HZ, rel=0.02)
        assert voiced_result.f0_voiced_fraction > 0.5

    def test_perturbation_ok_and_small(self, voiced_result: AnalysisResult) -> None:
        jitter = voiced_result.jitter_local_pct
        shimmer = voiced_result.shimmer_local_pct
        assert jitter.status == "ok"
        assert shimmer.status == "ok"
        assert jitter.unit == shimmer.unit == "percent"
        # The constructed train is metronomic; measured perturbation is noise floor.
        assert jitter.value is not None and jitter.value < 1.0
        assert shimmer.value is not None and shimmer.value < 5.0

    def test_hnr_ok_and_high(self, voiced_result: AnalysisResult) -> None:
        hnr = voiced_result.hnr_db
        assert hnr.status == "ok"
        assert hnr.unit == "db"
        assert hnr.value is not None and hnr.value > 15.0

    def test_formants_present_and_first_near_truth(self, voiced_result: AnalysisResult) -> None:
        formants = voiced_result.formants
        assert len(formants.frequencies) == 5
        assert len(formants.bandwidths) == 5
        first = formants.frequencies[0]
        assert first.status == "ok"
        assert first.value == pytest.approx(_TRUE_FORMANTS_HZ[0][0], rel=0.1)

    def test_tilt_ran(self, voiced_result: AnalysisResult) -> None:
        tilt = voiced_result.tilt_db_at_3khz
        assert tilt.status == "ok"
        assert tilt.unit == "db"

    def test_statuses_coherent(self, voiced_result: AnalysisResult) -> None:
        # Integrity passed, so nothing may carry the short-circuit status.
        estimates = (
            voiced_result.f0,
            voiced_result.jitter_local_pct,
            voiced_result.shimmer_local_pct,
            voiced_result.hnr_db,
            voiced_result.tilt_db_at_3khz,
        )
        for estimate in estimates:
            assert estimate.status in ("ok", "inconclusive")
            assert estimate.details.get("reason") != "integrity_failed"


class TestNoiseOnly:
    def test_integrity_ok(self, noise_result: AnalysisResult) -> None:
        assert noise_result.integrity.status == "ok"

    def test_f0_inconclusive(self, noise_result: AnalysisResult) -> None:
        assert noise_result.f0.status == "inconclusive"
        assert noise_result.f0.value is None

    def test_perturbation_inconclusive_with_reason(self, noise_result: AnalysisResult) -> None:
        assert noise_result.jitter_local_pct.status == "inconclusive"
        assert noise_result.jitter_local_pct.details["reason"] == "f0_unavailable"
        assert noise_result.shimmer_local_pct.status == "inconclusive"
        assert noise_result.shimmer_local_pct.details["reason"] == "f0_unavailable"

    def test_tilt_demoted_for_insufficient_voicing(self, noise_result: AnalysisResult) -> None:
        assert noise_result.f0_voiced_fraction < 0.2
        assert noise_result.tilt_db_at_3khz.status == "inconclusive"
        assert noise_result.tilt_db_at_3khz.details["reason"] == "insufficient_voicing"

    def test_document_still_serializes(self, noise_result: AnalysisResult) -> None:
        json.dumps(noise_result.to_document(), allow_nan=False)


def test_silence_formant_details_are_read_only_and_serialize() -> None:
    result = analyze(np.zeros(_FS // 10), _FS)
    formants = result.formants
    for slot in (*formants.frequencies, *formants.bandwidths):
        assert slot.status == "inconclusive"
        with pytest.raises(TypeError):
            slot.details["reason"] = math.nan  # type: ignore[index]

    document = json.loads(json.dumps(result.to_document(), allow_nan=False))
    estimates = document["estimates"]["formants"]
    for slot in (*estimates["frequencies_hz"], *estimates["bandwidths_hz"]):
        assert slot["details"]["reason"] == "silent signal"


@pytest.fixture(scope="module")
def nan_result() -> AnalysisResult:
    return analyze(np.full(_FS // 10, np.nan), _FS)


class TestIntegrityShortCircuit:
    def test_integrity_failed(self, nan_result: AnalysisResult) -> None:
        assert nan_result.integrity.status == "failed"
        assert nan_result.integrity.nonfinite_sample_count == _FS // 10

    def test_every_estimate_short_circuited(self, nan_result: AnalysisResult) -> None:
        estimates = (
            nan_result.f0,
            nan_result.jitter_local_pct,
            nan_result.shimmer_local_pct,
            nan_result.hnr_db,
            nan_result.tilt_db_at_3khz,
        )
        for estimate in estimates:
            assert estimate.status == "failed"
            assert estimate.value is None
            assert estimate.details["reason"] == "integrity_failed"
        assert nan_result.f0_voiced_fraction == 0.0

    def test_formants_short_circuited(self, nan_result: AnalysisResult) -> None:
        formants = nan_result.formants
        assert formants.status == "failed"
        assert len(formants.frequencies) == 5
        for slot in (*formants.frequencies, *formants.bandwidths):
            assert slot.status == "failed"
            assert slot.details["reason"] == "integrity_failed"

    def test_document_serializes_without_nan(self, nan_result: AnalysisResult) -> None:
        json.dumps(nan_result.to_document(), allow_nan=False)


class TestConfigurationValidation:
    """An impossible profile must raise identically on corrupt and clean audio."""

    def test_absurd_profile_rejected_on_corrupt_audio(self) -> None:
        corrupt = np.full(_FS // 10, np.nan)
        with pytest.raises(ValueError, match="n_formants"):
            analyze(corrupt, _FS, AnalysisProfile(n_formants=50))

    def test_same_rejection_on_clean_audio(self) -> None:
        clean = _voiced_signal(duration_s=0.2)
        with pytest.raises(ValueError, match="n_formants"):
            analyze(clean, _FS, AnalysisProfile(n_formants=50))

    def test_inverted_f0_range_rejected(self) -> None:
        with pytest.raises(ValueError, match="f0_max_hz"):
            analyze(np.zeros(_FS // 10), _FS, AnalysisProfile(f0_min_hz=400.0, f0_max_hz=100.0))

    def test_f0_max_beyond_quarter_rate_rejected(self) -> None:
        with pytest.raises(ValueError, match="sample_rate_hz/4"):
            analyze(np.zeros(_FS // 10), _FS, AnalysisProfile(f0_max_hz=20000.0))

    def test_ceiling_above_nyquist_rejected(self) -> None:
        with pytest.raises(ValueError, match="formant_ceiling_hz"):
            analyze(np.zeros(_FS // 10), _FS, AnalysisProfile(formant_ceiling_hz=30000.0))


@pytest.fixture(scope="module")
def barely_voiced_result() -> AnalysisResult:
    voiced = _voiced_signal(duration_s=0.45)
    x = np.concatenate([voiced, np.zeros(_FS)])
    return analyze(x, _FS)


class TestVoicingConfidenceScaling:
    """Barely-voiced signals cannot carry full-confidence perturbation numbers."""

    def test_above_gate_but_sparsely_voiced(self, barely_voiced_result: AnalysisResult) -> None:
        assert 0.2 <= barely_voiced_result.f0_voiced_fraction < 0.5
        assert barely_voiced_result.f0.status == "ok"

    def test_jitter_confidence_scaled(self, barely_voiced_result: AnalysisResult) -> None:
        vf = barely_voiced_result.f0_voiced_fraction
        jitter = barely_voiced_result.jitter_local_pct
        assert jitter.status == "ok"
        assert jitter.confidence < 1.0
        # Scaled = unscaled * vf with unscaled <= 1, so scaled <= vf.
        assert jitter.confidence <= vf + 1e-12
        assert jitter.details["voiced_fraction"] == pytest.approx(vf)

    def test_shimmer_confidence_scaled(self, barely_voiced_result: AnalysisResult) -> None:
        vf = barely_voiced_result.f0_voiced_fraction
        shimmer = barely_voiced_result.shimmer_local_pct
        assert shimmer.status == "ok"
        assert shimmer.confidence <= vf + 1e-12
        assert shimmer.details["voiced_fraction"] == pytest.approx(vf)

    def test_fully_voiced_signal_keeps_high_confidence(self, voiced_result: AnalysisResult) -> None:
        # Coverage scaling must not punish a signal that is voiced throughout.
        assert voiced_result.f0_voiced_fraction > 0.9
        assert voiced_result.jitter_local_pct.confidence > 0.5


_ESTIMATE_KEYS = {"value", "unit", "confidence", "status", "method", "details"}


class TestDocumentContract:
    def test_serializes_with_allow_nan_false(self, voiced_result: AnalysisResult) -> None:
        json.dumps(voiced_result.to_document(), allow_nan=False)

    def test_required_keys(self, voiced_result: AnalysisResult) -> None:
        document = voiced_result.to_document()
        assert document["analysis_version"] == "klattwerk.analysis/v1"
        assert document["analyzer"]["name"] == "klattwerk-analysis"
        assert isinstance(document["analyzer"]["version"], str)

        assert set(document["profile"]) == {
            "f0_min_hz",
            "f0_max_hz",
            "n_formants",
            "formant_ceiling_hz",
            "profile_name",
        }
        assert set(document["input"]) == {"sample_rate_hz", "n_samples", "duration_s"}
        assert document["input"]["sample_rate_hz"] == _FS

        assert document["integrity"]["status"] == "ok"

        estimates = document["estimates"]
        for key in ("f0_hz", "jitter_local_pct", "shimmer_local_pct", "hnr_db", "tilt_db_at_3khz"):
            assert set(estimates[key]) == _ESTIMATE_KEYS, key
        formants = estimates["formants"]
        assert set(formants) == {"frequencies_hz", "bandwidths_hz", "status", "details"}
        for slot in (*formants["frequencies_hz"], *formants["bandwidths_hz"]):
            assert set(slot) == _ESTIMATE_KEYS

    def test_determinism(self) -> None:
        x = _voiced_signal(duration_s=0.5)
        first = analyze(x, _FS).to_document()
        second = analyze(x.copy(), _FS).to_document()
        assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)

    def test_profile_name_has_zero_effect(self) -> None:
        x = _voiced_signal(duration_s=0.5)
        doc_a = analyze(x, _FS, AnalysisProfile(profile_name="generic")).to_document()
        doc_b = analyze(x, _FS, AnalysisProfile(profile_name="entirely-different")).to_document()
        assert doc_a["profile"]["profile_name"] != doc_b["profile"]["profile_name"]
        doc_a.pop("profile")
        doc_b.pop("profile")
        assert json.dumps(doc_a, sort_keys=True) == json.dumps(doc_b, sort_keys=True)


class TestF0SearchRange:
    """The F0 summary refuses a median at the edge of the profile's own range."""

    def test_value_inside_a_custom_range_is_reported(self) -> None:
        # 50 Hz is the default range's lower edge and well inside this one.
        result = analyze(_pulse_train(50.0), _FS, AnalysisProfile(f0_min_hz=30.0, f0_max_hz=300.0))
        assert result.f0.status == "ok", result.f0.details
        assert result.f0.value == pytest.approx(50.0, rel=0.01)

    def test_value_at_a_custom_edge_is_refused(self) -> None:
        # 140 Hz is far from the default edges and within 1% of this maximum.
        result = analyze(_voiced_signal(), _FS, AnalysisProfile(f0_min_hz=50.0, f0_max_hz=141.0))
        assert result.f0.status == "inconclusive"
        assert result.f0.details["at_search_boundary"] == 1
        assert result.f0.details["candidate_f0_hz"] == pytest.approx(140.0, rel=0.01)
