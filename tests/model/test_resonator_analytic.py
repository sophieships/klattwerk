"""Analytic resonator conformance tests against the ``mvp-analytic-v1`` thresholds.

Covers the Gate-1 resonator requirements (source spec §9 Gate 1, §11.1) for
``klattwerk.model.resonator``: coefficient agreement with an independently derived
formula, pole reconstruction, transfer response, closed-form impulse response, unity DC
gain, linearity/superposition, randomized stability, §14.4 rejection paths, state
continuity, the ADR-006 block-versus-per-sample error measurement, and the §14.5
peak-is-not-a-pole demonstration.

Every reference quantity comes from ``tests/independent/dsp_reference.py``, which is
derived from the pole definition and the literature and never imports production code
(enforced by ``tests/test_boundaries.py``). Each threshold assertion prints the achieved
margin via ``_assert_within`` so a reviewer can see the headroom (run with ``-s``); the
same numbers appear in the assertion message on failure.

ADR-006 note: the block-path error against the per-sample reference at the maximum
dynamic-safe slopes is *measured and reported* here, not merely asserted. This suite
originally recorded a strict ``xfail`` because leading-edge coefficient evaluation missed
ADR-006's frozen -80 dB budget by ~18 dB. The cause was systematic lag rather than the
staircase: holding a parameter at its block-start value delays the whole trajectory by
half a block. The fast path now evaluates at the block midpoint with a shorter block, and
the frozen budget is met without being renegotiated (ADR-006 amendment, 2026-08-02).
"""

from __future__ import annotations

import functools
import importlib.util
import itertools
import math
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from klattwerk.model import constants
from klattwerk.model.errors import ModelError, ModelErrorCode
from klattwerk.model.probes import impulse_probe, noise_probe
from klattwerk.model.resonator import (
    cascade,
    cascade_response,
    coeffs_to_pole,
    pole_to_frequency_bandwidth,
    resonate_static,
    resonate_varying,
    resonator_coeffs,
    validate_section,
)


def _load_reference() -> ModuleType:
    """Load the independent reference module by path, bypassing ``sys.path`` layout."""
    path = Path(__file__).resolve().parents[1] / "independent" / "dsp_reference.py"
    spec = importlib.util.spec_from_file_location("klattwerk_tests_dsp_reference", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ref = _load_reference()

SAMPLE_RATES: tuple[int, ...] = constants.SUPPORTED_SAMPLE_RATES_HZ

# --- mvp-analytic-v1 thresholds (source spec §11.1) -------------------------------------

#: Resonator coefficient comparison to the independent formula, absolute error.
COEFF_ABS_TOL = 5e-14
#: Pole-reconstructed frequency and bandwidth, absolute error in Hz.
POLE_HZ_ABS_TOL = 1e-7
#: Complex transfer response versus the analytic response, max absolute error.
RESPONSE_ABS_TOL = 1e-10
#: Impulse response versus the closed-form reference. §11.1 requires agreement with an
#: independently computed reference without naming a number; the transfer-response
#: threshold is adopted (measured margin is ~1800x, see the test output).
IMPULSE_ABS_TOL = 1e-10
#: Unity DC gain of a fixed section. Exactness is expected (a = 1 - b - c by
#: construction); one ulp of slack keeps the assertion about the model, not the libm.
DC_GAIN_ABS_TOL = 1e-15
#: Static linearity / superposition, relative RMS error.
LINEARITY_REL_RMS_TOL = 1e-12
#: Static linearity / superposition, max absolute error.
LINEARITY_ABS_TOL = 1e-11
#: Randomized valid-section count for the stability/finiteness sweep.
RANDOM_SECTION_COUNT = 100_000
#: Seed for the randomized sweep, logged by the test on every run.
RANDOM_SECTION_SEED = 0x5EED_0001
#: Ramp click bound: no isolated sample above the local RMS by more than 30 dB
#: (ADR-006 / source spec §11.6 transient click test).
CLICK_LIMIT_DB = 30.0

# --- ADR-006 frozen block-path budget (measured honestly below) -------------------------

ADR006_REL_RMS_LIMIT_DB = -80.0
ADR006_MAX_ABS_PEAK_FRACTION = 1e-3
#: Dynamic-safe maximum slopes (source spec §11.6): the measurement condition.
MAX_FORMANT_SLOPE_HZ_PER_S = 500.0
MAX_BANDWIDTH_SLOPE_HZ_PER_S = 200.0

# --- Appendix A fixtures -----------------------------------------------------------------

#: A.1 isolated-section fixtures: fixture id -> (frequency_hz, bandwidth_hz).
ISOLATED_SECTIONS: dict[str, tuple[float, float]] = {
    "A-RES-001": (500.0, 60.0),
    "A-RES-002": (5500.0, 300.0),
    "A-RES-003": (1000.0, 10.0),
    "A-RES-004": (2500.0, 1500.0),
}

#: A.1 cascade fixtures realized with the A.4 pattern tables: id -> (formants, bandwidths).
CASCADE_PATTERNS: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "A-CAS-001/V-A": (
        (700.0, 1100.0, 2500.0, 3500.0, 4500.0),
        (80.0, 90.0, 120.0, 180.0, 250.0),
    ),
    "A-CAS-002/V-CLOSE12": (
        (600.0, 950.0, 2600.0, 3600.0, 4700.0),
        (100.0, 120.0, 150.0, 220.0, 300.0),
    ),
    "A-CAS-003/V-CLOSE23": (
        (500.0, 2100.0, 2450.0, 3500.0, 4700.0),
        (80.0, 160.0, 180.0, 230.0, 320.0),
    ),
}


# --- helpers -----------------------------------------------------------------------------


def _assert_within(name: str, measured: float, limit: float) -> None:
    """Assert ``measured <= limit`` and print the achieved margin for the reviewer."""
    headroom = math.inf if measured == 0.0 else limit / measured
    line = f"[margin] {name}: measured={measured:.6e} limit={limit:.3e} headroom={headroom:.3g}x"
    print(line)
    assert measured <= limit, line


def _rms(x: np.ndarray) -> float:
    """Root-mean-square of a signal."""
    return float(np.sqrt(np.mean(np.square(x))))


def _assert_response_match(name: str, got: np.ndarray, want: np.ndarray) -> None:
    """Assert unit-peak-normalized complex response agreement to ``RESPONSE_ABS_TOL``.

    §11.1 states the transfer-response threshold "over normalized test cases", and the
    qualifier is load-bearing: near a high-Q resonance the raw response magnitude is
    ~Q (|H| ≈ 100 for A-RES-003) and its f64 evaluation cancels to a denominator of
    order a/|H|, so two *conforming* independent implementations — even ones with
    bit-identical coefficients — differ by more than 1e-10 in raw absolute terms there
    (measured: 7.3e-11 from evaluation rounding alone, ~1.5e-10 more per ulp of
    coefficient rounding that the 5e-14 coefficient budget explicitly permits). The
    comparison therefore normalizes both responses by the reference peak magnitude
    (a unit-peak test case); the raw absolute error is printed alongside for the record.
    """
    raw_error = float(np.max(np.abs(got - want)))
    peak = float(np.max(np.abs(want)))
    print(f"[measure] {name}: raw max abs error={raw_error:.6e} (reference peak {peak:.3f})")
    _assert_within(f"{name} (unit-peak normalized)", raw_error / peak, RESPONSE_ABS_TOL)


@functools.cache
def _sweep_grid(sample_rate_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Dense (F, B) sweep over the valid envelope: flattened parallel arrays."""
    nyquist = sample_rate_hz / 2.0
    frequencies = np.unique(
        np.concatenate(
            [
                np.geomspace(1.0, 0.999 * nyquist, 71),
                np.linspace(1e-4 * nyquist, 0.999 * nyquist, 60),
            ]
        )
    )
    bandwidths = np.unique(
        np.concatenate([np.geomspace(0.5, 8000.0, 41), np.linspace(10.0, 1500.0, 16)])
    )
    freq_mesh, band_mesh = np.meshgrid(frequencies, bandwidths, indexing="ij")
    return freq_mesh.ravel(), band_mesh.ravel()


@functools.cache
def _production_sweep(
    sample_rate_hz: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Production coefficients over the sweep grid: ``(F, B, a, b, c)`` arrays."""
    frequencies, bandwidths = _sweep_grid(sample_rate_hz)
    coefficient_rows = np.empty((frequencies.size, 3), dtype=np.float64)
    for i in range(frequencies.size):
        section = resonator_coeffs(float(frequencies[i]), float(bandwidths[i]), sample_rate_hz)
        coefficient_rows[i, 0] = section.a
        coefficient_rows[i, 1] = section.b
        coefficient_rows[i, 2] = section.c
    return (
        frequencies,
        bandwidths,
        coefficient_rows[:, 0],
        coefficient_rows[:, 1],
        coefficient_rows[:, 2],
    )


def _max_slope_schedule(sample_rate_hz: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One-second cascade schedule at the dynamic-safe maximum slopes, plus its input."""
    n_samples = int(sample_rate_hz)
    time_s = np.arange(n_samples, dtype=np.float64) / sample_rate_hz
    formants_start, bandwidths_start = CASCADE_PATTERNS["A-CAS-001/V-A"]
    formants = np.asarray(formants_start) + MAX_FORMANT_SLOPE_HZ_PER_S * time_s[:, None]
    bandwidths = np.asarray(bandwidths_start) + MAX_BANDWIDTH_SLOPE_HZ_PER_S * time_s[:, None]
    excitation = noise_probe(n_samples, user_seed=314159)
    return excitation, formants, bandwidths


@functools.cache
def _max_slope_measurement(sample_rate_hz: float) -> dict[str, float]:
    """Measured block-versus-per-sample differences at the maximum safe slopes.

    Returns relative RMS difference in dB, max absolute difference, and the max
    absolute difference as a fraction of the per-sample reference peak, for both the
    five-section cascade and a single max-slope section.
    """
    excitation, formants, bandwidths = _max_slope_schedule(sample_rate_hz)
    reference = cascade(excitation, formants, bandwidths, sample_rate_hz, mode="per_sample")
    fast = cascade(excitation, formants, bandwidths, sample_rate_hz, mode="block")
    difference = fast - reference

    section_reference, _ = resonate_varying(
        excitation, formants[:, 0], bandwidths[:, 0], sample_rate_hz, mode="per_sample"
    )
    section_fast, _ = resonate_varying(
        excitation, formants[:, 0], bandwidths[:, 0], sample_rate_hz, mode="block"
    )
    section_difference = section_fast - section_reference

    return {
        "cascade_rel_rms_db": 20.0 * math.log10(_rms(difference) / _rms(reference)),
        "cascade_max_abs": float(np.max(np.abs(difference))),
        "cascade_max_abs_over_peak": float(np.max(np.abs(difference)) / np.max(np.abs(reference))),
        "section_rel_rms_db": 20.0 * math.log10(_rms(section_difference) / _rms(section_reference)),
        "section_max_abs": float(np.max(np.abs(section_difference))),
        "section_max_abs_over_peak": float(
            np.max(np.abs(section_difference)) / np.max(np.abs(section_reference))
        ),
    }


# --- coefficients versus the independent formula (§11.1 row 1) ---------------------------


@pytest.mark.parametrize("fs", SAMPLE_RATES)
def test_coefficients_match_independent_formula(fs: int) -> None:
    """§14.1 coefficients agree with the pole-product route to <= 5e-14, densely swept."""
    sample_rate = float(fs)
    frequencies, bandwidths, got_a, got_b, got_c = _production_sweep(sample_rate)
    want_a, want_b, want_c = ref.recursion_coefficients(frequencies, bandwidths, sample_rate)
    print(f"[sweep] fs={fs}: {frequencies.size} (F, B) sections")
    _assert_within(
        f"coeff-a abs error fs={fs}", float(np.max(np.abs(got_a - want_a))), COEFF_ABS_TOL
    )
    _assert_within(
        f"coeff-b abs error fs={fs}", float(np.max(np.abs(got_b - want_b))), COEFF_ABS_TOL
    )
    _assert_within(
        f"coeff-c abs error fs={fs}", float(np.max(np.abs(got_c - want_c))), COEFF_ABS_TOL
    )


# --- pole reconstruction (§11.1 rows 2-3) -------------------------------------------------


@pytest.mark.parametrize("fs", SAMPLE_RATES)
def test_pole_reconstruction_recovers_frequency_and_bandwidth(fs: int) -> None:
    """(F, B) -> coeffs -> pole -> (F, B) recovers the request to <= 1e-7 Hz."""
    sample_rate = float(fs)
    frequencies, bandwidths, got_a, got_b, got_c = _production_sweep(sample_rate)
    del got_a
    poles = np.empty(frequencies.size, dtype=np.complex128)
    recovered_f = np.empty(frequencies.size)
    recovered_b = np.empty(frequencies.size)
    for i in range(frequencies.size):
        section = resonator_coeffs(float(frequencies[i]), float(bandwidths[i]), sample_rate)
        pole = coeffs_to_pole(section)
        poles[i] = pole
        recovered_f[i], recovered_b[i] = pole_to_frequency_bandwidth(pole, sample_rate)
    del got_b, got_c
    _assert_within(
        f"pole-recon frequency abs error [Hz] fs={fs}",
        float(np.max(np.abs(recovered_f - frequencies))),
        POLE_HZ_ABS_TOL,
    )
    _assert_within(
        f"pole-recon bandwidth abs error [Hz] fs={fs}",
        float(np.max(np.abs(recovered_b - bandwidths))),
        POLE_HZ_ABS_TOL,
    )

    # Independent inversion of the production pole must recover the same request.
    independent_f, independent_b = ref.frequency_bandwidth_from_pole(poles, sample_rate)
    _assert_within(
        f"independent-inverse frequency abs error [Hz] fs={fs}",
        float(np.max(np.abs(independent_f - frequencies))),
        POLE_HZ_ABS_TOL,
    )
    _assert_within(
        f"independent-inverse bandwidth abs error [Hz] fs={fs}",
        float(np.max(np.abs(independent_b - bandwidths))),
        POLE_HZ_ABS_TOL,
    )

    # Cross-check the pole location itself against the independent r*e^{j theta} form.
    reference_poles = ref.pole_location(frequencies, bandwidths, sample_rate)
    _assert_within(
        f"pole-location abs error fs={fs}", float(np.max(np.abs(poles - reference_poles))), 1e-9
    )


# --- complex transfer response (§11.1 row 4) ----------------------------------------------


@pytest.mark.parametrize("fs", SAMPLE_RATES)
@pytest.mark.parametrize("fixture_id", sorted(ISOLATED_SECTIONS))
def test_transfer_response_isolated_section(fixture_id: str, fs: int) -> None:
    """Isolated-section complex response matches the analytic response to <= 1e-10.

    Compared on the unit-peak-normalized test case per §11.1's "normalized test cases"
    qualifier; see :func:`_assert_response_match` for the measured justification.
    """
    sample_rate = float(fs)
    frequency, bandwidth = ISOLATED_SECTIONS[fixture_id]
    nyquist = sample_rate / 2.0
    grid = np.unique(
        np.concatenate(
            [
                np.linspace(0.0, nyquist, 4001),
                np.linspace(
                    max(0.0, frequency - 3.0 * bandwidth),
                    min(nyquist, frequency + 3.0 * bandwidth),
                    2001,
                ),
            ]
        )
    )
    got = cascade_response(np.array([frequency]), np.array([bandwidth]), sample_rate, grid)
    want = ref.frequency_response(frequency, bandwidth, sample_rate, grid)
    _assert_response_match(f"transfer-response {fixture_id} fs={fs}", got, want)


@pytest.mark.parametrize("fs", SAMPLE_RATES)
@pytest.mark.parametrize("pattern_id", sorted(CASCADE_PATTERNS))
def test_transfer_response_five_section_cascade(pattern_id: str, fs: int) -> None:
    """Five-section cascade complex response matches the analytic product to <= 1e-10.

    Compared on the unit-peak-normalized test case per §11.1's "normalized test cases"
    qualifier; see :func:`_assert_response_match` for the measured justification.
    """
    sample_rate = float(fs)
    formants, bandwidths = CASCADE_PATTERNS[pattern_id]
    nyquist = sample_rate / 2.0
    dense_segments = [np.linspace(0.0, nyquist, 8001)]
    for frequency, bandwidth in zip(formants, bandwidths, strict=True):
        dense_segments.append(
            np.linspace(
                max(0.0, frequency - 3.0 * bandwidth),
                min(nyquist, frequency + 3.0 * bandwidth),
                1001,
            )
        )
    grid = np.unique(np.concatenate(dense_segments))
    got = cascade_response(np.asarray(formants), np.asarray(bandwidths), sample_rate, grid)
    want = ref.cascade_frequency_response(formants, bandwidths, sample_rate, grid)
    _assert_response_match(f"cascade-response {pattern_id} fs={fs}", got, want)


# --- closed-form impulse response ---------------------------------------------------------


@pytest.mark.parametrize("fs", SAMPLE_RATES)
@pytest.mark.parametrize("fixture_id", sorted(ISOLATED_SECTIONS))
def test_impulse_response_matches_closed_form(fixture_id: str, fs: int) -> None:
    """Filtered unit impulse equals ``a r^n sin((n+1)theta)/sin(theta)``, not a recursion."""
    sample_rate = float(fs)
    frequency, bandwidth = ISOLATED_SECTIONS[fixture_id]
    # Cover ~6 decay time constants (fs / (pi B) samples each), at least 512 samples.
    n_samples = max(512, int(round(6.0 * sample_rate / (math.pi * bandwidth))))
    section = resonator_coeffs(frequency, bandwidth, sample_rate)
    got, _ = resonate_static(impulse_probe(n_samples), section)
    want = ref.impulse_response(frequency, bandwidth, sample_rate, n_samples)
    _assert_within(
        f"impulse-response {fixture_id} fs={fs} n={n_samples}",
        float(np.max(np.abs(got - want))),
        IMPULSE_ABS_TOL,
    )


# --- unity DC gain (§14.2) ---------------------------------------------------------------


@pytest.mark.parametrize("fs", SAMPLE_RATES)
def test_unity_dc_gain_for_every_fixed_section(fs: int) -> None:
    """Every fixed section of the dense sweep has DC gain exactly 1 (a = 1 - b - c)."""
    sample_rate = float(fs)
    _, _, coeff_a, coeff_b, coeff_c = _production_sweep(sample_rate)
    dc_gain = coeff_a / (1.0 - coeff_b - coeff_c)
    _assert_within(
        f"dc-gain deviation from 1 (sweep) fs={fs}",
        float(np.max(np.abs(dc_gain - 1.0))),
        DC_GAIN_ABS_TOL,
    )
    # And through the diagnostic response evaluated at f = 0 for the named fixtures.
    for fixture_id, (frequency, bandwidth) in sorted(ISOLATED_SECTIONS.items()):
        response = cascade_response(
            np.array([frequency]), np.array([bandwidth]), sample_rate, np.array([0.0])
        )
        _assert_within(
            f"dc-gain deviation from 1 ({fixture_id}) fs={fs}",
            float(np.abs(response[0] - 1.0)),
            DC_GAIN_ABS_TOL,
        )


# --- linearity and superposition (§11.1 row 5, model-v1 §2.3) -----------------------------


@pytest.mark.parametrize("fs", SAMPLE_RATES)
def test_static_linearity_and_superposition(fs: int) -> None:
    """cascade(x1 + x2) = cascade(x1) + cascade(x2) with independent zero states (A-LIN-001)."""
    sample_rate = float(fs)
    n_samples = int(sample_rate)
    input_one = noise_probe(n_samples, user_seed=1101)
    input_two = noise_probe(n_samples, user_seed=2202)
    formants, bandwidths = CASCADE_PATTERNS["A-CAS-001/V-A"]
    formants_arr = np.asarray(formants)
    bandwidths_arr = np.asarray(bandwidths)

    out_one = cascade(input_one, formants_arr, bandwidths_arr, sample_rate)
    out_two = cascade(input_two, formants_arr, bandwidths_arr, sample_rate)
    out_sum = cascade(input_one + input_two, formants_arr, bandwidths_arr, sample_rate)
    residual = out_sum - (out_one + out_two)
    _assert_within(
        f"static superposition relative RMS fs={fs}",
        _rms(residual) / _rms(out_sum),
        LINEARITY_REL_RMS_TOL,
    )
    _assert_within(
        f"static superposition max abs fs={fs}", float(np.max(np.abs(residual))), LINEARITY_ABS_TOL
    )

    # Homogeneity with a non-dyadic scale, so the scaling genuinely re-rounds.
    scale = 1.0 / 3.0
    out_scaled = cascade(scale * input_one, formants_arr, bandwidths_arr, sample_rate)
    residual_scale = out_scaled - scale * out_one
    _assert_within(
        f"static homogeneity relative RMS fs={fs}",
        _rms(residual_scale) / _rms(out_scaled),
        LINEARITY_REL_RMS_TOL,
    )
    _assert_within(
        f"static homogeneity max abs fs={fs}",
        float(np.max(np.abs(residual_scale))),
        LINEARITY_ABS_TOL,
    )


@pytest.mark.parametrize("mode", ["block", "per_sample"])
@pytest.mark.parametrize("fs", SAMPLE_RATES)
def test_time_varying_linearity_and_superposition(fs: int, mode: str) -> None:
    """Superposition holds for a moving tract schedule in both evaluation modes."""
    sample_rate = float(fs)
    n_samples = int(0.5 * sample_rate)
    time_s = np.arange(n_samples, dtype=np.float64) / sample_rate
    formants_start, bandwidths_start = CASCADE_PATTERNS["A-CAS-001/V-A"]
    formants = np.asarray(formants_start) + 400.0 * time_s[:, None]
    bandwidths = np.asarray(bandwidths_start) + 100.0 * time_s[:, None]
    input_one = noise_probe(n_samples, user_seed=1101)
    input_two = noise_probe(n_samples, user_seed=2202)

    out_one = cascade(input_one, formants, bandwidths, sample_rate, mode=mode)
    out_two = cascade(input_two, formants, bandwidths, sample_rate, mode=mode)
    out_sum = cascade(input_one + input_two, formants, bandwidths, sample_rate, mode=mode)
    residual = out_sum - (out_one + out_two)
    _assert_within(
        f"time-varying superposition relative RMS fs={fs} mode={mode}",
        _rms(residual) / _rms(out_sum),
        LINEARITY_REL_RMS_TOL,
    )
    _assert_within(
        f"time-varying superposition max abs fs={fs} mode={mode}",
        float(np.max(np.abs(residual))),
        LINEARITY_ABS_TOL,
    )


# --- randomized stability and finiteness (§11.1 last row, Gate 1) -------------------------


def test_stability_and_finiteness_over_randomized_valid_sections() -> None:
    """100,000 randomized valid sections: finite coefficients, pole radius < 1, no NaN/Inf."""
    print(f"[seed] randomized-sections seed={RANDOM_SECTION_SEED:#x} count={RANDOM_SECTION_COUNT}")
    rng = np.random.default_rng(RANDOM_SECTION_SEED)
    count = RANDOM_SECTION_COUNT
    sample_rates = np.where(rng.integers(0, 2, count) == 0, 44100.0, 48000.0)
    uniform = rng.uniform(size=count)
    log_low = math.log(1e-2)
    log_span = np.log(0.999 * sample_rates / 2.0) - log_low
    frequencies = np.where(
        rng.integers(0, 2, count) == 0,
        np.exp(log_low + uniform * log_span),
        (1e-6 + (0.999999 - 1e-6) * uniform) * sample_rates / 2.0,
    )
    bandwidths = np.exp(rng.uniform(math.log(1e-2), math.log(1e4), count))

    # Vectorized independent check first: every drawn section is stable by construction.
    reference_radius = np.empty(count)
    reference_coeffs = np.empty((count, 3))
    for rate in (44100.0, 48000.0):
        mask = sample_rates == rate
        reference_radius[mask] = ref.pole_radius(bandwidths[mask], rate)
        ra, rb, rc = ref.recursion_coefficients(frequencies[mask], bandwidths[mask], rate)
        reference_coeffs[mask, 0] = ra
        reference_coeffs[mask, 1] = rb
        reference_coeffs[mask, 2] = rc
    assert np.all(np.isfinite(reference_coeffs))
    assert np.all(reference_radius < 1.0)

    produced = np.empty((count, 3))
    for i in range(count):
        section = resonator_coeffs(
            float(frequencies[i]), float(bandwidths[i]), float(sample_rates[i])
        )
        produced[i, 0] = section.a
        produced[i, 1] = section.b
        produced[i, 2] = section.c
    assert np.all(np.isfinite(produced)), "nonfinite production coefficient"
    # -c is the squared pole radius; strict stability for every accepted section.
    assert np.all(-produced[:, 2] < 1.0), "production pole radius >= 1"
    _assert_within(
        "randomized coeff abs error vs independent formula",
        float(np.max(np.abs(produced - reference_coeffs))),
        COEFF_ABS_TOL,
    )

    # Pole route on a subsample, plus actual filtering: finite output everywhere.
    subsample = rng.choice(count, size=2000, replace=False)
    for i in subsample:
        pole = coeffs_to_pole(
            resonator_coeffs(float(frequencies[i]), float(bandwidths[i]), float(sample_rates[i]))
        )
        assert abs(pole) < 1.0
        assert np.isfinite(pole.real) and np.isfinite(pole.imag)
    excitation = noise_probe(512, user_seed=424242)
    filtered_peak = 0.0
    for i in subsample[:200]:
        section = resonator_coeffs(
            float(frequencies[i]), float(bandwidths[i]), float(sample_rates[i])
        )
        output, _ = resonate_static(excitation, section)
        assert np.all(np.isfinite(output))
        filtered_peak = max(filtered_peak, float(np.max(np.abs(output))))
    print(
        f"[measure] randomized filtered peak over 200 sections x 512 samples: {filtered_peak:.6e}"
    )


# --- rejection paths (§14.4), asserted by ModelErrorCode ----------------------------------

_REJECTION_CASES: tuple[tuple[str, float, float, float, ModelErrorCode], ...] = (
    ("fs zero", 500.0, 60.0, 0.0, ModelErrorCode.UNSUPPORTED_SAMPLE_RATE),
    ("fs negative", 500.0, 60.0, -48000.0, ModelErrorCode.UNSUPPORTED_SAMPLE_RATE),
    ("fs nan", 500.0, 60.0, math.nan, ModelErrorCode.UNSUPPORTED_SAMPLE_RATE),
    ("fs inf", 500.0, 60.0, math.inf, ModelErrorCode.UNSUPPORTED_SAMPLE_RATE),
    ("F zero", 0.0, 60.0, 48000.0, ModelErrorCode.INVALID_RESONATOR_FREQUENCY),
    ("F negative", -100.0, 60.0, 48000.0, ModelErrorCode.INVALID_RESONATOR_FREQUENCY),
    ("F at nyquist", 24000.0, 60.0, 48000.0, ModelErrorCode.INVALID_RESONATOR_FREQUENCY),
    ("F above nyquist", 24001.0, 60.0, 48000.0, ModelErrorCode.INVALID_RESONATOR_FREQUENCY),
    ("F nan", math.nan, 60.0, 48000.0, ModelErrorCode.INVALID_RESONATOR_FREQUENCY),
    ("F inf", math.inf, 60.0, 48000.0, ModelErrorCode.INVALID_RESONATOR_FREQUENCY),
    ("B zero", 500.0, 0.0, 48000.0, ModelErrorCode.INVALID_RESONATOR_BANDWIDTH),
    ("B negative", 500.0, -5.0, 48000.0, ModelErrorCode.INVALID_RESONATOR_BANDWIDTH),
    ("B nan", 500.0, math.nan, 48000.0, ModelErrorCode.INVALID_RESONATOR_BANDWIDTH),
    ("B inf", 500.0, math.inf, 48000.0, ModelErrorCode.INVALID_RESONATOR_BANDWIDTH),
    # exp(-2 pi B / fs) rounds to exactly 1.0: realized pole radius 1, rejected.
    ("B denormal-small", 500.0, 1e-300, 48000.0, ModelErrorCode.UNSTABLE_FILTER),
    ("B tiny", 500.0, 1e-13, 48000.0, ModelErrorCode.UNSTABLE_FILTER),
    # Check-order precedence: frequency is checked before bandwidth.
    ("F and B both invalid", -1.0, -1.0, 48000.0, ModelErrorCode.INVALID_RESONATOR_FREQUENCY),
)


@pytest.mark.parametrize(
    ("case_id", "frequency", "bandwidth", "sample_rate", "expected_code"),
    _REJECTION_CASES,
    ids=[case[0] for case in _REJECTION_CASES],
)
def test_invalid_section_rejected_with_model_error_code(
    case_id: str,
    frequency: float,
    bandwidth: float,
    sample_rate: float,
    expected_code: ModelErrorCode,
) -> None:
    """§14.4 rejections carry the exact ModelErrorCode via both validation entry points.

    ``NONFINITE_COEFFICIENT`` has no case here because it is unreachable through the
    public scalar path: with finite positive ``fs``, finite ``0 < F < fs/2``, and finite
    ``B > 0``, every §14.1 coefficient is composed of ``exp`` of a nonpositive finite
    argument and ``cos`` of a finite argument, all of which are finite in binary64. The
    check is defense in depth, not a reachable rejection.
    """
    del case_id
    with pytest.raises(ModelError) as via_validate:
        validate_section(frequency, bandwidth, sample_rate)
    assert via_validate.value.code is expected_code
    with pytest.raises(ModelError) as via_coeffs:
        resonator_coeffs(frequency, bandwidth, sample_rate)
    assert via_coeffs.value.code is expected_code


def test_cascade_rejections_carry_model_error_codes() -> None:
    """Cascade-level rejections: ordering, section count, per-element and nonfinite input."""
    fs = 48000.0
    x = noise_probe(256, user_seed=7)
    formants, bandwidths = CASCADE_PATTERNS["A-CAS-001/V-A"]
    formants_arr = np.asarray(formants)
    bandwidths_arr = np.asarray(bandwidths)

    # Non-ascending static formants.
    swapped = formants_arr.copy()
    swapped[[1, 2]] = swapped[[2, 1]]
    with pytest.raises(ModelError) as not_ascending:
        cascade(x, swapped, bandwidths_arr, fs)
    assert not_ascending.value.code is ModelErrorCode.FORMANT_ORDERING_VIOLATION

    # Equal adjacent formants are not strictly ordered.
    tied = formants_arr.copy()
    tied[1] = tied[0]
    with pytest.raises(ModelError) as tied_pair:
        cascade(x, tied, bandwidths_arr, fs)
    assert tied_pair.value.code is ModelErrorCode.FORMANT_ORDERING_VIOLATION

    # Section counts other than five: the frozen topology is five ascending sections.
    for count in (constants.N_ORAL_FORMANTS - 1, constants.N_ORAL_FORMANTS + 1):
        with pytest.raises(ModelError) as wrong_count:
            cascade(
                x,
                np.linspace(500.0, 4500.0, count),
                np.full(count, 100.0),
                fs,
            )
        assert wrong_count.value.code is ModelErrorCode.FORMANT_ORDERING_VIOLATION

    # Ordering must hold at every resolved time: F1 crosses F2 mid-render, while every
    # individual value stays inside the valid single-section envelope (< fs/2).
    n_samples = x.size
    time_ramp = np.arange(n_samples) / fs
    crossing = np.tile(formants_arr, (n_samples, 1))
    crossing[:, 0] = 700.0 + 3.0e6 * time_ramp  # crosses F2 = 1100 Hz mid-array
    assert float(np.max(crossing[:, 0])) < fs / 2.0
    with pytest.raises(ModelError) as crossed:
        cascade(x, crossing, bandwidths_arr, fs)
    assert crossed.value.code is ModelErrorCode.FORMANT_ORDERING_VIOLATION

    # Nonfinite input samples are detected, never written through.
    bad_input = x.copy()
    bad_input[100] = math.nan
    with pytest.raises(ModelError) as nonfinite:
        cascade(bad_input, formants_arr, bandwidths_arr, fs)
    assert nonfinite.value.code is ModelErrorCode.NONFINITE_SAMPLE


def test_resonate_varying_rejects_invalid_elements_anywhere() -> None:
    """Per-element validation: one bad mid-array value rejects with the specific code."""
    fs = 48000.0
    n_samples = 512
    x = noise_probe(n_samples, user_seed=7)
    frequencies = np.full(n_samples, 500.0)
    bandwidths = np.full(n_samples, 60.0)

    bad_bandwidth = bandwidths.copy()
    bad_bandwidth[137] = -1.0
    with pytest.raises(ModelError) as band_case:
        resonate_varying(x, frequencies, bad_bandwidth, fs)
    assert band_case.value.code is ModelErrorCode.INVALID_RESONATOR_BANDWIDTH

    bad_frequency = frequencies.copy()
    bad_frequency[301] = fs / 2.0
    with pytest.raises(ModelError) as freq_case:
        resonate_varying(x, bad_frequency, bandwidths, fs)
    assert freq_case.value.code is ModelErrorCode.INVALID_RESONATOR_FREQUENCY


# --- state continuity (model-v1 §4.3, ADR-006) --------------------------------------------


@pytest.mark.parametrize("fs", SAMPLE_RATES)
def test_slow_ramp_produces_no_isolated_clicks(fs: int) -> None:
    """A-RAMP-001: no sample exceeds the local RMS by more than 30 dB during a slow ramp."""
    sample_rate = float(fs)
    n_samples = int(sample_rate)
    time_s = np.arange(n_samples, dtype=np.float64) / sample_rate
    excitation = noise_probe(n_samples, user_seed=777)

    # Single moving section, 500 -> 900 Hz over 1 s (A-RAMP-001), B = 80 Hz.
    frequency_ramp = 500.0 + 400.0 * time_s
    bandwidth_flat = np.full(n_samples, 80.0)
    section_out, _ = resonate_varying(
        excitation, frequency_ramp, bandwidth_flat, sample_rate, mode="block"
    )

    # Five-section cascade with F1 running the same ramp (stays below F2 = 1100 Hz).
    formants, bandwidths = CASCADE_PATTERNS["A-CAS-001/V-A"]
    moving_formants = np.tile(np.asarray(formants), (n_samples, 1))
    moving_formants[:, 0] = frequency_ramp
    cascade_out = cascade(
        excitation, moving_formants, np.asarray(bandwidths), sample_rate, mode="block"
    )

    window = int(0.01 * sample_rate) | 1  # 10 ms local RMS window, odd length
    kernel = np.ones(window)
    normalization = np.convolve(np.ones(n_samples), kernel, mode="same")
    for label, signal_out in (("section", section_out), ("cascade", cascade_out)):
        local_power = np.convolve(np.square(signal_out), kernel, mode="same")
        local_rms = np.sqrt(local_power / normalization)
        peak_ratio_db = 20.0 * math.log10(float(np.max(np.abs(signal_out) / local_rms)))
        _assert_within(
            f"ramp click peak/local-RMS [dB] ({label}) fs={fs}", peak_ratio_db, CLICK_LIMIT_DB
        )


@pytest.mark.parametrize("fs", SAMPLE_RATES)
def test_chunked_filtering_with_carried_state_matches_single_call(fs: int) -> None:
    """Chunked filtering with carried state reproduces the one-call output bit-exactly.

    The documented contracts (resonator module, ADR-006 "identical output") are
    bit-exactness for: static sections split anywhere, per-sample mode split anywhere,
    and block mode split on multiples of the block grid.
    """
    sample_rate = float(fs)
    n_samples = 4096
    excitation = noise_probe(n_samples, user_seed=99)
    time_s = np.arange(n_samples, dtype=np.float64) / sample_rate
    frequency_ramp = 500.0 + 400.0 * time_s
    bandwidth_ramp = 80.0 + 100.0 * time_s

    def run_chunked_static(splits: list[int]) -> np.ndarray:
        pieces = []
        state: np.ndarray | None = None
        section = resonator_coeffs(500.0, 60.0, sample_rate)
        for begin, end in itertools.pairwise(splits):
            piece, state = resonate_static(excitation[begin:end], section, zi=state)
            pieces.append(piece)
        return np.concatenate(pieces)

    def run_chunked_varying(splits: list[int], mode: str) -> np.ndarray:
        pieces = []
        state: np.ndarray | None = None
        for begin, end in itertools.pairwise(splits):
            piece, state = resonate_varying(
                excitation[begin:end],
                frequency_ramp[begin:end],
                bandwidth_ramp[begin:end],
                sample_rate,
                mode=mode,
                zi=state,
            )
            pieces.append(piece)
        return np.concatenate(pieces)

    block_len = constants.TIME_VARYING_BLOCK_LEN
    arbitrary_splits = [0, 7, 100, 101, 1023, 2048, 3000, n_samples]
    block_splits = [0, block_len, 10 * block_len, 64 * block_len, 128 * block_len, n_samples]

    static_full, _ = resonate_static(excitation, resonator_coeffs(500.0, 60.0, sample_rate))
    static_chunked = run_chunked_static(arbitrary_splits)
    per_sample_full, _ = resonate_varying(
        excitation, frequency_ramp, bandwidth_ramp, sample_rate, mode="per_sample"
    )
    per_sample_chunked = run_chunked_varying(arbitrary_splits, "per_sample")
    block_full, _ = resonate_varying(
        excitation, frequency_ramp, bandwidth_ramp, sample_rate, mode="block"
    )
    block_chunked = run_chunked_varying(block_splits, "block")

    for label, full, chunked in (
        ("static/arbitrary-splits", static_full, static_chunked),
        ("per_sample/arbitrary-splits", per_sample_full, per_sample_chunked),
        ("block/16-sample-splits", block_full, block_chunked),
    ):
        max_difference = float(np.max(np.abs(chunked - full)))
        print(f"[measure] chunked-vs-single max abs diff ({label}) fs={fs}: {max_difference:.6e}")
        assert np.array_equal(chunked, full), (
            f"{label} fs={fs}: chunked output differs from single call "
            f"(max abs diff {max_difference:.6e})"
        )


# --- ADR-006: block fast path versus the per-sample reference -----------------------------


@pytest.mark.parametrize("fs", SAMPLE_RATES)
def test_block_vs_per_sample_error_measured_at_max_safe_slopes(fs: int) -> None:
    """Measure and report the block-path error at the dynamic-safe maximum slopes.

    ADR-006 requires this number to exist; this test measures it honestly. The hard
    assertions here are sanity bounds only (the paths differ, and not grossly); the
    frozen ADR-006 budget itself is asserted — and currently missed — in
    :func:`test_block_path_meets_adr006_frozen_budget`.
    """
    measurement = _max_slope_measurement(float(fs))
    for key, value in sorted(measurement.items()):
        print(f"[adr-006] fs={fs} {key} = {value:.6g}")
    assert all(math.isfinite(value) for value in measurement.values())
    # The two paths must genuinely differ under a moving schedule (a zero difference
    # would mean the block path is not actually blocking).
    assert measurement["cascade_max_abs"] > 0.0
    # Sanity ceilings, deliberately looser than the ADR budget: exceeding these would
    # mean the fast path is broken outright, not merely out of budget.
    assert measurement["cascade_rel_rms_db"] <= -40.0
    assert measurement["cascade_max_abs_over_peak"] <= 1e-2
    assert measurement["section_rel_rms_db"] <= -40.0
    assert measurement["section_max_abs_over_peak"] <= 1e-2


@pytest.mark.parametrize("fs", SAMPLE_RATES)
def test_block_path_meets_adr006_frozen_budget(fs: int) -> None:
    """ADR-006 frozen budget: relative RMS <= -80 dB and max abs <= 1e-3 x reference peak."""
    measurement = _max_slope_measurement(float(fs))
    assert measurement["cascade_rel_rms_db"] <= ADR006_REL_RMS_LIMIT_DB
    assert measurement["cascade_max_abs_over_peak"] <= ADR006_MAX_ABS_PEAK_FRACTION


# --- a cascade peak is not a pole (model-v1 §14.5) -----------------------------------------


@pytest.mark.parametrize("fs", SAMPLE_RATES)
def test_cascade_magnitude_peak_is_offset_from_pole_frequency(fs: int) -> None:
    """Close-formant cascade peaks sit measurably off the pole frequencies, boundedly.

    Documents §14.5 rather than hiding it: for the close-F1/F2 pattern the magnitude
    maxima near F1 and F2 are pulled away from the section pole frequencies by
    neighbouring-section skirts. Offsets are measured with a 0.01 Hz grid plus parabolic
    interpolation, asserted nonzero (>= 1 Hz, far above measurement resolution) and
    bounded (<= 100 Hz, well inside half the minimum adjacent separation of 175 Hz).
    """
    sample_rate = float(fs)
    formants, bandwidths = CASCADE_PATTERNS["A-CAS-002/V-CLOSE12"]
    formants_arr = np.asarray(formants)
    bandwidths_arr = np.asarray(bandwidths)
    offsets: list[float] = []
    for pole_frequency in formants_arr:
        low = max(1.0, pole_frequency - 200.0)
        high = min(sample_rate / 2.0 - 1.0, pole_frequency + 200.0)
        grid = np.linspace(low, high, 40001)
        magnitude = np.abs(cascade_response(formants_arr, bandwidths_arr, sample_rate, grid))
        peak_index = int(np.argmax(magnitude))
        assert 0 < peak_index < grid.size - 1, "peak must be interior to the search window"
        left, center, right = magnitude[peak_index - 1 : peak_index + 2]
        vertex = 0.5 * (left - right) / (left - 2.0 * center + right)
        peak_frequency = grid[peak_index] + vertex * (grid[1] - grid[0])
        offsets.append(float(peak_frequency - pole_frequency))
    print(
        f"[measure] V-CLOSE12 peak-minus-pole offsets [Hz] fs={fs}: "
        + ", ".join(f"F{i + 1}: {offset:+.3f}" for i, offset in enumerate(offsets))
    )
    # Nonzero and bounded for the close pair (F1, F2); report all five above.
    for label, offset in (("F1", offsets[0]), ("F2", offsets[1])):
        assert 1.0 <= abs(offset) <= 100.0, (
            f"{label} peak offset {offset:+.3f} Hz outside the documented (1, 100) Hz band"
        )
    # Every section of this pattern shows a measurable, bounded offset.
    assert all(1.0 <= abs(offset) <= 100.0 for offset in offsets)
