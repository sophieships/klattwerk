"""Accuracy and honesty tests for the Boersma HNR estimator.

Every signal is built inline from first principles: a harmonic complex is a
literal sum of cosines at multiples of a known F0, and the true
harmonic-to-noise ratio is computed from the energies of the two constructed
component arrays themselves — never from a closed-form expression that could
hide an algebra error. Threshold assertions print the achieved margins.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import lfilter

from klattwerk_analysis.hnr import HNR_CEILING_DB, METHOD_ID, hnr_track, summarize_hnr

SAMPLE_RATES = (44100, 48000)
F0S = (110.0, 220.0)
HNR_TARGETS_DB = (0.0, 5.0, 10.0, 20.0, 30.0)
DURATION_S = 1.2


def _harmonic_complex(
    f0_hz: float,
    sample_rate_hz: int,
    duration_s: float,
    *,
    n_harmonics: int = 10,
    decay: float = 0.8,
    seed: int = 0,
) -> np.ndarray:
    """Sum of ``n_harmonics`` cosines at multiples of ``f0_hz``.

    Amplitudes decay geometrically (``decay ** k``); phases are fixed by the
    seed so every test is deterministic. Perfectly periodic by construction:
    the only aperiodicity in any test signal is the noise added explicitly.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(round(duration_s * sample_rate_hz)) / sample_rate_hz
    x = np.zeros_like(t)
    for k in range(1, n_harmonics + 1):
        f_k = k * f0_hz
        assert f_k < sample_rate_hz / 2, "harmonic above Nyquist would alias"
        x += decay**k * np.cos(2.0 * np.pi * f_k * t + rng.uniform(0.0, 2.0 * np.pi))
    return x


def _scale_noise_to_target(
    harmonic: np.ndarray, unit_noise: np.ndarray, target_hnr_db: float
) -> tuple[np.ndarray, float]:
    """Scale ``unit_noise`` so the constructed component energies hit the target.

    Returns the scaled noise and the true HNR recomputed from the actual
    component arrays (not from a formula), so the assertion below compares
    against ground truth by construction.
    """
    harmonic_energy = float(np.mean(harmonic**2))
    noise_energy = float(np.mean(unit_noise**2))
    gain = np.sqrt(harmonic_energy / (noise_energy * 10.0 ** (target_hnr_db / 10.0)))
    noise = gain * unit_noise
    true_hnr_db = 10.0 * np.log10(harmonic_energy / float(np.mean(noise**2)))
    assert abs(true_hnr_db - target_hnr_db) < 1e-9
    return noise, true_hnr_db


@pytest.mark.parametrize("sample_rate_hz", SAMPLE_RATES)
@pytest.mark.parametrize("f0_hz", F0S)
@pytest.mark.parametrize("target_db", HNR_TARGETS_DB)
def test_hnr_accuracy_on_known_ratios(sample_rate_hz: int, f0_hz: float, target_db: float) -> None:
    """Measured HNR matches the exactly known constructed ratio."""
    harmonic = _harmonic_complex(f0_hz, sample_rate_hz, DURATION_S, seed=11)
    rng = np.random.default_rng(1000 + sample_rate_hz + int(f0_hz) + int(target_db))
    noise, true_db = _scale_noise_to_target(harmonic, rng.standard_normal(harmonic.size), target_db)

    estimate = summarize_hnr(hnr_track(harmonic + noise, sample_rate_hz))
    assert estimate.status == "ok"
    assert estimate.value is not None

    tolerance_db = 1.5 if target_db <= 20.0 else 3.0
    error_db = estimate.value - true_db
    print(
        f"fs={sample_rate_hz} f0={f0_hz:.0f} target={true_db:+5.1f} dB -> "
        f"measured {estimate.value:+6.2f} dB, error {error_db:+5.2f} dB "
        f"(tolerance ±{tolerance_db} dB)"
    )
    assert abs(error_db) <= tolerance_db


@pytest.mark.parametrize("sample_rate_hz", SAMPLE_RATES)
def test_hnr_strictly_decreases_with_noise(sample_rate_hz: int) -> None:
    """More noise must always read as less HNR across the target grid.

    The same harmonic and the same base noise realization are reused at every
    level, so the only difference between grid points is the noise gain.
    """
    f0_hz = 110.0
    harmonic = _harmonic_complex(f0_hz, sample_rate_hz, DURATION_S, seed=7)
    rng = np.random.default_rng(42)
    unit_noise = rng.standard_normal(harmonic.size)

    measured: list[float] = []
    for target_db in sorted(HNR_TARGETS_DB, reverse=True):  # noise increases
        noise, _ = _scale_noise_to_target(harmonic, unit_noise, target_db)
        estimate = summarize_hnr(hnr_track(harmonic + noise, sample_rate_hz))
        assert estimate.status == "ok" and estimate.value is not None
        measured.append(estimate.value)

    print(f"fs={sample_rate_hz}: measured along increasing noise: {measured}")
    diffs = np.diff(measured)
    assert np.all(diffs < 0.0), f"HNR not strictly decreasing with noise: {measured}"


@pytest.mark.parametrize("f0_hz", F0S)
def test_pure_harmonic_hits_documented_ceiling(f0_hz: float) -> None:
    """A noiseless harmonic complex reads >= 30 dB, ceiling on record."""
    sample_rate_hz = 44100
    harmonic = _harmonic_complex(f0_hz, sample_rate_hz, DURATION_S, seed=3)

    estimate = summarize_hnr(hnr_track(harmonic, sample_rate_hz))
    assert estimate.status == "ok"
    assert estimate.value is not None
    print(
        f"pure harmonic f0={f0_hz:.0f}: measured {estimate.value:+.2f} dB "
        f"(floor 30 dB, ceiling {HNR_CEILING_DB} dB), "
        f"{estimate.details['n_frames_at_ceiling']} frame(s) at ceiling"
    )
    assert estimate.value >= 30.0
    assert estimate.value <= HNR_CEILING_DB
    # Ceiling behavior must be documented in details, not silently applied.
    assert estimate.details["hnr_ceiling_db"] == HNR_CEILING_DB
    assert "n_frames_at_ceiling" in estimate.details


@pytest.mark.parametrize("sample_rate_hz", SAMPLE_RATES)
def test_noise_only_is_inconclusive(sample_rate_hz: int) -> None:
    """Stationary noise carries no harmonic structure: no confident answer."""
    rng = np.random.default_rng(99)
    noise = rng.standard_normal(int(DURATION_S * sample_rate_hz))
    estimate = summarize_hnr(hnr_track(noise, sample_rate_hz))
    assert estimate.status == "inconclusive"
    assert estimate.confidence == 0.0


def test_silence_is_inconclusive() -> None:
    estimate = summarize_hnr(hnr_track(np.zeros(int(DURATION_S * 44100)), 44100))
    assert estimate.status == "inconclusive"


def test_short_and_empty_inputs_do_not_raise() -> None:
    """Signals shorter than one frame yield an empty track, then inconclusive."""
    for samples in (np.zeros(0), np.zeros(50), np.random.default_rng(5).standard_normal(300)):
        track = hnr_track(samples, 44100)
        assert track.times_s.size == 0
        estimate = summarize_hnr(track)
        assert estimate.status == "inconclusive"
        assert estimate.method == METHOD_ID


def test_malformed_arguments_raise_value_error() -> None:
    x = np.zeros(1000)
    with pytest.raises(ValueError, match="x must be 1-D"):
        hnr_track(np.zeros((10, 10)), 44100)  # not 1-D
    with pytest.raises(ValueError, match="sample_rate_hz must be positive"):
        hnr_track(x, 0)  # non-positive rate
    with pytest.raises(ValueError, match="need 0 < f0_min_hz < f0_max_hz"):
        hnr_track(x, 44100, f0_min_hz=500.0, f0_max_hz=50.0)  # inverted range
    with pytest.raises(ValueError, match="leaves fewer than 4 samples per period"):
        hnr_track(x, 44100, f0_max_hz=20000.0)  # period unresolvable


def test_formant_filtered_pulse_train_with_noise() -> None:
    """The window correction survives strong formant shaping.

    A band-limited pulse train (sum of equal-amplitude harmonics — perfectly
    periodic, unlike a rounded-sample impulse train, which would jitter) and a
    white noise are passed through the same two-pole resonator; the filter
    startup is discarded and the noise is rescaled so the *filtered* component
    energies sit at exactly 10 dB.
    """
    sample_rate_hz = 44100
    f0_hz = 110.0
    target_db = 10.0
    duration_s = 1.7
    settle_s = 0.5  # >> resonator decay time 1/(pi*bandwidth) ~ 4 ms

    t = np.arange(round(duration_s * sample_rate_hz)) / sample_rate_hz
    n_harmonics = int(0.4 * sample_rate_hz / f0_hz)
    pulses = np.zeros_like(t)
    for k in range(1, n_harmonics + 1):
        pulses += np.cos(2.0 * np.pi * k * f0_hz * t)

    # One resonator at 500 Hz with 80 Hz bandwidth, applied to BOTH components.
    pole_radius = np.exp(-np.pi * 80.0 / sample_rate_hz)
    pole_angle = 2.0 * np.pi * 500.0 / sample_rate_hz
    b = [1.0]
    a = [1.0, -2.0 * pole_radius * np.cos(pole_angle), pole_radius**2]

    rng = np.random.default_rng(2024)
    keep = slice(int(settle_s * sample_rate_hz), None)
    voiced_part = lfilter(b, a, pulses)[keep]
    noise_part = lfilter(b, a, rng.standard_normal(t.size))[keep]
    noise_part, true_db = _scale_noise_to_target(voiced_part, noise_part, target_db)

    estimate = summarize_hnr(hnr_track(voiced_part + noise_part, sample_rate_hz))
    assert estimate.status == "ok"
    assert estimate.value is not None
    error_db = estimate.value - true_db
    print(
        f"formant-filtered: target {true_db:+.2f} dB -> measured "
        f"{estimate.value:+.2f} dB, error {error_db:+.2f} dB (tolerance ±3 dB)"
    )
    assert abs(error_db) <= 3.0
