"""Acceptance tests for klattwerk.analyze, the independent referee.

Every fixture is built inline from first principles (numpy/scipy): sums of
harmonics, all-pole-biquad-filtered impulse trains with known resonances,
and noise mixes. Nothing here may come from the synthesis modules, so a
shared bug cannot validate itself.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.signal

from klattwerk.analyze import alpha_ratio, hnr, measure_f0, measure_formants

SR = 44100


def harmonic_complex(f0: float, dur: float = 0.5, sr: int = SR, n_harm: int = 12) -> np.ndarray:
    """Sum of the first ``n_harm`` harmonics of ``f0`` with 1/k amplitudes."""
    t = np.arange(round(dur * sr)) / sr
    x = np.zeros_like(t)
    for k in range(1, n_harm + 1):
        if k * f0 >= sr / 2.0:
            break
        x += np.sin(2.0 * math.pi * k * f0 * t) / k
    return x / np.max(np.abs(x))


def impulse_train(f0: float, dur: float, sr: int = SR) -> np.ndarray:
    """Unit impulses every ``sr / f0`` samples (rounded per period start)."""
    n = round(dur * sr)
    x = np.zeros(n)
    idx = np.round(np.arange(0.0, n, sr / f0)).astype(int)
    x[idx[idx < n]] = 1.0
    return x


def resonator(x: np.ndarray, f: float, bw: float, sr: int = SR) -> np.ndarray:
    """Textbook all-pole two-pole digital resonator at ``f`` Hz, ``bw`` Hz wide."""
    t = 1.0 / sr
    r = math.exp(-math.pi * bw * t)
    b1 = 2.0 * r * math.cos(2.0 * math.pi * f * t)
    b2 = -(r * r)
    return scipy.signal.lfilter([1.0 - b1 - b2], [1.0, -b1, -b2], x)


def vowel_like(
    f0: float,
    formants: tuple[float, ...],
    bandwidths: tuple[float, ...],
    dur: float = 0.5,
    sr: int = SR,
) -> np.ndarray:
    """Impulse train pushed through cascaded resonators with known F/BW."""
    x = impulse_train(f0, dur, sr)
    for f, bw in zip(formants, bandwidths, strict=True):
        x = resonator(x, f, bw, sr)
    return x / np.max(np.abs(x))


class TestMeasureF0:
    def test_220_harmonic_complex_within_1_percent(self):
        f = measure_f0(harmonic_complex(220.0), SR)
        assert abs(f - 220.0) / 220.0 < 0.01

    @pytest.mark.parametrize("f0", [100.0, 150.0, 220.0, 280.0, 350.0])
    def test_range_100_to_350(self, f0):
        f = measure_f0(harmonic_complex(f0, dur=0.4), SR)
        assert abs(f - f0) / f0 < 0.01

    def test_robust_to_added_noise(self):
        x = harmonic_complex(220.0)
        rng = np.random.default_rng(7)
        noise = rng.standard_normal(x.size)
        noise *= 0.3 * np.sqrt(np.mean(x**2)) / np.sqrt(np.mean(noise**2))
        f = measure_f0(x + noise, SR)
        assert abs(f - 220.0) / 220.0 < 0.01

    def test_scale_invariant(self):
        x = harmonic_complex(180.0)
        assert measure_f0(1e-3 * x, SR) == pytest.approx(measure_f0(x, SR), rel=1e-6)

    def test_silence_is_nan(self):
        assert math.isnan(measure_f0(np.zeros(SR // 2), SR))

    def test_noise_is_nan(self):
        rng = np.random.default_rng(0)
        assert math.isnan(measure_f0(rng.standard_normal(SR // 2), SR))

    def test_dc_is_nan(self):
        assert math.isnan(measure_f0(0.5 * np.ones(SR // 2), SR))

    def test_short_input_is_nan_not_crash(self):
        assert math.isnan(measure_f0(np.zeros(50), SR))
        assert math.isnan(measure_f0(np.ones(3), SR))
        assert math.isnan(measure_f0(np.zeros(0), SR))


class TestMeasureFormants:
    @pytest.mark.parametrize(
        ("f0", "formants", "bandwidths"),
        [
            (120.0, (700.0, 1200.0, 2600.0), (80.0, 100.0, 130.0)),
            (100.0, (500.0, 1500.0, 2500.0), (60.0, 90.0, 120.0)),
        ],
    )
    def test_known_resonances_within_5_percent(self, f0, formants, bandwidths):
        x = vowel_like(f0, formants, bandwidths)
        measured = measure_formants(x, SR)
        assert len(measured) == 3
        for got, want in zip(measured, formants, strict=True):
            assert abs(got - want) / want < 0.05

    def test_sorted_ascending(self):
        measured = measure_formants(
            vowel_like(110.0, (650.0, 1100.0, 2400.0), (90.0, 110.0, 140.0)), SR
        )
        assert measured == sorted(measured)

    def test_n_formants_two(self):
        x = vowel_like(120.0, (700.0, 1200.0, 2600.0), (80.0, 100.0, 130.0))
        measured = measure_formants(x, SR, n_formants=2)
        assert len(measured) == 2
        assert abs(measured[0] - 700.0) / 700.0 < 0.05
        assert abs(measured[1] - 1200.0) / 1200.0 < 0.05

    def test_sparse_harmonics_no_catastrophic_slot_error(self):
        # f0=220 leaves wide gaps between harmonics; "filler" LPC poles must
        # not displace F3 (regression test for the bandwidth threshold).
        x = vowel_like(220.0, (700.0, 1200.0, 2600.0), (80.0, 100.0, 130.0))
        measured = measure_formants(x, SR)
        for got, want in zip(measured, (700.0, 1200.0, 2600.0), strict=True):
            assert abs(got - want) / want < 0.08

    def test_five_formant_frame_recovers_lowest_three(self):
        x = vowel_like(
            120.0,
            (500.0, 1500.0, 2500.0, 3300.0, 3850.0),
            (60.0, 90.0, 120.0, 200.0, 250.0),
        )
        measured = measure_formants(x, SR)
        for got, want in zip(measured, (500.0, 1500.0, 2500.0), strict=True):
            assert abs(got - want) / want < 0.05

    def test_low_f1_with_realistic_source_tilt(self):
        # A -6 dB/oct excitation slope (glottal source + radiation) keeps the
        # LPC envelope from being pulled to the harmonic above a low F1.
        x = impulse_train(120.0, 0.5)
        a = math.exp(-2.0 * math.pi * 100.0 / SR)
        x = scipy.signal.lfilter([1.0 - a], [1.0, -a], x)
        for f, bw in ((300.0, 60.0), (870.0, 90.0), (2250.0, 120.0)):
            x = resonator(x, f, bw)
        measured = measure_formants(x, SR)
        for got, want in zip(measured, (300.0, 870.0, 2250.0), strict=True):
            assert abs(got - want) / want < 0.05

    def test_silence_is_all_nan(self):
        measured = measure_formants(np.zeros(SR // 2), SR)
        assert len(measured) == 3
        assert all(math.isnan(v) for v in measured)

    def test_short_and_dc_inputs_are_all_nan(self):
        assert all(math.isnan(v) for v in measure_formants(np.zeros(16), SR))
        assert all(math.isnan(v) for v in measure_formants(np.ones(SR // 4), SR))


class TestAlphaRatio:
    def test_tilt_lowers_alpha_ratio(self):
        x = harmonic_complex(220.0, n_harm=30)
        a = math.exp(-2.0 * math.pi * 500.0 / SR)
        tilted = scipy.signal.lfilter([1.0 - a], [1.0, -a], x)
        alpha_clean = alpha_ratio(x, SR)
        alpha_tilted = alpha_ratio(tilted, SR)
        assert math.isfinite(alpha_clean)
        assert math.isfinite(alpha_tilted)
        assert alpha_tilted < alpha_clean - 3.0

    def test_silence_is_nan(self):
        assert math.isnan(alpha_ratio(np.zeros(SR // 2), SR))


class TestHnr:
    def test_clean_high_and_above_noisy(self):
        clean = harmonic_complex(220.0)
        rng = np.random.default_rng(11)
        noise = rng.standard_normal(clean.size)
        noise *= 0.3 * np.sqrt(np.mean(clean**2)) / np.sqrt(np.mean(noise**2))
        h_clean = hnr(clean, SR)
        h_noisy = hnr(clean + noise, SR)
        assert h_clean > 20.0
        assert h_noisy < h_clean - 5.0

    def test_silence_is_nan(self):
        assert math.isnan(hnr(np.zeros(SR // 2), SR))

    def test_noise_is_nan(self):
        rng = np.random.default_rng(3)
        assert math.isnan(hnr(rng.standard_normal(SR // 2), SR))
