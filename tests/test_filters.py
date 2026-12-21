"""Acceptance tests for klattwerk.filters: resonators, cascade, radiation."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy.signal import lfilter, lfiltic, welch

from independent.dsp_reference import cascade_frequency_response, pole_angle, pole_radius
from klattwerk.filters import all_pole, apply_cascade, radiation, resonator_coeffs
from klattwerk.params import SynthConfig


def _impulse(n: int) -> np.ndarray:
    x = np.zeros(n)
    x[0] = 1.0
    return x


def _resonate(x: np.ndarray, f: float, bw: float, sr: int) -> np.ndarray:
    """One-shot single resonator via scipy.lfilter (reference path)."""
    a, b, c = resonator_coeffs(f, bw, sr)
    return lfilter([a], [1.0, -b, -c], x)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


class TestResonatorCoeffs:
    def test_matches_literature_formulas(self) -> None:
        """A, B, C reproduce Klatt (1980), re-derived independently here."""
        for f, bw, sr in ((500.0, 60.0, 10000), (1500.0, 100.0, 44100), (250.0, 40.0, 22050)):
            t = 1.0 / sr
            c_ref = -math.exp(-2.0 * math.pi * bw * t)
            b_ref = 2.0 * math.exp(-math.pi * bw * t) * math.cos(2.0 * math.pi * f * t)
            a_ref = 1.0 - b_ref - c_ref
            a, b, c = resonator_coeffs(f, bw, sr)
            assert math.isclose(a, a_ref, rel_tol=1e-12)
            assert math.isclose(b, b_ref, rel_tol=1e-12)
            assert math.isclose(c, c_ref, rel_tol=1e-12)

    def test_known_values(self) -> None:
        """Spot-check against independently computed numeric values."""
        a, b, c = resonator_coeffs(500.0, 50.0, 10000)
        assert a == pytest.approx(0.09660427545921302, rel=1e-12)
        assert b == pytest.approx(1.8724681508455976, rel=1e-12)
        assert c == pytest.approx(-0.9690724263048106, rel=1e-12)
        a, b, c = resonator_coeffs(1500.0, 100.0, 44100)
        assert a == pytest.approx(0.04522741464455915, rel=1e-12)
        assert b == pytest.approx(1.9406260161581488, rel=1e-12)
        assert c == pytest.approx(-0.9858534308027079, rel=1e-12)

    def test_unity_dc_gain_and_stability(self) -> None:
        """A = 1 - B - C gives H(0) = 1; the impulse response decays."""
        h = _resonate(_impulse(20000), 700.0, 90.0, 10000)
        assert np.sum(h) == pytest.approx(1.0, abs=1e-6)
        assert np.max(np.abs(h[-100:])) < 1e-9


class TestSingleResonatorSpectrum:
    def test_impulse_response_peaks_at_f(self) -> None:
        sr, n = 10000, 16384
        for f, bw in ((500.0, 60.0), (2000.0, 150.0)):
            h = _resonate(_impulse(n), f, bw, sr)
            mag = np.abs(np.fft.rfft(h))
            freqs = np.fft.rfftfreq(n, 1.0 / sr)
            peak = freqs[np.argmax(mag)]
            assert abs(peak - f) <= 3.0 * sr / n

    def test_minus3db_bandwidth_close_to_bw(self) -> None:
        sr, n = 10000, 32768
        f, bw = 1500.0, 100.0
        h = _resonate(_impulse(n), f, bw, sr)
        mag = np.abs(np.fft.rfft(h))
        df = sr / n
        peak_idx = int(np.argmax(mag))
        below = np.flatnonzero(mag < mag[peak_idx] / math.sqrt(2.0))
        left = below[below < peak_idx].max()
        right = below[below > peak_idx].min()
        width = (right - left) * df
        assert 0.7 * bw < width < 1.3 * bw


@pytest.mark.parametrize("sr", [44100, 48000])
@pytest.mark.parametrize(
    ("frequency_range", "bandwidth_range"),
    [
        pytest.param((200.0, 1100.0), (30.0, 250.0), id="F1"),
        pytest.param((500.0, 3000.0), (40.0, 300.0), id="F2"),
        pytest.param((1500.0, 3600.0), (60.0, 400.0), id="F3"),
        pytest.param((2500.0, 4800.0), (100.0, 500.0), id="F4"),
        pytest.param((3000.0, 5600.0), (100.0, 500.0), id="F5"),
    ],
)
def test_resonator_poles_and_peak_across_lab_ranges(
    sr: int, frequency_range: tuple[float, float], bandwidth_range: tuple[float, float]
) -> None:
    """Check the poles and isolated section peak from model-v1 §14 and PROVENANCE §2."""
    config = SynthConfig(sample_rate=sr)
    impulse = _impulse(16384)
    fft_size = 2**18
    bins = np.fft.rfftfreq(fft_size, 1.0 / sr)
    for frequency, bandwidth in itertools.product(
        np.linspace(*frequency_range, num=3), np.linspace(*bandwidth_range, num=3)
    ):
        radius = pole_radius(bandwidth, sr)
        theta = pole_angle(frequency, sr)
        _, b, c = resonator_coeffs(frequency, bandwidth, sr)
        poles = np.roots([1.0, -b, -c])
        assert np.all(np.abs(poles) < 1.0)
        np.testing.assert_allclose(np.abs(poles), radius, rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.abs(np.angle(poles)), theta, rtol=0, atol=1e-12)

        peak_cosine = (1.0 + radius**2) * np.cos(theta) / (2.0 * radius)
        expected_peak_hz = np.arccos(np.clip(peak_cosine, -1.0, 1.0)) * sr / (2.0 * np.pi)
        response = apply_cascade(impulse, np.array([[frequency]]), np.array([[bandwidth]]), config)
        peak_hz = bins[np.argmax(np.abs(np.fft.rfft(response, n=fft_size)))]
        assert peak_hz == pytest.approx(expected_peak_hz, abs=0.1)


class TestApplyCascade:
    def test_two_resonator_cascade_shows_both_peaks(self) -> None:
        """A 500/2000 Hz cascade shows two distinct spectral peaks.

        A single parameter frame drives the whole signal, which also
        exercises the defensive clamp-to-last-frame indexing.
        """
        config = SynthConfig(sample_rate=10000)
        n = 8192
        formants = np.array([[500.0, 2000.0]])
        bandwidths = np.array([[80.0, 120.0]])
        y = apply_cascade(_impulse(n), formants, bandwidths, config)
        mag_db = 20.0 * np.log10(np.abs(np.fft.rfft(y)) + 1e-12)
        freqs = np.fft.rfftfreq(n, 1.0 / config.sample_rate)

        def band_peak(lo: float, hi: float) -> tuple[float, float]:
            band = (freqs >= lo) & (freqs <= hi)
            idx = np.flatnonzero(band)[np.argmax(mag_db[band])]
            return float(freqs[idx]), float(mag_db[idx])

        p1, m1 = band_peak(300.0, 700.0)
        p2, m2 = band_peak(1700.0, 2300.0)
        _, trough = band_peak(1240.0, 1260.0)
        assert 400.0 < p1 < 600.0
        assert 1800.0 < p2 < 2200.0
        assert m1 > trough + 6.0
        assert m2 > trough + 6.0

    def test_constant_params_match_oneshot_lfilter(self) -> None:
        """Frame-blocked processing with carried state == continuous lfilter.

        The signal length is not a multiple of hop (partial final block)
        and the parameter arrays have more rows than blocks needed.
        """
        config = SynthConfig()  # 44100 Hz, hop = 220
        rng = np.random.default_rng(0)
        n = 220 * 40 + 37
        x = rng.standard_normal(n)
        fs = (500.0, 1500.0, 2500.0, 3300.0, 3850.0)
        bws = (80.0, 90.0, 120.0, 200.0, 250.0)
        formants = np.tile(fs, (60, 1))
        bandwidths = np.tile(bws, (60, 1))
        y = apply_cascade(x, formants, bandwidths, config)
        ref = x
        for f, bw in zip(fs, bws, strict=True):
            ref = _resonate(ref, f, bw, config.sample_rate)
        assert y.shape == x.shape
        assert np.allclose(y, ref, rtol=1e-10, atol=1e-12)

    def test_short_signal_single_partial_block(self) -> None:
        """A signal shorter than one hop still matches the one-shot path."""
        config = SynthConfig()  # hop = 220
        rng = np.random.default_rng(1)
        x = rng.standard_normal(7)
        formants = np.array([[500.0, 1500.0, 2500.0, 3300.0, 3850.0]])
        bandwidths = np.array([[80.0, 90.0, 120.0, 200.0, 250.0]])
        y = apply_cascade(x, formants, bandwidths, config)
        ref = x
        for f, bw in zip(formants[0], bandwidths[0], strict=True):
            ref = _resonate(ref, f, bw, config.sample_rate)
        assert np.allclose(y, ref, rtol=1e-10, atol=1e-12)

    def test_swept_resonator_peak_follows_sweep(self) -> None:
        """A resonator swept 500 -> 1500 Hz moves its spectral peak."""
        config = SynthConfig(sample_rate=10000)
        sr, hop = config.sample_rate, config.hop
        n = 2 * sr
        n_frames = -(-n // hop)
        formants = np.linspace(500.0, 1500.0, n_frames)[:, None]
        bandwidths = np.full((n_frames, 1), 100.0)
        rng = np.random.default_rng(2)
        y = apply_cascade(rng.standard_normal(n), formants, bandwidths, config)

        def psd_peak(seg: np.ndarray) -> float:
            freqs, psd = welch(seg, fs=sr, nperseg=1024)
            keep = freqs >= 100.0
            return float(freqs[keep][np.argmax(psd[keep])])

        peak_early = psd_peak(y[: n // 4])
        peak_late = psd_peak(y[-n // 4 :])
        assert 300.0 < peak_early < 900.0
        assert 1100.0 < peak_late < 1700.0
        assert peak_late - peak_early > 400.0

    def test_empty_input_and_bad_shapes(self) -> None:
        config = SynthConfig()
        formants = np.array([[500.0, 1500.0, 2500.0, 3300.0, 3850.0]])
        bandwidths = np.array([[80.0, 90.0, 120.0, 200.0, 250.0]])
        out = apply_cascade(np.array([]), formants, bandwidths, config)
        assert out.shape == (0,)
        with pytest.raises(ValueError, match=r"formants .* and bandwidths .* must match"):
            apply_cascade(np.zeros(100), formants, bandwidths[:, :4], config)
        with pytest.raises(ValueError, match="x must be one-dimensional"):
            apply_cascade(np.zeros((10, 2)), formants, bandwidths, config)


@pytest.mark.parametrize("sample_rate", [44100, 48000])
def test_impulse_matches_cascade_and_radiation_transfer_functions(sample_rate: int) -> None:
    # The slowest section (60 Hz bandwidth) has decayed below roundoff by this length.
    n_samples = 16384
    impulse = _impulse(n_samples)
    frequencies = np.fft.rfftfreq(n_samples, 1.0 / sample_rate)
    formants = np.array([[700.0, 1100.0, 2500.0, 3300.0, 4500.0]])
    bandwidths = np.array([[60.0, 90.0, 120.0, 180.0, 250.0]])
    cascaded = apply_cascade(impulse, formants, bandwidths, SynthConfig(sample_rate=sample_rate))

    cascade_response = cascade_frequency_response(
        formants[0], bandwidths[0], sample_rate, frequencies
    )
    radiation_response = -np.expm1(-2j * np.pi * frequencies / sample_rate)
    for stage, signal, expected in (
        ("cascade", cascaded, cascade_response),
        ("radiation", radiation(impulse), radiation_response),
        ("radiated cascade", radiation(cascaded), cascade_response * radiation_response),
    ):
        measured = np.fft.rfft(signal)
        # The absolute tolerance covers FFT roundoff in strongly attenuated bins.
        np.testing.assert_allclose(measured, expected, rtol=1e-10, atol=2e-14, err_msg=stage)


class TestRadiation:
    def test_removes_dc(self) -> None:
        """Constant input yields zero output after the onset sample."""
        x = np.full(1024, 0.7)
        y = radiation(x)
        assert y.shape == x.shape
        assert y[0] == pytest.approx(0.7)
        assert np.allclose(y[1:], 0.0)

    def test_boosts_highs_relative_to_lows(self) -> None:
        """Gain follows |H(f)| = 2*sin(pi*f/sr): small at 100 Hz, large at 3 kHz."""
        sr = 10000
        tt = np.arange(4096) / sr
        lo = np.sin(2.0 * np.pi * 100.0 * tt)
        hi = np.sin(2.0 * np.pi * 3000.0 * tt)
        gain_lo = _rms(radiation(lo)) / _rms(lo)
        gain_hi = _rms(radiation(hi)) / _rms(hi)
        assert gain_hi > 5.0 * gain_lo
        assert gain_lo == pytest.approx(2.0 * math.sin(math.pi * 100.0 / sr), rel=0.05)
        assert gain_hi == pytest.approx(2.0 * math.sin(math.pi * 3000.0 / sr), rel=0.05)

    def test_length_preserved_for_edge_sizes(self) -> None:
        assert radiation(np.array([])).shape == (0,)
        assert np.allclose(radiation(np.array([2.0])), [2.0])


class TestAllPole:
    def test_block_coefficients_and_carried_history(self) -> None:
        """Hand-worked: rows switch every two samples; the last row covers the tail."""
        x = np.array([1.0, 0.0, 2.0, 0.0, 3.0])
        y = all_pole(x, np.array([0.5, 1.0]), np.array([0.5, 0.5]), np.array([0.25, 0.0]), hop=2)
        # y0 = 0.5*1; y1 = 0.5*0.5; y2 = 0.5*0.25 + 1*2 (row 2 uses y1 as history);
        # y3 = 0.5*2.125; y4 = 0.5*1.0625 + 3.
        assert y.tolist() == [0.5, 0.25, 2.125, 1.0625, 3.53125]

    def test_matches_blockwise_lfilter_with_lfiltic(self) -> None:
        """Time-varying coefficients agree with SciPy restarting each block from y history."""
        rng = np.random.default_rng(7)
        hop = 50
        x = rng.standard_normal(hop * 6 + 13)
        n_blocks = 7
        bw = rng.uniform(50.0, 300.0, n_blocks)
        f = rng.uniform(300.0, 3000.0, n_blocks)
        coeffs = [resonator_coeffs(fi, bi, 16000) for fi, bi in zip(f, bw, strict=True)]
        a, b, c = (np.array(column) for column in zip(*coeffs, strict=True))
        ref = np.empty_like(x)
        history = np.zeros(2)
        for i in range(n_blocks):
            den = [1.0, -b[i], -c[i]]
            seg, _ = lfilter(
                [a[i]], den, x[i * hop : (i + 1) * hop], zi=lfiltic([a[i]], den, history)
            )
            ref[i * hop : (i + 1) * hop] = seg
            history = np.array([seg[-1], seg[-2]])
        assert np.allclose(all_pole(x, a, b, c, hop), ref, rtol=1e-12, atol=1e-13)

    def test_one_pole_case_matches_lfilter(self) -> None:
        x = np.random.default_rng(3).standard_normal(1000)
        ref = lfilter([0.3], [1.0, -0.7], x)
        y = all_pole(x, np.array([0.3]), np.array([0.7]), np.zeros(1), hop=1000)
        assert np.allclose(y, ref, rtol=1e-12, atol=1e-14)
