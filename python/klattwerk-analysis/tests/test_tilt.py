"""Tilt estimator tests: calibrated extra low-pass tilt applied in-test.

The test signal is a pulse train through a cascade of second-order
resonators, both built inline from first principles. Extra tilt is applied
with an *exact* zero-phase magnitude filter: the analog one-pole law
``|H(f)| = 1 / sqrt(1 + (f/fc)^2)`` multiplied onto the rFFT, with ``fc``
solved so that the attenuation at 3 kHz relative to DC is exactly the
target value. This sidesteps bilinear warping, so the applied tilt is known
to machine precision.

The estimator's honest claim (public contract) is monotonicity in true
extra tilt and approximate linearity in tilt differences — so the
assertions are: strictly increasing estimates over {0, 6, 12, 20} dB, and
pairwise estimate differences within +/-3 dB of the applied differences.
Absolute values are recorded but not asserted.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy import signal as sps

from klattwerk_analysis.tilt import residual_tilt_db_at_3khz

FS = 44100
F0 = 125.0
PATTERN = ((500.0, 60.0), (1500.0, 90.0), (2500.0, 120.0))


def _voiced_signal() -> np.ndarray:
    """Pulse train at F0 through a fixed three-resonator cascade."""
    n = FS  # 1.0 s
    x = np.zeros(n)
    positions = np.round(np.arange(0.0, n - 1, FS / F0)).astype(int)
    x[positions] = 1.0
    for frequency, bandwidth in PATTERN:
        r = np.exp(-np.pi * bandwidth / FS)
        theta = 2.0 * np.pi * frequency / FS
        x = sps.lfilter([1.0], [1.0, -2.0 * r * np.cos(theta), r * r], x)
    return x


def _apply_exact_tilt(x: np.ndarray, fs: int, attenuation_db_at_3khz: float) -> np.ndarray:
    """Apply the one-pole magnitude law exactly, calibrated at 3 kHz.

    ``A = 10 log10(1 + (3000/fc)^2)`` inverts to
    ``fc = 3000 / sqrt(10^(A/10) - 1)``; the magnitude response is applied
    zero-phase in the frequency domain, so the achieved attenuation at
    3 kHz relative to DC equals ``A`` by construction.
    """
    if attenuation_db_at_3khz <= 0.0:
        return x.copy()
    fc = 3000.0 / np.sqrt(10.0 ** (attenuation_db_at_3khz / 10.0) - 1.0)
    freqs = np.fft.rfftfreq(x.size, 1.0 / fs)
    magnitude = 1.0 / np.sqrt(1.0 + np.square(freqs / fc))
    return np.fft.irfft(np.fft.rfft(x) * magnitude, x.size)


class TestTiltRecovery:
    def test_monotone_and_difference_calibrated(self) -> None:
        applied = [0.0, 6.0, 12.0, 20.0]
        base = _voiced_signal()
        estimates = []
        for tilt_db in applied:
            result = residual_tilt_db_at_3khz(_apply_exact_tilt(base, FS, tilt_db), FS, f0_hz=F0)
            assert result.status == "ok", f"tilt={tilt_db} dB: {result.details}"
            estimates.append(result.value)
            print(
                f"applied={tilt_db:5.1f} dB -> estimated={result.value:6.2f} dB "
                f"(fc={result.details['fc_hz']:.0f} Hz, "
                f"fit_rms={result.details['fit_rms_db']:.2f} dB)"
            )

        diffs = np.diff(estimates)
        assert np.all(diffs > 0.0), f"estimates not strictly increasing: {estimates}"

        worst = 0.0
        for i, j in itertools.combinations(range(len(applied)), 2):
            estimated_diff = estimates[j] - estimates[i]
            applied_diff = applied[j] - applied[i]
            error = estimated_diff - applied_diff
            worst = max(worst, abs(error))
            print(
                f"pair ({applied[i]:.0f}, {applied[j]:.0f}) dB: applied diff="
                f"{applied_diff:5.1f} estimated diff={estimated_diff:5.2f} error={error:+.2f} dB"
            )
            assert abs(error) <= 3.0, (
                f"difference error {error:+.2f} dB exceeds +/-3 dB for pair "
                f"({applied[i]}, {applied[j]})"
            )
        print(f"worst pairwise difference error: {worst:.2f} dB (tol 3.0 dB)")

    def test_works_without_f0_via_periodicity_gate(self) -> None:
        """With no F0 supplied, a clearly voiced signal still yields ok."""
        result = residual_tilt_db_at_3khz(_voiced_signal(), FS)
        assert result.status == "ok"
        assert result.details["spectrum"] == "welch"


class TestHonestyGates:
    """Saturated or unsupported fits must never be reported "ok"."""

    def test_pure_tone_tilt_not_ok(self) -> None:
        """A pure tone has no source spectrum in the fit band; any tilt
        number would be a numerical-floor artifact (and was observed to be
        dtype-dependent before these gates existed)."""
        t = np.arange(FS) / FS
        x = 0.3 * np.sin(2.0 * np.pi * 200.0 * t)
        for f0 in (None, 200.0):
            result = residual_tilt_db_at_3khz(x, FS, f0_hz=f0)
            assert result.status != "ok", f"f0={f0}: value={result.value} {result.details}"
            print(f"pure tone f0={f0}: {result.details.get('reason', '')}")

    def test_band_limited_voiced_tilt_inconclusive_with_bounds(self) -> None:
        """Voiced content band-limited below 3 kHz cannot support an
        attenuation-at-3-kHz claim; the result must be inconclusive and the
        fc search bounds must be on record so saturation is recognizable."""
        x = _voiced_signal()
        spectrum = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(x.size, 1.0 / FS)
        spectrum[freqs > 2800.0] = 0.0
        limited = np.fft.irfft(spectrum, x.size)
        result = residual_tilt_db_at_3khz(limited, FS, f0_hz=F0)
        assert result.status == "inconclusive", f"{result.value} {result.details}"
        assert "fc_search_low_hz" in result.details
        assert "fc_search_high_hz" in result.details
        print(f"band-limited voiced: {result.details['reason']}")

    def test_ok_results_record_search_bounds(self) -> None:
        result = residual_tilt_db_at_3khz(_voiced_signal(), FS, f0_hz=F0)
        assert result.status == "ok"
        assert result.details["fc_search_low_hz"] < result.details["fc_search_high_hz"]


class TestHardSignalsAndArguments:
    def test_silence_is_inconclusive(self) -> None:
        result = residual_tilt_db_at_3khz(np.zeros(FS), FS)
        assert result.status == "inconclusive"
        assert result.value is None

    def test_unvoiced_noise_is_inconclusive_without_f0(self) -> None:
        noise = np.random.default_rng(7).standard_normal(FS)
        result = residual_tilt_db_at_3khz(noise, FS)
        assert result.status == "inconclusive"
        assert "periodicity" in result.details["reason"]

    def test_too_short_signal_is_inconclusive(self) -> None:
        result = residual_tilt_db_at_3khz(np.ones(256) * 0.1, FS)
        assert result.status == "inconclusive"

    def test_nonfinite_signal_is_failed_without_exception(self) -> None:
        x = np.ones(FS)
        x[0] = np.inf
        result = residual_tilt_db_at_3khz(x, FS)
        assert result.status == "failed"

    def test_malformed_arguments_raise(self) -> None:
        with pytest.raises(ValueError, match="x must be 1-D"):
            residual_tilt_db_at_3khz(np.zeros((10, 2)), FS)
        with pytest.raises(ValueError, match="sample_rate_hz must be positive"):
            residual_tilt_db_at_3khz(np.zeros(FS), -1)
        with pytest.raises(ValueError, match="f0_hz must be a positive finite number or None"):
            residual_tilt_db_at_3khz(np.zeros(FS), FS, f0_hz=0.0)
