"""Formant estimator tests against first-principles synthetic signals.

Every signal here is built inline from published DSP building blocks: a
cascade of second-order all-pole resonators (poles placed directly from the
target frequency/bandwidth), excited by either a repetitive pulse train or
white noise. Nothing is shared with any code that could produce the signals
this analyzer will meet in production.

Tolerances follow the estimator's honest claims: pole frequencies within 3%
for noise excitation and 5% for pulse trains (harmonic sampling bias is
real), bandwidths within 40% for narrow resonances under noise excitation
(LPC bandwidths are rough — the claim is sanity, not precision).
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal as sps

from klattwerk_analysis.formants import _burg_lpc, estimate_formants

FS = 44100

# Fixed resonator patterns (frequency Hz, bandwidth Hz), strictly ascending.
PATTERN_3 = ((500.0, 60.0), (1500.0, 90.0), (2500.0, 120.0))
PATTERN_5 = ((700.0, 80.0), (1100.0, 90.0), (2500.0, 120.0), (3500.0, 130.0), (4500.0, 140.0))


def _resonator_cascade(
    excitation: np.ndarray, fs: int, poles: tuple[tuple[float, float], ...]
) -> np.ndarray:
    """Run ``excitation`` through second-order all-pole resonators in series.

    Each stage has poles at radius ``r = exp(-pi * B / fs)`` and angle
    ``2*pi*F/fs`` — the textbook digital resonator, denominator
    ``1 - 2 r cos(theta) z^-1 + r^2 z^-2``.
    """
    y = np.asarray(excitation, dtype=np.float64)
    for frequency, bandwidth in poles:
        r = np.exp(-np.pi * bandwidth / fs)
        theta = 2.0 * np.pi * frequency / fs
        y = sps.lfilter([1.0], [1.0, -2.0 * r * np.cos(theta), r * r], y)
    return y


def _pulse_train(fs: int, f0: float, duration_s: float) -> np.ndarray:
    """Unit impulses at (rounded) multiples of the pitch period."""
    n = int(fs * duration_s)
    x = np.zeros(n)
    positions = np.round(np.arange(0.0, n - 1, fs / f0)).astype(int)
    x[positions] = 1.0
    return x


def _white_noise(fs: int, duration_s: float, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(int(fs * duration_s))


def _check_pattern(
    pattern: tuple[tuple[float, float], ...],
    excitation: np.ndarray,
    freq_tol: float,
    bw_tol: float | None,
    f0_hz: float | None,
    label: str,
) -> None:
    x = _resonator_cascade(excitation, FS, pattern)
    result = estimate_formants(x, FS, n_formants=len(pattern), f0_hz=f0_hz)
    assert result.status == "ok", f"{label}: expected ok, got {result.status} ({result.details})"
    for k, (true_f, true_b) in enumerate(pattern):
        est_f = result.frequencies[k]
        assert est_f.status == "ok", f"{label}: slot {k + 1} not ok: {est_f.details}"
        rel_f = abs(est_f.value - true_f) / true_f
        print(
            f"{label}: F{k + 1} true={true_f:.0f} Hz est={est_f.value:.1f} Hz "
            f"error={100 * rel_f:.2f}% (tol {100 * freq_tol:.0f}%)"
        )
        assert rel_f <= freq_tol, (
            f"{label}: F{k + 1} error {100 * rel_f:.2f}% exceeds {100 * freq_tol:.0f}%"
        )
        if bw_tol is not None and true_b <= 300.0:
            est_b = result.bandwidths[k]
            assert est_b.status == "ok"
            rel_b = abs(est_b.value - true_b) / true_b
            print(
                f"{label}: B{k + 1} true={true_b:.0f} Hz est={est_b.value:.1f} Hz "
                f"error={100 * rel_b:.1f}% (tol {100 * bw_tol:.0f}%)"
            )
            assert rel_b <= bw_tol, (
                f"{label}: B{k + 1} error {100 * rel_b:.1f}% exceeds {100 * bw_tol:.0f}%"
            )


class TestBurgRecursion:
    def test_recovers_known_ar4_coefficients(self) -> None:
        """Burg on a long realization of a fixed AR(4) process.

        The process is defined directly by its poles (two damped resonant
        pairs); coefficients are recovered within 2% with 200k samples.
        """
        poles = [
            0.95 * np.exp(1j * 0.4 * np.pi),
            0.95 * np.exp(-1j * 0.4 * np.pi),
            0.85 * np.exp(1j * 0.8 * np.pi),
            0.85 * np.exp(-1j * 0.8 * np.pi),
        ]
        a_true = np.poly(poles).real
        rng = np.random.default_rng(1234)
        x = sps.lfilter([1.0], a_true, rng.standard_normal(201_000))[1_000:]
        a_est = _burg_lpc(x, 4)
        for i in range(1, 5):
            rel = abs(a_est[i] - a_true[i]) / abs(a_true[i])
            print(f"AR(4) a[{i}]: true={a_true[i]:+.4f} est={a_est[i]:+.4f} error={100 * rel:.3f}%")
            assert rel <= 0.02, f"a[{i}] error {100 * rel:.3f}% exceeds 2%"

    def test_rejects_too_short_frame(self) -> None:
        with pytest.raises(ValueError, match="cannot support order 8"):
            _burg_lpc(np.zeros(4), 8)


class TestFormantRecovery:
    def test_three_formants_noise_excitation(self) -> None:
        noise = _white_noise(FS, 1.0, seed=101)
        _check_pattern(PATTERN_3, noise, 0.03, 0.40, None, "3f/noise")

    def test_three_formants_pulse_excitation(self) -> None:
        pulses = _pulse_train(FS, 125.0, 1.0)
        _check_pattern(PATTERN_3, pulses, 0.05, None, 125.0, "3f/pulse")

    def test_five_formants_noise_excitation(self) -> None:
        noise = _white_noise(FS, 1.0, seed=202)
        _check_pattern(PATTERN_5, noise, 0.03, 0.40, None, "5f/noise")

    def test_five_formants_pulse_excitation(self) -> None:
        pulses = _pulse_train(FS, 140.0, 1.0)
        _check_pattern(PATTERN_5, pulses, 0.05, None, 140.0, "5f/pulse")


class TestOrderingAndSlots:
    def test_estimates_strictly_ascending(self) -> None:
        x = _resonator_cascade(_white_noise(FS, 1.0, seed=303), FS, PATTERN_5)
        result = estimate_formants(x, FS, n_formants=5)
        ok_values = [e.value for e in result.frequencies if e.status == "ok"]
        assert len(ok_values) >= 2
        diffs = np.diff(ok_values)
        assert np.all(diffs > 0.0), f"estimates not strictly ascending: {ok_values}"

    def test_three_resonators_with_five_slots_leaves_upper_slots_inconclusive(self) -> None:
        """No hallucination: absent resonances must not become confident values."""
        x = _resonator_cascade(_white_noise(FS, 1.0, seed=404), FS, PATTERN_3)
        result = estimate_formants(x, FS, n_formants=5)
        assert result.status == "inconclusive"
        assert len(result.frequencies) == 5
        ok_slots = [k for k, e in enumerate(result.frequencies) if e.status == "ok"]
        weak_slots = [k for k, e in enumerate(result.frequencies) if e.status == "inconclusive"]
        print(f"slots ok={ok_slots} inconclusive={weak_slots}")
        # The three true resonances should be found in the three lowest slots...
        for k, (true_f, _) in enumerate(PATTERN_3):
            estimate = result.frequencies[k]
            assert estimate.status == "ok", f"slot {k + 1} lost the true resonance"
            assert abs(estimate.value - true_f) / true_f <= 0.03
        # ...and at least one upper slot must decline to invent a formant.
        assert weak_slots, "all five slots reported ok for a three-resonator signal"
        assert result.frequencies[4].status == "inconclusive"


class TestSignalEvidence:
    """No confident formants without spectral evidence in the audio.

    Spare Burg poles modeling a numerical floor are perfectly stable across
    frames, so track stability alone must never earn an "ok": these inputs
    contain no formants (or fewer than requested), and every confident slot
    they produce would be an estimator artifact reported as a measurement.
    """

    def test_pure_tone_yields_no_phantom_formants(self) -> None:
        t = np.arange(FS) / FS
        x = 0.3 * np.sin(2.0 * np.pi * 200.0 * t)
        for f0 in (None, 200.0):
            result = estimate_formants(x, FS, f0_hz=f0)
            assert result.status == "inconclusive", f"f0={f0}: {result.status}"
            for k, estimate in enumerate(result.frequencies):
                if estimate.status == "ok":
                    # Only the tone itself may be mistaken for a resonance;
                    # anything away from 200 Hz is a phantom.
                    assert estimate.value <= 300.0, (
                        f"f0={f0}: phantom formant {estimate.value:.0f} Hz ok in slot {k + 1}"
                    )

    def test_dc_plus_tiny_noise_yields_no_ok_slots(self) -> None:
        rng = np.random.default_rng(99)
        x = 1.0 + 1e-6 * rng.standard_normal(FS)
        result = estimate_formants(x, FS)
        assert result.status == "inconclusive"
        for estimate in (*result.frequencies, *result.bandwidths):
            assert estimate.status != "ok", f"floor artifact reported ok: {estimate}"

    def test_two_close_resonators_low_slot_profile_no_phantom(self) -> None:
        """n_formants=2 with two close resonators must not invent a high F2.

        With only two slots and candidates to spare, the tracker always
        fills both slots; the evidence gate must catch a slot that settles
        on a reference-hugging pole with no spectral peak under it.
        """
        x = _resonator_cascade(_white_noise(FS, 1.0, seed=606), FS, ((500.0, 60.0), (620.0, 70.0)))
        result = estimate_formants(x, FS, n_formants=2, ceiling_hz=2500.0)
        for k, estimate in enumerate(result.frequencies):
            if estimate.status == "ok":
                assert 400.0 <= estimate.value <= 700.0, (
                    f"slot {k + 1}: ok at {estimate.value:.0f} Hz, but the signal has "
                    "resonators only at 500/620 Hz"
                )


class TestHardSignalsAndArguments:
    def test_silence_is_inconclusive(self) -> None:
        result = estimate_formants(np.zeros(FS), FS)
        assert result.status == "inconclusive"
        assert all(e.status == "inconclusive" for e in result.frequencies)
        assert all(e.value is None for e in result.frequencies)

    def test_very_short_signal_is_inconclusive(self) -> None:
        result = estimate_formants(np.ones(64) * 0.1, FS)
        assert result.status == "inconclusive"

    def test_nonfinite_signal_is_failed_without_exception(self) -> None:
        x = np.ones(FS)
        x[100] = np.nan
        result = estimate_formants(x, FS)
        assert result.status == "failed"

    def test_malformed_arguments_raise(self) -> None:
        with pytest.raises(ValueError, match="x must be 1-D"):
            estimate_formants(np.zeros((10, 2)), FS)
        with pytest.raises(ValueError, match="sample_rate_hz must be positive"):
            estimate_formants(np.zeros(FS), 0)
        with pytest.raises(ValueError, match=r"n_formants must be in \[1, 9\]"):
            estimate_formants(np.zeros(FS), FS, n_formants=0)
        with pytest.raises(ValueError, match=r"ceiling_hz must be in \(100, sample_rate_hz/2\]"):
            estimate_formants(np.zeros(FS), FS, ceiling_hz=40000.0)
        with pytest.raises(ValueError, match="f0_hz must be a positive finite number or None"):
            estimate_formants(np.zeros(FS), FS, f0_hz=-1.0)
