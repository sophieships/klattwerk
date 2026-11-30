"""Analytic tests for the YIN F0 tracker.

Every test signal is synthesized inline from first principles — harmonic
sums, filtered impulse trains, Gaussian pulse trains — so a defect in any
other code base cannot validate itself here. Accuracy assertions print the
achieved margin next to the allowed one.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal as sps

from klattwerk_analysis.f0 import _continuity_pass, summarize_f0, track_f0

# ---------------------------------------------------------------------------
# Signal builders (first principles only)
# ---------------------------------------------------------------------------


def _blit(f0: float, fs: int, duration_s: float, max_harmonics: int = 30) -> np.ndarray:
    """Band-limited impulse train: equal-phase cosine harmonics below Nyquist.

    A sum of cosines at every multiple of ``f0`` is the textbook band-limited
    pulse train; its period is exactly ``fs / f0`` samples with no rounding.
    """
    n = round(duration_s * fs)
    t = np.arange(n) / fs
    n_harm = min(max_harmonics, int(0.45 * fs / f0))
    x = np.zeros(n)
    for h in range(1, n_harm + 1):
        x += np.cos(2.0 * np.pi * h * f0 * t) / h
    return 0.5 * x


def _harmonic_complex(f0: float, fs: int, duration_s: float, n_harm: int = 6) -> np.ndarray:
    """Sinusoid complex with 1/h rolloff and fixed non-trivial phases."""
    n = round(duration_s * fs)
    t = np.arange(n) / fs
    x = np.zeros(n)
    for h in range(1, n_harm + 1):
        x += np.sin(2.0 * np.pi * h * f0 * t + 0.7 * h) / h
    return 0.4 * x


def _filtered_impulse_train(period: int, fs: int, duration_s: float) -> np.ndarray:
    """Impulse train at an exact integer period, lowpassed with scipy.

    The integer period keeps the ground truth exact; the Butterworth lowpass
    band-limits the pulses the way any resonant shaping would.
    """
    n = round(duration_s * fs)
    x = np.zeros(n)
    x[::period] = 1.0
    b, a = sps.butter(4, 3000.0 / (fs / 2.0))
    return sps.lfilter(b, a, x)


def _gaussian_pulse_train(pulse_times_s: np.ndarray, fs: int, sigma_s: float) -> np.ndarray:
    """Gaussian pulses at arbitrary (sub-sample) times: jitter with no rounding."""
    n = int(np.ceil((pulse_times_s[-1] + 6.0 * sigma_s) * fs))
    x = np.zeros(n)
    sigma_samples = sigma_s * fs
    for t_k in pulse_times_s:
        center = t_k * fs
        lo = max(0, int(center - 5.0 * sigma_samples))
        hi = min(n, int(center + 5.0 * sigma_samples) + 1)
        idx = np.arange(lo, hi)
        x[idx] += np.exp(-0.5 * ((idx - center) / sigma_samples) ** 2)
    return x


def _add_noise_at_snr(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add white Gaussian noise scaled to a given SNR against ``x``."""
    noise = rng.standard_normal(x.size)
    signal_power = float(np.mean(np.square(x)))
    noise_power = float(np.mean(np.square(noise)))
    target = signal_power / (10.0 ** (snr_db / 10.0))
    return x + noise * np.sqrt(target / noise_power)


# ---------------------------------------------------------------------------
# Accuracy: pulse trains and sinusoid complexes across 60-450 Hz, both rates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fs", [44100, 48000])
@pytest.mark.parametrize("f0", [60.0, 110.0, 220.0, 330.0, 450.0])
@pytest.mark.parametrize("kind", ["blit", "complex"])
def test_median_f0_accuracy(fs: int, f0: float, kind: str) -> None:
    builder = _blit if kind == "blit" else _harmonic_complex
    x = builder(f0, fs, 1.0)
    estimate = summarize_f0(track_f0(x, fs))
    assert estimate.status == "ok", estimate.details
    rel_error = abs(estimate.value - f0) / f0
    print(f"{kind} fs={fs} f0={f0}: rel error {rel_error:.2e} (allowed 5.0e-03)")
    assert rel_error < 0.005


@pytest.mark.parametrize(("fs", "period"), [(44100, 441), (48000, 480)])
def test_median_f0_filtered_impulse_train(fs: int, period: int) -> None:
    f0 = fs / period  # exactly 100 Hz for both rates
    x = _filtered_impulse_train(period, fs, 1.0)
    estimate = summarize_f0(track_f0(x, fs))
    assert estimate.status == "ok", estimate.details
    rel_error = abs(estimate.value - f0) / f0
    print(f"filtered impulses fs={fs}: rel error {rel_error:.2e} (allowed 5.0e-03)")
    assert rel_error < 0.005


# ---------------------------------------------------------------------------
# Linear glide
# ---------------------------------------------------------------------------


def test_linear_glide_is_followed() -> None:
    fs = 44100
    duration = 2.0
    f_start, f_end = 120.0, 220.0
    slope = (f_end - f_start) / duration  # Hz per second
    n = round(duration * fs)
    t = np.arange(n) / fs
    # Instantaneous frequency f(t) = f_start + slope * t; phase is its integral.
    phase = 2.0 * np.pi * (f_start * t + 0.5 * slope * t**2)
    x = np.zeros(n)
    for h in range(1, 6):
        x += np.sin(h * phase) / h

    track = track_f0(x, fs)
    interior = (track.times_s > 0.2) & (track.times_s < duration - 0.2)
    voiced = interior & np.isfinite(track.values) & (track.confidence >= 0.5)
    assert np.count_nonzero(voiced) > 50
    truth = f_start + slope * track.times_s[voiced]
    rel_errors = np.abs(track.values[voiced] - truth) / truth
    worst = float(rel_errors.max())
    print(f"glide: worst interior rel error {worst:.2e} (allowed 2.0e-02)")
    assert worst < 0.02


# ---------------------------------------------------------------------------
# Octave robustness
# ---------------------------------------------------------------------------


def test_strong_second_harmonic_not_reported_octave_high() -> None:
    fs = 44100
    f0 = 140.0
    t = np.arange(int(1.5 * fs)) / fs
    # The 2nd harmonic dominates by ~9 dB; a naive peak picker would say 280 Hz.
    x = 0.35 * np.sin(2.0 * np.pi * f0 * t) + 1.0 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
    estimate = summarize_f0(track_f0(x, fs))
    assert estimate.status == "ok", estimate.details
    rel_error = abs(estimate.value - f0) / f0
    print(f"octave: estimate {estimate.value:.2f} Hz vs {f0} Hz, rel error {rel_error:.2e}")
    assert rel_error < 0.01
    assert abs(estimate.value - 2.0 * f0) / (2.0 * f0) > 0.4  # nowhere near the octave


def test_continuity_pass_repairs_isolated_octave_error_without_inventing_voicing() -> None:
    values = np.array([100.0, 100.5, 200.0, 99.5, 100.0, np.nan, np.nan])
    confidence = np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.1, 0.1])
    repaired, conf = _continuity_pass(values, confidence, 50.0, 500.0)
    assert abs(repaired[2] - 100.0) / 100.0 < 0.2  # halved back into line
    assert np.all(np.isnan(repaired[5:]))  # unvoiced frames stay unvoiced
    assert np.all(conf[5:] < 0.5)


# ---------------------------------------------------------------------------
# Silence, noise, SNR
# ---------------------------------------------------------------------------


def test_silence_yields_unvoiced_track_and_inconclusive_summary() -> None:
    fs = 44100
    track = track_f0(np.zeros(fs), fs)
    assert track.voiced_fraction() == 0.0
    estimate = summarize_f0(track)
    assert estimate.status == "inconclusive"
    assert estimate.value is None


def test_noise_only_yields_near_zero_voicing_and_inconclusive_summary() -> None:
    fs = 48000
    rng = np.random.default_rng(1234)
    track = track_f0(rng.standard_normal(fs), fs)
    vf = track.voiced_fraction()
    print(f"noise-only voiced fraction {vf:.3f} (allowed < 0.1)")
    assert vf < 0.1
    estimate = summarize_f0(track)
    assert estimate.status == "inconclusive"


def test_snr_degradation_lowers_mean_confidence_monotonically() -> None:
    fs = 44100
    rng = np.random.default_rng(99)
    clean = _harmonic_complex(150.0, fs, 1.0)

    def mean_confidence(x: np.ndarray) -> float:
        return float(np.mean(track_f0(x, fs).confidence))

    conf_clean = mean_confidence(clean)
    conf_20db = mean_confidence(_add_noise_at_snr(clean, 20.0, rng))
    conf_5db = mean_confidence(_add_noise_at_snr(clean, 5.0, rng))
    print(f"mean confidence clean={conf_clean:.3f} 20dB={conf_20db:.3f} 5dB={conf_5db:.3f}")
    assert conf_clean > conf_20db > conf_5db


# ---------------------------------------------------------------------------
# Subharmonic locks and out-of-range fundamentals must never be confident
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("f0", [130.0, 220.0, 300.0])
def test_low_hnr_never_reports_confident_submultiple(f0: float) -> None:
    """At 5 dB HNR no CMNDF dip crosses the threshold, so every frame takes
    the global-minimum fallback where the dips at tau, 2tau, 3tau are
    statistically indistinguishable. The result must be the true F0 or
    inconclusive — never a confident submultiple."""
    fs = 44100
    rng = np.random.default_rng(int(f0))
    x = _add_noise_at_snr(_harmonic_complex(f0, fs, 1.5), 5.0, rng)
    estimate = summarize_f0(track_f0(x, fs))
    assert estimate.status in ("ok", "inconclusive")
    if estimate.status == "ok":
        rel_error = abs(estimate.value - f0) / f0
        print(
            f"5 dB HNR f0={f0}: {estimate.value:.2f} Hz, rel error {rel_error:.2e} "
            f"(allowed 2.0e-02), confidence {estimate.confidence:.2f}"
        )
        assert rel_error < 0.02
        # Explicitly: nowhere near any submultiple of the truth.
        for divisor in (2.0, 3.0, 4.0):
            assert abs(estimate.value - f0 / divisor) / (f0 / divisor) > 0.4


@pytest.mark.parametrize("f0", [520.0, 550.0])
def test_above_ceiling_fundamental_does_not_fold_into_range(f0: float) -> None:
    """A fundamental above f0_max has its octave-down alias inside the lag
    range; the competitive minimum just below tau_min must demote it."""
    fs = 44100
    t = np.arange(fs) / fs
    x = np.sin(2.0 * np.pi * f0 * t)
    estimate = summarize_f0(track_f0(x, fs))
    print(f"above-ceiling {f0} Hz: status {estimate.status}, value {estimate.value}")
    assert estimate.status != "ok"
    assert estimate.value is None


def test_below_floor_fundamental_is_not_pinned_at_range_edge() -> None:
    fs = 44100
    t = np.arange(fs) / fs
    x = np.sin(2.0 * np.pi * 45.0 * t)
    estimate = summarize_f0(track_f0(x, fs))
    print(f"below-floor 45 Hz: status {estimate.status}, value {estimate.value}")
    assert estimate.status != "ok"
    assert estimate.value is None


def test_summary_median_pinned_at_boundary_is_flagged_inconclusive() -> None:
    """Direct unit check of the summary-level guard: a confident track whose
    median sits at the range floor must be refused and flagged."""
    from klattwerk_analysis.result import FrameTrack

    n = 20
    track = FrameTrack(
        times_s=0.01 * np.arange(n),
        values=np.full(n, 50.2),
        confidence=np.full(n, 0.9),
    )
    estimate = summarize_f0(track)
    assert estimate.status == "inconclusive"
    assert estimate.value is None
    assert estimate.details["at_search_boundary"] == 1
    assert abs(estimate.details["candidate_f0_hz"] - 50.2) < 1e-9


def test_reported_values_stay_inside_the_search_range() -> None:
    """Parabolic refinement must not escape [f0_min, f0_max]."""
    fs = 48000
    for f0 in (60.0, 450.0):
        track = track_f0(_blit(f0, fs, 0.8), fs)
        finite = track.values[np.isfinite(track.values)]
        assert finite.size
        assert float(finite.min()) >= 50.0
        assert float(finite.max()) <= 500.0


# ---------------------------------------------------------------------------
# Jitter
# ---------------------------------------------------------------------------


def test_jittered_pulse_train_tracks_mean_f0() -> None:
    fs = 44100
    rng = np.random.default_rng(7)
    mean_period_s = 1.0 / 125.0
    # A few percent of stochastic cycle-to-cycle period perturbation.
    periods = mean_period_s * (1.0 + 0.02 * rng.standard_normal(250))
    pulse_times = 0.01 + np.cumsum(periods)
    x = _gaussian_pulse_train(pulse_times, fs, sigma_s=4.0e-4)

    true_mean_f0 = 1.0 / float(np.mean(periods))
    estimate = summarize_f0(track_f0(x, fs))
    assert estimate.status == "ok", estimate.details
    rel_error = abs(estimate.value - true_mean_f0) / true_mean_f0
    print(
        f"jitter: estimate {estimate.value:.2f} Hz vs {true_mean_f0:.2f} Hz, "
        f"rel error {rel_error:.2e} (allowed 1.0e-02)"
    )
    assert rel_error < 0.01


# ---------------------------------------------------------------------------
# Contract edges: short input never raises, malformed input always does
# ---------------------------------------------------------------------------


def test_too_short_input_returns_empty_track_not_error() -> None:
    fs = 44100
    track = track_f0(0.01 * np.ones(200), fs)  # far below one analysis frame
    assert track.times_s.size == 0
    assert track.voiced_fraction() == 0.0
    estimate = summarize_f0(track)
    assert estimate.status == "inconclusive"


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: track_f0(np.array([]), 44100), "x must not be empty"),
        (lambda: track_f0(np.zeros((2, 100)), 44100), "x must be 1-D"),
        (lambda: track_f0(np.zeros(1000), 0), "sample_rate_hz must be positive"),
        (
            lambda: track_f0(np.zeros(1000), 44100, f0_min_hz=0.0),
            "f0_min_hz must be finite and positive",
        ),
        (
            lambda: track_f0(np.zeros(1000), 44100, f0_min_hz=200.0, f0_max_hz=100.0),
            "f0_max_hz must be finite and exceed f0_min_hz",
        ),
        (
            lambda: track_f0(np.zeros(1000), 44100, f0_max_hz=44100.0),
            "f0_max_hz must be below Nyquist",
        ),
    ],
)
def test_malformed_input_raises_value_error(call, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        call()
