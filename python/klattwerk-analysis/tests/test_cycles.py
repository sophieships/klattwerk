"""Tests for waveform-matched cycle boundary detection.

Every signal here is constructed inline from first principles: a
band-limited impulse train (windowed-sinc pulses at exact, generally
fractional, sample positions) shaped by scipy resonators. Nothing is loaded
from elsewhere, so the true period of each test signal is known exactly by
construction.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal as sps

from klattwerk_analysis.cycles import CycleTrack, find_cycles

FS = 44100


def _bandlimited_impulse_train(
    f0_hz: float, fs: int, dur_s: float, start_s: float = 0.02, half_width: int = 40
) -> np.ndarray:
    """Exactly periodic impulse train with sub-sample pulse positions.

    Each pulse is a Hann-windowed sinc (a band-limited impulse) centered at
    the exact continuous-time pulse instant, so the train is periodic with a
    generally non-integer period in samples — the case that requires
    sub-sample boundary refinement.
    """
    n = round(dur_s * fs)
    x = np.zeros(n)
    period_s = 1.0 / f0_hz
    t = start_s
    while t < dur_s - (half_width + 2) / fs:
        center = t * fs
        idx = np.arange(int(np.ceil(center)) - half_width, int(np.floor(center)) + half_width + 1)
        idx = idx[(idx >= 0) & (idx < n)]
        arg = idx - center
        window = 0.5 * (1.0 + np.cos(np.pi * arg / (half_width + 1)))
        x[idx] += 0.9 * np.sinc(0.9 * arg) * window
        t += period_s
    return x


def _through_formants(x: np.ndarray, fs: int) -> np.ndarray:
    """Shape an excitation with two resonances, voice-like F1/F2."""
    for center_hz, q in ((500.0, 8.0), (1500.0, 10.0)):
        b, a = sps.iirpeak(center_hz, q, fs=fs)
        x = sps.lfilter(b, a, x)
    return x


def _steady_voiced(f0_hz: float = 137.7, dur_s: float = 1.5, settle_s: float = 0.15) -> np.ndarray:
    """Formant-filtered periodic train, first 150 ms dropped so the
    resonator transient (decay time ~5 ms) is long gone and the signal is
    exactly periodic in continuous time."""
    x = _through_formants(_bandlimited_impulse_train(f0_hz, FS, dur_s), FS)
    return x[int(settle_s * FS) :]


def test_boundaries_recover_true_period() -> None:
    f0_true = 137.7  # period = 320.26 samples at 44.1 kHz: deliberately non-integer
    x = _steady_voiced(f0_true)
    # Prior is intentionally a little off the truth: it only seeds the search.
    track = find_cycles(x, FS, 140.0)

    assert track.status == "ok"
    true_period_s = 1.0 / f0_true
    rel_err_median = abs(float(np.median(track.periods_s)) - true_period_s) / true_period_s
    rel_err_mean = abs(float(np.mean(track.periods_s)) - true_period_s) / true_period_s
    print(f"period relative error: median {rel_err_median:.2e}, mean {rel_err_mean:.2e} (< 1e-4)")
    assert rel_err_median < 1e-4
    assert rel_err_mean < 1e-4
    # ~1.35 s of trackable signal at 137.7 Hz: nearly every cycle accepted.
    assert track.periods_s.size > 170


def test_boundaries_are_subsample() -> None:
    track = find_cycles(_steady_voiced(), FS, 140.0)
    fractional = (track.boundary_times_s * FS) % 1.0
    # With a 320.26-sample true period the boundary phase sweeps the unit
    # interval; integer-sample boundaries would leave all fractions at zero.
    assert float(np.std(fractional)) > 0.05


def test_track_internal_consistency() -> None:
    track = find_cycles(_steady_voiced(), FS, 140.0)
    n = track.boundary_times_s.size
    assert track.periods_s.size == n - 1
    assert track.amplitudes.size == n - 1
    assert track.match_correlations.size == n - 1
    assert np.all(np.diff(track.boundary_times_s) > 0.0)
    assert np.allclose(track.periods_s, np.diff(track.boundary_times_s))
    assert np.all(track.match_correlations >= -1.0)
    assert np.all(track.match_correlations <= 1.0)
    # A clean periodic signal should match nearly perfectly cycle to cycle.
    assert float(np.median(track.match_correlations)) > 0.95
    assert np.all(track.amplitudes > 0.0)
    for key in ("n_periods", "anchor_time_s", "mean_period_s", "median_match_correlation"):
        assert key in track.details


def test_silence_is_inconclusive() -> None:
    track = find_cycles(np.zeros(FS // 2), FS, 150.0)
    assert track.status == "inconclusive"
    assert track.boundary_times_s.size == 0
    assert "reason" in track.details


def test_noise_only_is_inconclusive() -> None:
    rng = np.random.default_rng(11)
    track = find_cycles(rng.normal(0.0, 0.3, int(0.7 * FS)), FS, 150.0)
    assert track.status == "inconclusive"


def test_too_short_signal_is_inconclusive() -> None:
    track = find_cycles(np.ones(200), FS, 150.0)
    assert track.status == "inconclusive"


def test_nonfinite_signal_is_inconclusive_not_raising() -> None:
    x = _steady_voiced()
    x = x.copy()
    x[1000] = np.nan
    track = find_cycles(x, FS, 140.0)
    assert track.status == "inconclusive"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"x": np.zeros((10, 10)), "sample_rate_hz": FS, "f0_hz": 150.0}, "x must be 1-D"),
        (
            {"x": np.zeros(1000), "sample_rate_hz": 0, "f0_hz": 150.0},
            "sample_rate_hz must be positive",
        ),
        (
            {"x": np.zeros(1000), "sample_rate_hz": FS, "f0_hz": 0.0},
            "f0_hz must be finite and positive",
        ),
        (
            {"x": np.zeros(1000), "sample_rate_hz": FS, "f0_hz": float("nan")},
            "f0_hz must be finite and positive",
        ),
        (
            {"x": np.zeros(1000), "sample_rate_hz": FS, "f0_hz": 150.0, "max_jump_pct": 0.0},
            r"max_jump_pct must lie in \(0, 100\)",
        ),
        (
            {"x": np.zeros(1000), "sample_rate_hz": FS, "f0_hz": 150.0, "max_jump_pct": 120.0},
            r"max_jump_pct must lie in \(0, 100\)",
        ),
    ],
)
def test_malformed_arguments_raise(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        find_cycles(**kwargs)


def test_cycletrack_rejects_inconsistent_arrays() -> None:
    with pytest.raises(ValueError, match="periods_s must have 2 entries"):
        CycleTrack(
            boundary_times_s=np.array([0.0, 0.01, 0.02]),
            periods_s=np.array([0.01]),  # should be 2 entries
            amplitudes=np.array([1.0, 1.0]),
            match_correlations=np.array([0.9, 0.9]),
            status="ok",
            details={},
        )
    with pytest.raises(ValueError, match="boundary_times_s must be strictly ascending"):
        CycleTrack(
            boundary_times_s=np.array([0.0, 0.02, 0.01]),  # not ascending
            periods_s=np.array([0.02, -0.01]),
            amplitudes=np.array([1.0, 1.0]),
            match_correlations=np.array([0.9, 0.9]),
            status="ok",
            details={},
        )
