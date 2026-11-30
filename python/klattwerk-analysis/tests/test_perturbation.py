"""Tests for local jitter and shimmer against exactly-known ground truth.

Perturbed trains are generated here from first principles: the period and
amplitude sequences are drawn in the test itself, pulses are placed at exact
continuous-time (sub-sample) positions, and the TRUE local jitter/shimmer of
the realized sequence is computed directly from the generated numbers. The
estimators must recover those values from the audio alone.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal as sps

from klattwerk_analysis.cycles import CycleTrack, find_cycles
from klattwerk_analysis.perturbation import local_jitter_pct, local_shimmer_pct

FS = 44100


def _local_perturbation_pct(values: np.ndarray) -> float:
    """Praat 'local' perturbation of a sequence: 100*mean|diff|/mean."""
    values = np.asarray(values, dtype=np.float64)
    return 100.0 * float(np.mean(np.abs(np.diff(values)))) / float(np.mean(values))


def _pulse_train(
    onsets_s: np.ndarray,
    amplitudes: np.ndarray,
    fs: int,
    dur_s: float,
    pulse_dur_s: float,
) -> np.ndarray:
    """Sum of Hann-windowed one-cycle sinusoid pulses at exact float onsets.

    Sampling the continuous pulse shape at ``t - onset`` realizes each onset
    with full sub-sample precision, so the generated period sequence is the
    exact ground truth, not a version rounded to the sample grid.
    """
    x = np.zeros(round(dur_s * fs))
    pulse_freq_hz = 1.0 / pulse_dur_s
    for onset, amp in zip(onsets_s, amplitudes, strict=True):
        n0 = int(np.ceil(onset * fs))
        n1 = min(int(np.floor((onset + pulse_dur_s) * fs)), x.size - 1)
        if n1 <= n0:
            continue
        tau = np.arange(n0, n1 + 1) / fs - onset
        x[n0 : n1 + 1] += (
            amp
            * np.sin(2.0 * np.pi * pulse_freq_hz * tau)
            * 0.5
            * (1.0 - np.cos(2.0 * np.pi * tau / pulse_dur_s))
        )
    return x


def _onsets_from_periods(periods_s: np.ndarray, start_s: float = 0.02) -> np.ndarray:
    return start_s + np.concatenate(([0.0], np.cumsum(periods_s)))


def _jittered_signal(
    target_pct: float, seed: int, n_periods: int = 240, mean_period_s: float = 1.0 / 180.0
) -> tuple[np.ndarray, float]:
    """Pulse train with a drawn period sequence; returns (signal, true jitter %)."""
    rng = np.random.default_rng(seed)
    # E|z_k - z_{k-1}| = (2/sqrt(pi)) * sigma for iid normal draws, so this
    # sigma targets the requested local jitter in expectation; the asserted
    # truth is computed from the realized sequence regardless.
    sigma = target_pct / 100.0 / (2.0 / np.sqrt(np.pi))
    deviations = np.clip(rng.normal(0.0, sigma, n_periods), -3.5 * sigma, 3.5 * sigma)
    periods = mean_period_s * (1.0 + deviations)
    onsets = _onsets_from_periods(periods[:-1])
    dur_s = onsets[-1] + 0.05
    x = _pulse_train(onsets, np.ones(onsets.size), FS, dur_s, 0.45 * mean_period_s)
    return x, _local_perturbation_pct(np.diff(onsets))


def _shimmered_signal(
    target_pct: float, seed: int, n_pulses: int = 240, period_s: float = 1.0 / 147.5
) -> tuple[np.ndarray, float]:
    """Constant-period train with a drawn amplitude sequence; returns
    (signal, true shimmer %). The period is a non-integer number of samples,
    so the amplitude sampling phase sweeps every cycle — the case that
    requires parabolically refined extrema."""
    rng = np.random.default_rng(seed)
    sigma = target_pct / 100.0 / (2.0 / np.sqrt(np.pi))
    amplitudes = np.clip(1.0 + rng.normal(0.0, sigma, n_pulses), 0.25, None)
    onsets = _onsets_from_periods(np.full(n_pulses - 1, period_s))
    dur_s = onsets[-1] + 0.05
    x = _pulse_train(onsets, amplitudes, FS, dur_s, 0.45 * period_s)
    return x, _local_perturbation_pct(amplitudes)


def _steady_voiced(f0_hz: float = 137.7) -> np.ndarray:
    """Formant-filtered, exactly periodic train with a non-integer period in
    samples (band-limited impulses at exact positions through two scipy
    resonators); steady state only."""
    dur_s, half = 1.5, 40
    n = round(dur_s * FS)
    x = np.zeros(n)
    t = 0.02
    while t < dur_s - (half + 2) / FS:
        center = t * FS
        idx = np.arange(int(np.ceil(center)) - half, int(np.floor(center)) + half + 1)
        idx = idx[(idx >= 0) & (idx < n)]
        arg = idx - center
        x[idx] += 0.9 * np.sinc(0.9 * arg) * 0.5 * (1.0 + np.cos(np.pi * arg / (half + 1)))
        t += 1.0 / f0_hz
    for center_hz, q in ((500.0, 8.0), (1500.0, 10.0)):
        b, a = sps.iirpeak(center_hz, q, fs=FS)
        x = sps.lfilter(b, a, x)
    return x[int(0.15 * FS) :]


# --- floors on an unperturbed signal (pins sub-sample refinement) -----------


def test_zero_jitter_floor() -> None:
    est = local_jitter_pct(find_cycles(_steady_voiced(), FS, 140.0))
    assert est.status == "ok"
    print(f"zero-jitter floor: {est.value:.5f}% (limit 0.02%)")
    assert est.value < 0.02


def test_constant_amplitude_shimmer_floor() -> None:
    est = local_shimmer_pct(find_cycles(_steady_voiced(), FS, 140.0))
    assert est.status == "ok"
    print(f"constant-amplitude shimmer floor: {est.value:.5f}% (limit 0.05%)")
    assert est.value < 0.05


def _broadband_train(cutoff_frac: float, f0_hz: float = 137.7, dur_s: float = 1.5) -> np.ndarray:
    """Perfectly periodic band-limited pulse train, no formant shaping.

    The pulse kernel is a Hann-windowed sinc with cutoff ``cutoff_frac``
    times Nyquist; at 0.9 the correlation main lobe spans ~2 samples, the
    adversarial case for sub-sample refinement. True jitter and shimmer
    are exactly zero by construction.
    """
    half = 40
    n = round(dur_s * FS)
    x = np.zeros(n)
    t = 0.02
    while t < dur_s - (half + 2) / FS:
        center = t * FS
        idx = np.arange(int(np.ceil(center)) - half, int(np.floor(center)) + half + 1)
        idx = idx[(idx >= 0) & (idx < n)]
        arg = idx - center
        window = 0.5 * (1.0 + np.cos(np.pi * arg / (half + 1)))
        x[idx] += cutoff_frac * np.sinc(cutoff_frac * arg) * window
        t += 1.0 / f0_hz
    return x


def test_broadband_periodic_train_stays_honest() -> None:
    """0.9-Nyquist periodic train: truth is exactly 0 for both metrics.

    Regression for the pseudo-perturbation floor: parabolic-only
    refinement reported ~1.3% jitter / ~3.3% shimmer here as "ok" at high
    confidence. The estimates must now be near truth AND carry a recorded
    measurement floor that brackets them, with confidence discounted.
    """
    track = find_cycles(_broadband_train(0.9), FS, 140.0)
    assert track.status == "ok"
    jitter = local_jitter_pct(track)
    shimmer = local_shimmer_pct(track)
    assert jitter.status == "ok" and shimmer.status == "ok"
    print(
        f"0.9-Nyquist floors: jitter {jitter.value:.5f}% (limit 0.02%), "
        f"shimmer {shimmer.value:.5f}% (limit 0.15%)"
    )
    assert jitter.value < 0.02
    assert shimmer.value < 0.15
    for est in (jitter, shimmer):
        floor = est.details["measurement_floor_pct"]
        assert floor > 0.0
        # The recorded floor must bracket the residual, so the value is
        # within the discount region and confidence is honestly low.
        assert est.value < 3.0 * floor
        assert est.confidence < 0.5


def test_moderate_band_periodic_train_floor() -> None:
    """0.5-Nyquist periodic train: residuals far below meaningful levels."""
    track = find_cycles(_broadband_train(0.5), FS, 140.0)
    jitter = local_jitter_pct(track)
    shimmer = local_shimmer_pct(track)
    print(f"0.5-Nyquist floors: jitter {jitter.value:.6f}%, shimmer {shimmer.value:.6f}%")
    assert jitter.value < 0.005
    assert shimmer.value < 0.005


def test_pure_sine_shimmer_floor() -> None:
    """Pure 200 Hz sine: true shimmer exactly 0.

    Regression for the window-edge sampling-phase ripple that reported
    0.59% shimmer at confidence 1.0: the sine's true minimum lies outside
    the boundary-centered amplitude window, so integer-clipped window
    edges wobbled with sampling phase. Exact continuous-time endpoint
    evaluation must hold the value near zero, with the floor on record.
    """
    t = np.arange(int(1.0 * FS)) / FS
    track = find_cycles(0.5 * np.sin(2.0 * np.pi * 200.0 * t), FS, 200.0)
    shimmer = local_shimmer_pct(track)
    jitter = local_jitter_pct(track)
    assert shimmer.status == "ok"
    print(
        f"pure-sine floors: shimmer {shimmer.value:.6f}% (limit 0.01%), jitter {jitter.value:.6f}%"
    )
    assert shimmer.value < 0.01
    assert jitter.value < 0.001
    assert "measurement_floor_pct" in shimmer.details
    # A shimmer this far under its floor must not claim high confidence.
    assert shimmer.confidence < 0.5


# --- recovery of known perturbations ---------------------------------------


@pytest.mark.parametrize("target_pct", [0.5, 1.5, 3.0])
def test_jitter_recovery(target_pct: float) -> None:
    x, truth_pct = _jittered_signal(target_pct, seed=int(target_pct * 10) + 3)
    est = local_jitter_pct(find_cycles(x, FS, 180.0))
    assert est.status == "ok"
    rel_err = abs(est.value - truth_pct) / truth_pct
    print(
        f"jitter target {target_pct}%: truth {truth_pct:.4f}%, measured {est.value:.4f}%, "
        f"relative error {rel_err:.3f} (< 0.10)"
    )
    assert rel_err < 0.10


@pytest.mark.parametrize("target_pct", [2.0, 6.0, 10.0])
def test_shimmer_recovery(target_pct: float) -> None:
    x, truth_pct = _shimmered_signal(target_pct, seed=int(target_pct) + 17)
    est = local_shimmer_pct(find_cycles(x, FS, 150.0))
    assert est.status == "ok"
    rel_err = abs(est.value - truth_pct) / truth_pct
    print(
        f"shimmer target {target_pct}%: truth {truth_pct:.4f}%, measured {est.value:.4f}%, "
        f"relative error {rel_err:.3f} (< 0.10)"
    )
    assert rel_err < 0.10


# --- graceful degradation under noise ---------------------------------------


def test_jitter_degrades_gracefully_under_noise() -> None:
    x, truth_pct = _jittered_signal(2.0, seed=101)
    clean = local_jitter_pct(find_cycles(x, FS, 180.0))

    rng = np.random.default_rng(202)
    snr_db = 10.0
    sigma = float(np.sqrt(np.mean(x * x))) / (10.0 ** (snr_db / 20.0))
    noisy = local_jitter_pct(find_cycles(x + rng.normal(0.0, sigma, x.size), FS, 180.0))

    assert noisy.status == "ok"
    rel_err = abs(noisy.value - truth_pct) / truth_pct
    print(
        f"jitter at {snr_db:.0f} dB SNR: truth {truth_pct:.4f}%, measured {noisy.value:.4f}% "
        f"(rel err {rel_err:.3f} < 0.25); confidence {clean.confidence:.3f} -> "
        f"{noisy.confidence:.3f}"
    )
    assert rel_err < 0.25
    assert noisy.confidence < clean.confidence


def test_shimmer_degrades_gracefully_under_noise() -> None:
    x, truth_pct = _shimmered_signal(6.0, seed=303)
    clean = local_shimmer_pct(find_cycles(x, FS, 150.0))

    rng = np.random.default_rng(404)
    snr_db = 20.0
    sigma = float(np.sqrt(np.mean(x * x))) / (10.0 ** (snr_db / 20.0))
    noisy = local_shimmer_pct(find_cycles(x + rng.normal(0.0, sigma, x.size), FS, 150.0))

    assert noisy.status == "ok"
    rel_err = abs(noisy.value - truth_pct) / truth_pct
    print(
        f"shimmer at {snr_db:.0f} dB SNR: truth {truth_pct:.4f}%, measured {noisy.value:.4f}% "
        f"(rel err {rel_err:.3f} < 0.50); confidence {clean.confidence:.3f} -> "
        f"{noisy.confidence:.3f}"
    )
    assert rel_err < 0.50
    assert noisy.confidence < clean.confidence


# --- inconclusive and malformed paths ----------------------------------------


def test_silence_yields_inconclusive_estimates() -> None:
    track = find_cycles(np.zeros(FS // 2), FS, 150.0)
    for est in (local_jitter_pct(track), local_shimmer_pct(track)):
        assert est.status == "inconclusive"
        assert est.value is None
        assert est.confidence == 0.0
        assert est.unit == "percent"


def test_noise_only_yields_inconclusive_estimates() -> None:
    rng = np.random.default_rng(55)
    track = find_cycles(rng.normal(0.0, 0.3, int(0.7 * FS)), FS, 150.0)
    assert local_jitter_pct(track).status == "inconclusive"
    assert local_shimmer_pct(track).status == "inconclusive"


def test_inconclusive_track_propagates() -> None:
    track = CycleTrack(
        boundary_times_s=np.array([0.0, 0.01, 0.02]),
        periods_s=np.array([0.01, 0.01]),
        amplitudes=np.array([1.0, 1.0]),
        match_correlations=np.array([0.9, 0.9]),
        status="inconclusive",
        details={"reason": "only 2 accepted period(s); at least 3 required"},
    )
    assert local_jitter_pct(track).status == "inconclusive"
    assert local_shimmer_pct(track).status == "inconclusive"


def test_minimal_ok_track_yields_values() -> None:
    track = CycleTrack(
        boundary_times_s=np.array([0.0, 0.010, 0.021, 0.031]),
        periods_s=np.array([0.010, 0.011, 0.010]),
        amplitudes=np.array([1.0, 1.1, 1.0]),
        match_correlations=np.array([0.95, 0.95, 0.95]),
        status="ok",
        details={},
    )
    jitter = local_jitter_pct(track)
    shimmer = local_shimmer_pct(track)
    assert jitter.status == "ok" and np.isfinite(jitter.value)
    assert shimmer.status == "ok" and np.isfinite(shimmer.value)
    # Small-count estimates must self-report low confidence.
    assert jitter.confidence < 0.2


def test_wrong_argument_type_raises() -> None:
    with pytest.raises(ValueError, match="cycles must be a CycleTrack"):
        local_jitter_pct(3.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cycles must be a CycleTrack"):
        local_shimmer_pct(None)  # type: ignore[arg-type]
