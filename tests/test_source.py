"""Acceptance tests for the KLGLOTT88 glottal source (``klattwerk.source``)."""

from __future__ import annotations

import itertools

import numpy as np

from klattwerk.params import ParamTrack, SynthConfig
from klattwerk.source import SourceResult, generate_source

CONFIG = SynthConfig()


def render_track(track: ParamTrack, seed: int = 0) -> SourceResult:
    """Sample ``track`` at frame times and run it through ``generate_source``."""
    frame_params = track.sample(CONFIG.frame_times(track.duration))
    n_samples = CONFIG.n_samples(track.duration)
    return generate_source(frame_params, CONFIG, n_samples, np.random.default_rng(seed))


def render(duration: float = 0.5, seed: int = 0, **params: float) -> SourceResult:
    """Render a steady-state track with the given parameter overrides."""
    return render_track(ParamTrack.steady(duration, **params), seed=seed)


def spectral_centroid(x: np.ndarray) -> float:
    """Magnitude-weighted mean frequency of ``x`` in Hz."""
    freqs = np.fft.rfftfreq(x.size, 1.0 / CONFIG.sample_rate)
    mag = np.abs(np.fft.rfft(x))
    return float(np.sum(freqs * mag) / np.sum(mag))


def band_db(x: np.ndarray, lo: float, hi: float) -> float:
    """Total spectral power of ``x`` between ``lo`` and ``hi`` Hz, in dB."""
    freqs = np.fft.rfftfreq(x.size, 1.0 / CONFIG.sample_rate)
    power = np.abs(np.fft.rfft(x)) ** 2
    band = (freqs >= lo) & (freqs <= hi)
    return float(10.0 * np.log10(np.sum(power[band])))


def period_peaks(result: SourceResult) -> np.ndarray:
    """Peak |voiced| per period (fully voiced render; final period excluded)."""
    starts = np.concatenate([[0.0], np.cumsum(result.periods)])
    peaks = []
    for a, b in itertools.pairwise(starts[:-1]):
        lo = int(np.ceil(a * CONFIG.sample_rate))
        hi = int(np.ceil(b * CONFIG.sample_rate))
        peaks.append(np.max(np.abs(result.voiced[lo:hi])))
    return np.asarray(peaks)


def test_deterministic_by_seed() -> None:
    kw = {"f0": 110.0, "jitter": 1.0, "shimmer": 3.0, "ah": 45.0, "flutter": 0.25}
    a = render(seed=42, **kw)
    b = render(seed=42, **kw)
    np.testing.assert_array_equal(a.voiced, b.voiced)
    np.testing.assert_array_equal(a.aspiration, b.aspiration)
    np.testing.assert_array_equal(a.periods, b.periods)
    c = render(seed=43, **kw)
    assert not np.array_equal(a.voiced, c.voiced)
    assert not np.array_equal(a.aspiration, c.aspiration)


def test_output_shapes_and_finiteness() -> None:
    result = render(duration=0.3, f0=120.0, ah=40.0)
    n = CONFIG.n_samples(0.3)
    assert result.voiced.shape == (n,)
    assert result.aspiration.shape == (n,)
    assert np.all(np.isfinite(result.voiced))
    assert np.all(np.isfinite(result.aspiration))
    assert np.all(result.periods > 0.0)


def test_period_count_matches_f0() -> None:
    result = render(duration=0.5, f0=100.0, jitter=0.0, flutter=0.0)
    assert abs(len(result.periods) - 50) <= 1


def test_periods_constant_without_perturbation() -> None:
    result = render(duration=0.5, f0=125.0, jitter=0.0, flutter=0.0)
    np.testing.assert_allclose(result.periods, 1.0 / 125.0, rtol=1e-9)


def test_jitter_and_flutter_perturb_periods() -> None:
    jittered = render(duration=1.0, f0=100.0, jitter=2.0, flutter=0.0)
    assert np.ptp(jittered.periods) > 0.0
    rel_std = np.std(jittered.periods) / np.mean(jittered.periods)
    assert 0.005 < rel_std < 0.05  # sigma is 2% of T0
    fluttered = render(duration=1.0, f0=100.0, jitter=0.0, flutter=0.5)
    assert np.ptp(fluttered.periods) > 0.0


def test_oq_ordering_spectral_centroid() -> None:
    kw = {"f0": 100.0, "jitter": 0.0, "shimmer": 0.0, "flutter": 0.0, "tl": 0.0}
    pressed = render(oq=0.4, **kw)
    lax = render(oq=0.8, **kw)
    assert np.any(pressed.voiced != 0.0)
    assert np.any(lax.voiced != 0.0)
    assert spectral_centroid(pressed.voiced) > spectral_centroid(lax.voiced)


def test_tilt_attenuates_3khz_band() -> None:
    kw = {"f0": 100.0, "jitter": 0.0, "shimmer": 0.0, "flutter": 0.0}
    flat = render(tl=0.0, **kw)
    tilted = render(tl=20.0, **kw)
    attenuation = band_db(flat.voiced, 2800.0, 3200.0) - band_db(tilted.voiced, 2800.0, 3200.0)
    assert 16.0 <= attenuation <= 24.0


def test_amplitude_gates() -> None:
    voiceless = render(f0=120.0, av=0.0, ah=50.0)
    assert np.all(voiceless.voiced == 0.0)
    assert np.any(voiceless.aspiration != 0.0)
    breathless = render(f0=120.0, av=60.0, ah=0.0)
    assert np.all(breathless.aspiration == 0.0)
    assert np.any(breathless.voiced != 0.0)


def test_av_scales_excitation_peak() -> None:
    kw = {"f0": 100.0, "jitter": 0.0, "shimmer": 0.0, "flutter": 0.0}
    loud = render(av=60.0, **kw)
    soft = render(av=54.0, **kw)
    ratio = np.max(np.abs(soft.voiced)) / np.max(np.abs(loud.voiced))
    np.testing.assert_allclose(ratio, 10.0 ** (-6.0 / 20.0), rtol=1e-9)


def test_shimmer_varies_pulse_peaks() -> None:
    kw = {"duration": 1.0, "f0": 100.0, "jitter": 0.0, "flutter": 0.0}
    steady = render(shimmer=0.0, **kw)
    steady_peaks = period_peaks(steady)
    np.testing.assert_allclose(steady_peaks, steady_peaks[0])
    shimmered = render(shimmer=10.0, **kw)
    peaks = period_peaks(shimmered)
    assert np.std(peaks) / np.mean(peaks) > 0.03  # sigma is 10% linear


def test_f0_zero_is_unvoiced() -> None:
    result = render(f0=0.0, av=60.0)
    assert np.all(result.voiced == 0.0)
    assert len(result.periods) == 0


def test_voicing_stops_when_f0_falls_to_zero() -> None:
    track = ParamTrack.steady(0.5, av=60.0, jitter=0.0, flutter=0.0)
    track.set("f0", [(0.0, 120.0), (0.2, 120.0), (0.25, 0.0), (0.5, 0.0)])
    result = render_track(track)
    head = result.voiced[: CONFIG.n_samples(0.15)]
    tail = result.voiced[CONFIG.n_samples(0.35) :]
    assert np.any(head != 0.0)
    assert np.all(tail == 0.0)


def test_aspiration_is_low_passed() -> None:
    result = render(duration=0.5, f0=120.0, av=0.0, ah=60.0)
    freqs = np.fft.rfftfreq(result.aspiration.size, 1.0 / CONFIG.sample_rate)
    power = np.abs(np.fft.rfft(result.aspiration)) ** 2
    low = float(np.mean(power[(freqs > 0.0) & (freqs < 2000.0)]))
    high = float(np.mean(power[freqs > 8000.0]))
    assert low > 2.0 * high
