"""Tests for the broadband diagnostic probes (model-v1 §10.2 ``probe`` stream reservation).

Two properties carry the weight here. The probes must be *broadband* — an exactly flat
impulse spectrum, a statistically flat noise spectrum — because that is what removes
harmonic sampling bias from a pole or bandwidth measurement. And they must be *inert*
with respect to the render path: generating a probe may not advance or perturb the
``aspiration``, ``jitter``, or ``shimmer`` streams, or a diagnostic would change the
render it was meant to diagnose.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal

from klattwerk.model import constants
from klattwerk.model.errors import ModelError, ModelErrorCode
from klattwerk.model.probes import impulse_probe, noise_probe
from klattwerk.model.rng import open_stream

_SEED = 7819304821

#: One long realization, reused by the statistical tests below. Generation is a Python
#: loop over the frozen generator, so it is drawn once at import rather than per test.
_STAT_N = 1 << 18
_STAT_NOISE = noise_probe(_STAT_N, user_seed=_SEED)


# --- impulse probe ----------------------------------------------------------------------


@pytest.mark.parametrize("n_samples", [1, 2, 17, 4096])
def test_impulse_is_exactly_an_impulse(n_samples: int) -> None:
    """Shape, dtype, and exact content: one nonzero sample of value 1.0 at index 0."""
    probe = impulse_probe(n_samples)
    assert probe.shape == (n_samples,)
    assert probe.dtype == np.float64
    expected = np.zeros(n_samples, dtype=np.float64)
    expected[0] = 1.0
    assert np.array_equal(probe, expected)
    assert np.count_nonzero(probe) == 1
    assert float(probe.sum()) == 1.0


@pytest.mark.parametrize("position", [0, 1, 5, 63])
@pytest.mark.parametrize("amplitude", [1.0, -1.0, 0.5, 1e-9, 1e9])
def test_impulse_honours_amplitude_and_position(position: int, amplitude: float) -> None:
    """The single nonzero sample sits at ``position`` and equals ``amplitude`` exactly."""
    probe = impulse_probe(64, amplitude=amplitude, position=position)
    assert probe[position] == amplitude
    assert np.count_nonzero(probe) == 1
    assert int(np.flatnonzero(probe)[0]) == position


def test_zero_amplitude_impulse_is_all_zero() -> None:
    """Amplitude 0.0 is legal and yields a silent probe; it is not an error."""
    probe = impulse_probe(8, amplitude=0.0)
    assert np.array_equal(probe, np.zeros(8))


def test_impulse_spectrum_is_exactly_flat() -> None:
    """|DFT| equals |amplitude| in every bin — the defining broadband property.

    For an impulse at any position the magnitude spectrum is constant; only the phase
    changes. This is checked at two positions to show that a delay is pure linear phase,
    which is why a probe may be delayed to let a filter settle without biasing a
    magnitude-based measurement.
    """
    n_samples, amplitude = 512, 0.25
    for position in (0, 137):
        spectrum = np.fft.rfft(impulse_probe(n_samples, amplitude=amplitude, position=position))
        assert np.allclose(np.abs(spectrum), amplitude, rtol=0.0, atol=1e-15)


def test_impulse_rejects_out_of_range_position() -> None:
    """A probe with nowhere to put its impulse fails loudly rather than returning zeros."""
    for n_samples, position in ((8, -1), (8, 8), (8, 9), (0, 0), (1, 1)):
        with pytest.raises(IndexError):
            impulse_probe(n_samples, position=position)


def test_impulse_rejects_nonfinite_amplitude() -> None:
    """NaN/Inf amplitude raises ModelError(NONFINITE_SAMPLE), never a bare exception."""
    for amplitude in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ModelError) as excinfo:
            impulse_probe(16, amplitude=amplitude)
        assert excinfo.value.code is ModelErrorCode.NONFINITE_SAMPLE


# --- noise probe: shape, dtype, determinism ---------------------------------------------


@pytest.mark.parametrize("n_samples", [0, 1, 3, 1024])
def test_noise_probe_shape_and_dtype(n_samples: int) -> None:
    """Length is exact, dtype is float64, and every value lies in [-sqrt(3), sqrt(3))."""
    probe = noise_probe(n_samples, user_seed=_SEED)
    assert probe.shape == (n_samples,)
    assert probe.dtype == np.float64
    assert np.all(probe >= -constants.UNIT_VARIANCE_UNIFORM_SCALE)
    assert np.all(probe < constants.UNIT_VARIANCE_UNIFORM_SCALE)


def test_noise_probe_is_deterministic_for_a_fixed_seed() -> None:
    """Repeated calls with the same seed are bit-identical, not merely close."""
    first = noise_probe(2048, user_seed=_SEED)
    second = noise_probe(2048, user_seed=_SEED)
    assert np.array_equal(first, second)
    assert first.tolist() == second.tolist()


def test_noise_probe_is_the_probe_stream_prefix() -> None:
    """The samples are exactly the reserved probe stream's mapped prefix (§10.3)."""
    expected = open_stream(_SEED, constants.RNG_PROBE_STREAM_NAME).unit_variance_noise(1024)
    assert np.array_equal(noise_probe(1024, user_seed=_SEED), expected)


def test_shorter_probe_is_a_prefix_of_a_longer_one() -> None:
    """Every call re-opens the stream at its first output; no hidden position state."""
    long_probe = noise_probe(4096, user_seed=_SEED)
    short_probe = noise_probe(512, user_seed=_SEED)
    assert np.array_equal(short_probe, long_probe[:512])


@pytest.mark.parametrize(
    ("seed_a", "seed_b"),
    [(0, 1), (1, 2), (_SEED, _SEED + 1), (0, 2**64 - 1), (2**63, 2**63 + 1)],
)
def test_different_seeds_give_different_noise(seed_a: int, seed_b: int) -> None:
    """Distinct seeds produce distinct realizations, uncorrelated rather than shifted.

    Equality would mean the seed is being ignored; a correlation near 1 would mean the
    two draws are the same sequence at an offset. For independent unit-variance draws of
    length 4096 the sample correlation has standard error 1/sqrt(4096) = 0.0156, so the
    0.1 bound sits at ~6.4 standard errors and the fixed seeds make it deterministic.
    """
    a = noise_probe(4096, user_seed=seed_a)
    b = noise_probe(4096, user_seed=seed_b)
    assert not np.array_equal(a, b)
    correlation = float(np.corrcoef(a, b)[0, 1])
    assert abs(correlation) < 0.1


def test_out_of_range_seed_is_rejected() -> None:
    """A seed outside [0, 2**64) cannot be encoded as U64_LE (model-v1 §10.2)."""
    for bad_seed in (-1, 2**64):
        with pytest.raises(OverflowError):
            noise_probe(16, user_seed=bad_seed)


# --- stream isolation --------------------------------------------------------------------


@pytest.mark.parametrize("stream_name", constants.RNG_REQUIRED_STREAM_NAMES)
def test_probe_does_not_disturb_a_render_stream(stream_name: str) -> None:
    """Probes drawn mid-sequence leave a render stream's samples bit-identical.

    A render stream is drawn in two halves with probe generation interleaved between
    them; the concatenation must equal an uninterrupted draw of the same length. This is
    the property that lets a diagnostic run alongside a render without changing it.
    """
    n_half = 256
    reference = open_stream(_SEED, stream_name).unit_variance_noise(2 * n_half)

    interleaved = open_stream(_SEED, stream_name)
    first = interleaved.unit_variance_noise(n_half)
    state_between = interleaved.state
    noise_probe(4096, user_seed=_SEED)
    noise_probe(97, user_seed=0)
    impulse_probe(1024)
    assert interleaved.state == state_between  # the probes touched nothing
    second = interleaved.unit_variance_noise(n_half)

    assert np.array_equal(np.concatenate([first, second]), reference)
    assert np.array_equal(second, reference[n_half:])


def test_probe_stream_is_independent_of_the_render_streams() -> None:
    """The probe realization differs from every render stream's under the same seed."""
    probe = noise_probe(2048, user_seed=_SEED)
    for stream_name in constants.RNG_REQUIRED_STREAM_NAMES:
        other = open_stream(_SEED, stream_name).unit_variance_noise(2048)
        assert not np.array_equal(probe, other)
        assert abs(float(np.corrcoef(probe, other)[0, 1])) < 0.1


def test_probes_never_consume_a_reserved_render_stream_name() -> None:
    """noise_probe draws from RNG_PROBE_STREAM_NAME and from nothing else.

    Reconstructing the probe from each candidate stream name shows that only the probe
    stream reproduces it, so the choice of stream is pinned by the test rather than by
    reading the implementation.
    """
    probe = noise_probe(512, user_seed=_SEED)
    matches = [
        name
        for name in constants.RNG_STREAM_NAMES
        if np.array_equal(probe, open_stream(_SEED, name).unit_variance_noise(512))
    ]
    assert matches == [constants.RNG_PROBE_STREAM_NAME]


# --- noise statistics --------------------------------------------------------------------


def test_noise_probe_has_approximately_unit_variance() -> None:
    """Mean ~ 0 and variance ~ 1 within 5 standard errors of the theoretical values.

    For n = 2**18 i.i.d. samples of a uniform on [-sqrt(3), sqrt(3)) (variance 1, fourth
    moment 9/5): SE(mean) = 1/sqrt(n) = 1.95e-3 and SE(sample variance) =
    sqrt((9/5 - 1)/n) = 1.75e-3. The bounds below are 5 SE. The realized variance is
    deliberately *not* corrected by the generator (model-v1 §10.3), so this asserts a
    statistical band, never exact unity.
    """
    standard_error_mean = 1.0 / np.sqrt(_STAT_N)
    standard_error_variance = np.sqrt(0.8 / _STAT_N)
    assert abs(float(_STAT_NOISE.mean())) <= 5.0 * standard_error_mean
    assert abs(float(_STAT_NOISE.var()) - 1.0) <= 5.0 * standard_error_variance


def test_noise_probe_spectrum_is_flat_within_a_stated_band() -> None:
    """Welch PSD is flat to +/- 2 dB per bin and integrates to unit variance.

    Segmentation: 512 non-overlapping Hann segments of 512 samples, so the per-bin
    estimate is an average of K = 512 independent exponential periodogram values, i.e.
    chi-square with 2K degrees of freedom scaled by 1/(2K). Its relative standard
    deviation is 1/sqrt(K) = 4.4%, or 0.19 dB. Over the 255 interior bins the expected
    worst case is about 3.2 sigma, i.e. 0.6 dB, so the +/- 2 dB band is roughly 10 sigma
    wide and cannot flag a healthy white sequence; a genuinely coloured probe (a missing
    sqrt(3), a correlated mapping, a low-bit artefact) departs far further.

    DC and Nyquist are excluded because scipy's one-sided scaling does not double those
    two bins, which would make them sit 3 dB below the rest for reasons unrelated to
    flatness. The mean interior level is checked against the theoretical white-noise
    density 2*sigma^2/fs = 2.0 at fs = 1, which ties the spectral level back to unit
    variance.
    """
    n_per_segment = 512
    frequencies, psd = signal.welch(
        _STAT_NOISE,
        fs=1.0,
        window="hann",
        nperseg=n_per_segment,
        noverlap=0,
        scaling="density",
        detrend=False,
    )
    assert frequencies.shape == (n_per_segment // 2 + 1,)
    interior = psd[1:-1]
    assert np.all(interior > 0.0)

    mean_level = float(interior.mean())
    assert abs(mean_level - 2.0) <= 0.05  # 2*sigma^2/fs for sigma^2 = 1, fs = 1

    deviation_db = 10.0 * np.log10(interior / mean_level)
    assert float(np.max(np.abs(deviation_db))) <= 2.0

    # Spectral flatness (geometric / arithmetic mean) is 1 for ideal white noise; the
    # chi-square spread of the estimator alone pulls it down by only a few percent.
    flatness = float(np.exp(np.mean(np.log(interior))) / mean_level)
    assert flatness >= 0.95


def test_noise_probe_is_uncorrelated_across_lags() -> None:
    """Whiteness in the time domain: every nonzero lag autocorrelation is near zero.

    For a white sequence of length n the sample autocorrelation at each nonzero lag has
    standard error ~ 1/sqrt(n); over the 256 lags checked the expected maximum is about
    3.4 sigma. The 0.02 bound is ~10 sigma at n = 2**18 and would be violated by any
    audible periodicity or repeated block in the generator output.
    """
    n_lags = 256
    centred = _STAT_NOISE - _STAT_NOISE.mean()
    lag_zero = float(np.dot(centred, centred))
    coefficients = np.array(
        [float(np.dot(centred[:-lag], centred[lag:])) / lag_zero for lag in range(1, n_lags + 1)]
    )
    assert coefficients.shape == (n_lags,)
    assert float(np.max(np.abs(coefficients))) <= 0.02
