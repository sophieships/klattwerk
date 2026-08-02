"""Broadband diagnostic probe signals for target-blind filter measurement.

These signals exist so that a filter can be measured without a voice. Driving the tract
with a glottal pulse train samples the transfer function only at the harmonics of ``F0``,
so a pole between two harmonics is observed indirectly and a pole estimate inherits a
bias that depends on ``F0`` — harmonic sampling bias. An impulse or a white-noise probe
excites every frequency instead, so an analyzer recovering poles from probe audio is
measuring the filter and nothing else. That separation is the point: probe tests isolate
filter recovery from source harmonic sampling, which is what makes them the strict
black-box frequency and bandwidth tests (`mvp-probe-safe-v1`), while voiced-audio
estimates stay conditional on the safe profile.

Both functions here are **diagnostic paths only**. They are available to tests and
experiments and never appear in a voice render (charter §4.1), and nothing in this module
is part of the ``cascade-klatt-v1`` signal chain.

Stream discipline
-----------------
:func:`noise_probe` draws from the reserved diagnostic stream named by
:data:`klattwerk.model.constants.RNG_PROBE_STREAM_NAME`, never from ``aspiration``,
``jitter``, or ``shimmer``. Because a stream's state is a pure function of
``(user_seed, stream_name)`` (model-v1 §10.2), generating any number of probes — before,
during, or between renders — can neither advance nor perturb a stream a voice render
depends on. This is why the ``probe`` name is reserved rather than borrowed: a conforming
renderer never consumes it, so its existence cannot affect the reproducibility of any
render, and no later feature may quietly reuse it.
"""

from __future__ import annotations

import numpy as np

from klattwerk.model import constants
from klattwerk.model.errors import ModelError, ModelErrorCode
from klattwerk.model.rng import open_stream

__all__ = ["impulse_probe", "noise_probe"]


def impulse_probe(n_samples: int, *, amplitude: float = 1.0, position: int = 0) -> np.ndarray:
    """Build a unit impulse in an otherwise zero signal.

    The discrete-time impulse has an exactly flat magnitude spectrum — ``|DFT| =
    |amplitude|`` in every bin, for every ``n_samples`` — so the response of a filter to
    this probe *is* its impulse response, scaled. That makes it the most direct
    target-blind excitation available: no source model, no harmonic grid, no windowing
    convention stands between the filter and the measurement.

    A nonzero ``position`` delays the excitation, which is useful when a measurement needs
    the analyzed region to begin after the filter has settled, or when several probes are
    placed in one buffer. Delay is a pure linear phase term and leaves the magnitude
    spectrum untouched.

    Parameters
    ----------
    n_samples
        Length of the probe in samples. Values below zero are treated as zero length.
    amplitude
        Value placed at ``position``. Defaults to ``1.0``, the unit impulse.
    position
        Zero-based index of the impulse. Must be a valid index into the probe.

    Returns
    -------
    numpy.ndarray
        ``float64`` array of length ``max(n_samples, 0)``, zero everywhere except
        ``out[position] == amplitude``.

    Raises
    ------
    ModelError
        With :data:`ModelErrorCode.NONFINITE_SAMPLE` if ``amplitude`` is not finite; a
        probe carrying a NaN or an infinity would propagate through a filter under test
        and turn a measurement into a silent nonresult.
    IndexError
        If ``position`` is not in ``[0, n_samples)``. A probe with nowhere to put its
        impulse is a malformed request, not a zero signal, so it fails loudly. Note that
        this makes every length below 1 an error, since no index is then valid.

    Examples
    --------
    >>> impulse_probe(4)
    array([1., 0., 0., 0.])
    >>> impulse_probe(4, amplitude=-2.0, position=2)
    array([ 0.,  0., -2.,  0.])
    """
    length = max(int(n_samples), 0)
    if not np.isfinite(amplitude):
        raise ModelError(
            ModelErrorCode.NONFINITE_SAMPLE,
            f"impulse probe amplitude must be finite, got {amplitude!r}",
            context={"amplitude": float(amplitude), "n_samples": length},
        )
    index = int(position)
    if not 0 <= index < length:
        raise IndexError(
            f"impulse position {index} is outside [0, {length}) for a probe of "
            f"{length} sample(s)"
        )
    probe = np.zeros(length, dtype=np.float64)
    probe[index] = float(amplitude)
    return probe


def noise_probe(n_samples: int, *, user_seed: int) -> np.ndarray:
    """Draw deterministic unit-variance white noise from the reserved ``probe`` stream.

    The samples are the first ``n_samples`` outputs of the stream derived from
    ``(user_seed, constants.RNG_PROBE_STREAM_NAME)``, mapped by the frozen §10.3 rule:
    uniform on ``[-1, 1)`` scaled by ``sqrt(3)`` for unit *theoretical* variance. The
    realized variance of a finite draw fluctuates around 1 and is deliberately left
    uncorrected — the same rule as the aspiration source (model-v1 §10.3) — so a probe's
    level means the same thing at every length.

    Where the impulse of :func:`impulse_probe` concentrates all its energy in one sample,
    this probe spreads the same flat expected spectrum over the whole buffer. That is what
    a bandwidth fit wants: a long stationary excitation whose expected magnitude response
    is flat, so an estimator averages over many independent looks at the same poles
    instead of one transient.

    Every call re-opens the stream at its first output, so a shorter probe is always an
    exact prefix of a longer one with the same seed, and probes never accumulate hidden
    position state between calls.

    Parameters
    ----------
    n_samples
        Length of the probe in samples. Values below zero are treated as zero length,
        matching :meth:`klattwerk.model.rng.Xoshiro256StarStar.unit_variance_noise`.
    user_seed
        Root seed, an unsigned 64-bit integer in ``[0, 2**64)``. Distinct seeds give
        independent probe realizations; a repeated seed reproduces one bit-for-bit.

    Returns
    -------
    numpy.ndarray
        ``float64`` array of length ``max(n_samples, 0)``, every value in
        ``[-sqrt(3), sqrt(3))``.

    Raises
    ------
    OverflowError
        If ``user_seed`` is outside ``[0, 2**64)``.

    Notes
    -----
    Drawing from ``probe`` rather than ``aspiration`` is a correctness requirement, not
    tidiness: it is what lets a test generate a probe in the middle of a render session
    and still reproduce that render bit-for-bit.
    """
    stream = open_stream(user_seed, constants.RNG_PROBE_STREAM_NAME)
    return stream.unit_variance_noise(max(int(n_samples), 0))
