"""Independently derived resonator reference formulas for the analytic suite.

Every quantity here is derived directly from the conjugate-pole-pair definition of a
digital resonator (Klatt 1980 pole form; standard z-transform results), **not** from the
production code: this module must never import ``klattwerk`` — ``tests/test_boundaries.py``
enforces that — because the analytic suite compares the implementation against these
formulas, and a shared bug would otherwise validate itself.

Derivation route (deliberately different from the production exponential/cosine form)
--------------------------------------------------------------------------------------
A section with pole frequency ``F`` (Hz), pole bandwidth ``B`` (Hz), and sample rate
``fs`` (Hz) has the conjugate pole pair

.. code-block:: text

    r     = exp(-pi B / fs)          (pole radius)
    theta = 2 pi F / fs              (pole angle, radians)
    p     = r e^{j theta},  and its conjugate

The denominator polynomial is built by *multiplying the pole factors with complex
arithmetic*:

.. code-block:: text

    (1 - p z^-1)(1 - conj(p) z^-1) = 1 - (p + conj(p)) z^-1 + (p conj(p)) z^-2

so in the model's recursion convention ``y[n] = a x[n] + b y[n-1] + c y[n-2]``, i.e.
``H(z) = a / (1 - b z^-1 - c z^-2)``:

.. code-block:: text

    b =  (p + conj(p)).real          (= 2 r cos theta, by a different rounding route)
    c = -(p * conj(p)).real          (= -r^2, likewise)
    a =  1 - b - c                   (normalizes the DC magnitude |H(1)| to exactly 1)

The closed-form impulse response of the conjugate-pole-pair section follows from the
partial-fraction expansion of ``H(z)`` (equivalently the inverse z-transform pair for a
complex pole pair):

.. code-block:: text

    h[n] = a * r^n * sin((n + 1) theta) / sin(theta),      n >= 0

so the impulse comparison in the tests does not merely re-run a recursion.

All functions are vectorized over NumPy arrays and evaluate in IEEE-754 binary64.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def pole_radius(bandwidth_hz: ArrayLike, sample_rate_hz: float) -> NDArray[np.float64]:
    """Pole radius ``r = exp(-pi B / fs)`` of a resonator section.

    Parameters
    ----------
    bandwidth_hz : array_like
        Pole bandwidth ``B`` in Hz, ``B > 0`` for a stable section.
    sample_rate_hz : float
        Sample rate ``fs`` in Hz.

    Returns
    -------
    numpy.ndarray
        Radius ``r`` with the shape of ``bandwidth_hz``; ``0 < r < 1`` for ``B > 0``.
    """
    bandwidth = np.asarray(bandwidth_hz, dtype=np.float64)
    return np.exp(-np.pi * bandwidth / sample_rate_hz)


def pole_angle(frequency_hz: ArrayLike, sample_rate_hz: float) -> NDArray[np.float64]:
    """Pole angle ``theta = 2 pi F / fs`` of a resonator section, in radians.

    Parameters
    ----------
    frequency_hz : array_like
        Pole frequency ``F`` in Hz, ``0 < F < fs / 2`` for a resonant section.
    sample_rate_hz : float
        Sample rate ``fs`` in Hz.

    Returns
    -------
    numpy.ndarray
        Angle ``theta`` with the shape of ``frequency_hz``.
    """
    frequency = np.asarray(frequency_hz, dtype=np.float64)
    return 2.0 * np.pi * frequency / sample_rate_hz


def pole_location(
    frequency_hz: ArrayLike, bandwidth_hz: ArrayLike, sample_rate_hz: float
) -> NDArray[np.complex128]:
    """Upper-half-plane pole ``p = r e^{j theta}`` of a resonator section.

    Parameters
    ----------
    frequency_hz : array_like
        Pole frequency ``F`` in Hz.
    bandwidth_hz : array_like
        Pole bandwidth ``B`` in Hz.
    sample_rate_hz : float
        Sample rate ``fs`` in Hz.

    Returns
    -------
    numpy.ndarray
        Complex pole with nonnegative imaginary part for ``0 < F < fs / 2``. The other
        pole of the section is the complex conjugate.
    """
    radius = pole_radius(bandwidth_hz, sample_rate_hz)
    angle = pole_angle(frequency_hz, sample_rate_hz)
    return radius * np.exp(1j * angle)


def recursion_coefficients(
    frequency_hz: ArrayLike, bandwidth_hz: ArrayLike, sample_rate_hz: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Recursion coefficients ``(a, b, c)`` built from the conjugate pole pair.

    Expands ``(1 - p z^-1)(1 - conj(p) z^-1)`` with complex arithmetic — a different
    evaluation route than the exponential/cosine coefficient formulas — and maps the
    polynomial onto the recursion ``y[n] = a x[n] + b y[n-1] + c y[n-2]``:
    ``b = (p + conj(p)).real``, ``c = -(p conj(p)).real``. The numerator gain
    ``a = 1 - b - c`` is the denominator evaluated at ``z = 1``, which normalizes the DC
    magnitude ``|H(1)|`` to exactly unity.

    Parameters
    ----------
    frequency_hz : array_like
        Pole frequency ``F`` in Hz.
    bandwidth_hz : array_like
        Pole bandwidth ``B`` in Hz.
    sample_rate_hz : float
        Sample rate ``fs`` in Hz.

    Returns
    -------
    tuple of numpy.ndarray
        ``(a, b, c)``, each with the broadcast shape of the inputs.
    """
    pole = pole_location(frequency_hz, bandwidth_hz, sample_rate_hz)
    conjugate = np.conj(pole)
    b = np.real(pole + conjugate)
    c = -np.real(pole * conjugate)
    a = 1.0 - b - c
    return a, b, c


def frequency_response(
    frequency_hz: float,
    bandwidth_hz: float,
    sample_rate_hz: float,
    eval_frequencies_hz: ArrayLike,
) -> NDArray[np.complex128]:
    """Complex response of one section, evaluated directly from the polynomial.

    Evaluates ``H(f) = a / (1 - b z^-1 - c z^-2)`` with ``z^-1 = exp(-j 2 pi f / fs)``
    and the coefficients of :func:`recursion_coefficients`.

    Parameters
    ----------
    frequency_hz : float
        Pole frequency ``F`` in Hz.
    bandwidth_hz : float
        Pole bandwidth ``B`` in Hz.
    sample_rate_hz : float
        Sample rate ``fs`` in Hz.
    eval_frequencies_hz : array_like
        Frequencies (Hz) at which to evaluate the response.

    Returns
    -------
    numpy.ndarray
        Complex128 response with the shape of ``eval_frequencies_hz``.
    """
    a, b, c = recursion_coefficients(frequency_hz, bandwidth_hz, sample_rate_hz)
    eval_frequencies = np.asarray(eval_frequencies_hz, dtype=np.float64)
    z_inv = np.exp(-2j * np.pi * eval_frequencies / sample_rate_hz)
    return np.asarray(a / (1.0 - b * z_inv - c * z_inv * z_inv), dtype=np.complex128)


def cascade_frequency_response(
    formants_hz: ArrayLike,
    bandwidths_hz: ArrayLike,
    sample_rate_hz: float,
    eval_frequencies_hz: ArrayLike,
) -> NDArray[np.complex128]:
    """Complex response of a cascade: the product of the per-section responses.

    Parameters
    ----------
    formants_hz : array_like
        Section pole frequencies in Hz, one-dimensional.
    bandwidths_hz : array_like
        Section pole bandwidths in Hz, same shape as ``formants_hz``.
    sample_rate_hz : float
        Sample rate ``fs`` in Hz.
    eval_frequencies_hz : array_like
        Frequencies (Hz) at which to evaluate the response.

    Returns
    -------
    numpy.ndarray
        Complex128 product response with the shape of ``eval_frequencies_hz``.
    """
    formants = np.atleast_1d(np.asarray(formants_hz, dtype=np.float64))
    bandwidths = np.atleast_1d(np.asarray(bandwidths_hz, dtype=np.float64))
    eval_frequencies = np.asarray(eval_frequencies_hz, dtype=np.float64)
    response = np.ones(eval_frequencies.shape, dtype=np.complex128)
    for section_frequency, section_bandwidth in zip(formants, bandwidths, strict=True):
        response *= frequency_response(
            float(section_frequency), float(section_bandwidth), sample_rate_hz, eval_frequencies
        )
    return response


def impulse_response(
    frequency_hz: float, bandwidth_hz: float, sample_rate_hz: float, n_samples: int
) -> NDArray[np.float64]:
    """Closed-form impulse response of one conjugate-pole-pair section.

    From the inverse z-transform of ``a / ((1 - p z^-1)(1 - conj(p) z^-1))`` with
    ``p = r e^{j theta}``:

    .. code-block:: text

        h[n] = a * r^n * sin((n + 1) theta) / sin(theta),      n = 0 ... n_samples - 1

    where ``a`` is the DC-normalizing gain of :func:`recursion_coefficients`. This is a
    direct formula, not a recursion, so comparing a filter's impulse output against it is
    an independent check rather than a re-run of the same arithmetic.

    Parameters
    ----------
    frequency_hz : float
        Pole frequency ``F`` in Hz, ``0 < F < fs / 2`` (so ``sin(theta) != 0``).
    bandwidth_hz : float
        Pole bandwidth ``B`` in Hz.
    sample_rate_hz : float
        Sample rate ``fs`` in Hz.
    n_samples : int
        Number of samples ``h[0] ... h[n_samples - 1]`` to return.

    Returns
    -------
    numpy.ndarray
        Float64 impulse response of length ``n_samples``.
    """
    a, _, _ = recursion_coefficients(frequency_hz, bandwidth_hz, sample_rate_hz)
    radius = pole_radius(bandwidth_hz, sample_rate_hz)
    angle = float(pole_angle(frequency_hz, sample_rate_hz))
    sample_index = np.arange(n_samples, dtype=np.float64)
    envelope = np.power(radius, sample_index)
    return np.asarray(
        a * envelope * np.sin((sample_index + 1.0) * angle) / np.sin(angle),
        dtype=np.float64,
    )


def frequency_bandwidth_from_pole(
    pole: ArrayLike, sample_rate_hz: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Invert the pole map: ``p = r e^{j theta}`` back to ``(frequency_hz, bandwidth_hz)``.

    Inverts ``theta = 2 pi F / fs`` and ``r = exp(-pi B / fs)``:

    .. code-block:: text

        frequency_hz = atan2(Im p, Re p) * fs / (2 pi)
        bandwidth_hz = -ln|p| * fs / pi

    Parameters
    ----------
    pole : array_like
        Complex pole location(s); pass the upper-half-plane pole for a positive
        frequency (the conjugate maps to the negated frequency).
    sample_rate_hz : float
        Sample rate ``fs`` in Hz.

    Returns
    -------
    tuple of numpy.ndarray
        ``(frequency_hz, bandwidth_hz)`` with the shape of ``pole``.
    """
    pole_array = np.asarray(pole, dtype=np.complex128)
    angle = np.arctan2(pole_array.imag, pole_array.real)
    frequency = angle * sample_rate_hz / (2.0 * np.pi)
    bandwidth = -np.log(np.abs(pole_array)) * sample_rate_hz / np.pi
    return np.asarray(frequency, dtype=np.float64), np.asarray(bandwidth, dtype=np.float64)
