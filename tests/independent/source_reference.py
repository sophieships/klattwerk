"""Independently derived source-timing references for the Gate 2 schedule suite.

Every quantity here is derived from the published equations that ``specs/model-v1.md``
transcribes — the KLSYN88 three-sine flutter formula (Klatt & Klatt 1990), the Praat
local-jitter definition, and elementary calculus on a piecewise-linear ``F0`` contour —
**never** from the production code. This module must not import ``klattwerk``;
``tests/test_boundaries.py`` enforces that, because the analytic suite compares the
implementation against these formulas and a shared bug would otherwise validate itself.

Derivations
-----------
**Constant baseline.** With ``f_inst(t) = f`` constant and unit period multipliers, the
cycle contract ``integral_{t_k}^{t_{k+1}} f dt = 1`` gives ``Phi(t) = f * t`` and the
event schedule ``t_k = k / f`` exactly.

**Linear glide.** On a single linear segment ``f(t) = f_a + r * t`` starting at ``t = 0``,
the absolute phase is the elementary integral

.. code-block:: text

    Phi(t) = f_a * t + r * t**2 / 2        [cycles]

Setting ``Phi(t) = c`` and solving the quadratic ``(r/2) t**2 + f_a t - c = 0`` for the
positive root gives ``t = (-f_a + sqrt(f_a**2 + 2 r c)) / r``. Multiplying numerator and
denominator by the conjugate yields the numerically stable equivalent

.. code-block:: text

    t(c) = 2 c / ( f_a + sqrt(f_a**2 + 2 r c) )

which avoids the catastrophic cancellation of the textbook root when ``|r|`` is small and
reduces *exactly* to ``c / f_a`` when ``r = 0`` — one formula covers the whole family.

**Flutter.** The published KLSYN88 form is transcribed directly, with its constants
inlined here rather than read from the implementation's constant table:

.. code-block:: text

    delta_f0(t) = (FL / 50) * (F0(t) / 100)
                  * [ sin(2 pi 12.7 t) + sin(2 pi 7.1 t) + sin(2 pi 4.7 t) ]     [Hz]

**Numerical phase integral.** ``Phi(t) = integral_0^t f_inst`` evaluated by fine-grid
composite Simpson quadrature with a stated convergence check: the interval is split at
the ``F0`` knots (the only points where the integrand's derivative is discontinuous), and
on each smooth segment the panel count is doubled until the Richardson error estimate
``|I_{2n} - I_n| / 15`` — the standard estimate for a fourth-order rule — falls below the
segment's share of the requested tolerance. Non-convergence raises rather than returning
a degraded value. This integral is the cross-check on the closed forms above and on the
implementation's closed-form antiderivative; it deliberately shares no algebra with them.

**Local jitter.** Praat's local jitter over consecutive periods ``T_0 .. T_{N-1}``:

.. code-block:: text

    J_local = 100 * mean_{k=1..N-1} |T_k - T_{k-1}| / mean_{k=0..N-1} T_k     [%]

**Glottal pulse.** The KLGLOTT88 open-phase flow ``U_g(t) = a t^2 - b t^3`` (Klatt & Klatt
1990), rewritten on the normalized open interval ``x = phase / OQ in [0, 1]`` with roots
pinned at both ends, is ``x^2 - x^3`` up to scale. Its interior extremum solves
``2x - 3x^2 = 0`` at ``x = 2/3`` where the value is ``4/27``, so the unit-peak form is
``(27/4) (x^2 - x^3)`` — the ``27/4`` is re-derived here from the calculus, not read from
the implementation's constant table.

**Radiation and tilt transfer magnitudes.** Frequency responses are evaluated directly as
complex numbers, ``H(e^{j omega})`` with ``omega = 2 pi f / fs`` — never via the
``2 sin(omega/2)`` identity or the closed-form pole solution the implementation uses, so a
shared algebraic slip cannot validate itself. The one-pole tilt coefficient is recovered by
monotone bisection on the attenuation, which model-v1 §8.2 explicitly permits as a test
cross-check (and forbids on the render path).

**Time-domain filters.** :func:`first_difference` and :func:`one_pole_lowpass` realize the
§8.1/§8.2 difference equations as explicit sample recursions (a plain Python loop for the
recursive filter — deliberately not ``scipy.signal.lfilter``, which the implementation
uses, so the two computations share no library code path).

All functions evaluate in IEEE-754 binary64 and are vectorized where meaningful.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

#: Flutter component frequencies in Hz, transcribed from the published formula
#: (Klatt & Klatt 1990), in the published listing order.
FLUTTER_COMPONENT_HZ: tuple[float, float, float] = (12.7, 7.1, 4.7)

#: Published flutter scaling divisors: ``delta_f0 = (FL / 50) * (F0 / 100) * S(t)``.
FLUTTER_AMOUNT_DIVISOR: float = 50.0
FLUTTER_F0_DIVISOR: float = 100.0


def constant_f0_event_times_s(f0_hz: float, n_events: int) -> NDArray[np.float64]:
    """Analytic cycle-start times ``t_k = k / f`` for a constant baseline.

    With ``f_inst(t) = f0_hz`` and unit period multipliers, ``Phi(t) = f * t`` and the
    cycle contract ``Phi(t_k) = k`` inverts to ``t_k = k / f`` exactly.

    Parameters
    ----------
    f0_hz : float
        Constant fundamental frequency in Hz, ``> 0``.
    n_events : int
        Number of event times ``t_0 .. t_{n_events - 1}`` to return.

    Returns
    -------
    numpy.ndarray
        Float64 event times in seconds, ``t_0 = 0``.
    """
    return np.arange(n_events, dtype=np.float64) / float(f0_hz)


def linear_glide_phase_cycles(
    f_start_hz: float, slope_hz_per_s: float, times_s: ArrayLike
) -> NDArray[np.float64]:
    """Closed-form phase ``Phi(t) = f_a t + r t^2 / 2`` of a linear glide, in cycles.

    Elementary integral of ``f(t) = f_a + r t`` from 0 to ``t``; valid while ``t`` stays
    inside the linear segment that starts at ``t = 0``.

    Parameters
    ----------
    f_start_hz : float
        Baseline frequency ``f_a`` at ``t = 0``, in Hz.
    slope_hz_per_s : float
        Baseline slope ``r`` in Hz/s (may be zero or negative).
    times_s : array_like
        Evaluation instants in seconds.

    Returns
    -------
    numpy.ndarray
        Accumulated cycles at each instant, float64, shape of ``times_s``.
    """
    t = np.asarray(times_s, dtype=np.float64)
    return np.asarray(f_start_hz * t + 0.5 * slope_hz_per_s * t * t)


def linear_glide_event_time_s(
    f_start_hz: float, slope_hz_per_s: float, cycles: ArrayLike
) -> NDArray[np.float64]:
    """Closed-form inversion ``t(c)`` of the linear-glide phase integral.

    Solves ``f_a t + r t^2 / 2 = c`` for the positive root in the numerically stable
    conjugate form (see the module docstring for the derivation):

    .. code-block:: text

        t(c) = 2 c / ( f_a + sqrt(f_a**2 + 2 r c) )

    Exact for ``r = 0`` (reduces to ``c / f_a``) and free of the small-``r``
    cancellation of the textbook quadratic root.

    Parameters
    ----------
    f_start_hz : float
        Baseline frequency ``f_a`` at ``t = 0``, in Hz, ``> 0``.
    slope_hz_per_s : float
        Baseline slope ``r`` in Hz/s. The discriminant ``f_a**2 + 2 r c`` must be
        nonnegative for every requested ``c`` (always true while ``f`` stays positive).
    cycles : array_like
        Accumulated-cycle targets ``c >= 0``.

    Returns
    -------
    numpy.ndarray
        Event times in seconds, float64, shape of ``cycles``.
    """
    c = np.asarray(cycles, dtype=np.float64)
    discriminant = f_start_hz * f_start_hz + 2.0 * slope_hz_per_s * c
    return np.asarray(2.0 * c / (f_start_hz + np.sqrt(discriminant)))


def flutter_delta_hz_published(
    times_s: ArrayLike, f0_hz: ArrayLike, amount_pct: float
) -> NDArray[np.float64]:
    """The published KLSYN88 flutter formula, evaluated directly as written.

    .. code-block:: text

        delta_f0(t) = (FL / 50) * (F0(t) / 100)
                      * [ sin(2 pi 12.7 t) + sin(2 pi 7.1 t) + sin(2 pi 4.7 t) ]

    with the constants inlined in this module (an independent transcription, not a read
    of the implementation's constant table). Time origin is render start, ``t = 0``.

    Parameters
    ----------
    times_s : array_like
        Evaluation instants in seconds from render start.
    f0_hz : array_like
        Baseline ``F0`` values at ``times_s`` in Hz, broadcastable against ``times_s``.
    amount_pct : float
        Flutter amount ``FL`` in percent.

    Returns
    -------
    numpy.ndarray
        ``delta_f0`` in Hz, float64, broadcast shape of the inputs.
    """
    t = np.asarray(times_s, dtype=np.float64)
    f0 = np.asarray(f0_hz, dtype=np.float64)
    shape = np.zeros_like(t)
    for component_hz in FLUTTER_COMPONENT_HZ:
        shape = shape + np.sin(2.0 * np.pi * component_hz * t)
    return np.asarray((amount_pct / FLUTTER_AMOUNT_DIVISOR) * (f0 / FLUTTER_F0_DIVISOR) * shape)


def piecewise_linear_hz(
    times_s: ArrayLike, knot_times_s: ArrayLike, knot_values_hz: ArrayLike
) -> NDArray[np.float64]:
    """Piecewise-linear contour with held ends — the published line-segment model.

    Linear interpolation between knots, first value held before the first knot, last
    value held after the last knot (Klatt 1980 line-segment control, as restated in
    model-v1 §4.1). Implemented with :func:`numpy.interp`, which realizes exactly these
    semantics.

    Parameters
    ----------
    times_s : array_like
        Evaluation instants in seconds.
    knot_times_s : array_like
        Strictly increasing knot times in seconds.
    knot_values_hz : array_like
        Knot values in Hz, same length as ``knot_times_s``.

    Returns
    -------
    numpy.ndarray
        Interpolated values, float64, shape of ``times_s``.
    """
    t = np.asarray(times_s, dtype=np.float64)
    return np.asarray(np.interp(t, knot_times_s, knot_values_hz))


def instantaneous_frequency_hz(
    times_s: ArrayLike,
    knot_times_s: ArrayLike,
    knot_values_hz: ArrayLike,
    amount_pct: float,
) -> NDArray[np.float64]:
    """Instantaneous frequency: piecewise-linear baseline plus published flutter.

    ``f_inst(t) = f_base(t) + delta_f0(t)`` with ``f_base`` from
    :func:`piecewise_linear_hz` and ``delta_f0`` from :func:`flutter_delta_hz_published`.

    Parameters
    ----------
    times_s : array_like
        Evaluation instants in seconds.
    knot_times_s : array_like
        Baseline ``F0`` knot times in seconds, strictly increasing.
    knot_values_hz : array_like
        Baseline ``F0`` knot values in Hz.
    amount_pct : float
        Flutter amount ``FL`` in percent; 0 disables flutter.

    Returns
    -------
    numpy.ndarray
        ``f_inst`` in Hz, float64, shape of ``times_s``.
    """
    f_base = piecewise_linear_hz(times_s, knot_times_s, knot_values_hz)
    return np.asarray(f_base + flutter_delta_hz_published(times_s, f_base, amount_pct))


def _composite_simpson(values: NDArray[np.float64], step_s: float) -> float:
    """Composite Simpson rule over uniformly spaced samples (odd count, >= 3)."""
    interior_odd = float(np.sum(values[1:-1:2]))
    interior_even = float(np.sum(values[2:-2:2]))
    return (float(values[0]) + float(values[-1]) + 4.0 * interior_odd + 2.0 * interior_even) * (
        step_s / 3.0
    )


def numerical_phase_cycles(
    t_end_s: float,
    knot_times_s: ArrayLike,
    knot_values_hz: ArrayLike,
    amount_pct: float,
    *,
    abs_tol_cycles: float = 1e-11,
    initial_panels: int = 64,
    max_doublings: int = 22,
) -> float:
    """High-accuracy numerical phase integral ``Phi(t_end) = integral_0^t_end f_inst``.

    Fine-grid composite Simpson quadrature with a stated convergence check, used as an
    independent cross-check on the closed-form antiderivatives. The integration interval
    is split at the baseline knots strictly inside ``(0, t_end)`` — the only points where
    the integrand's derivative is discontinuous — so each segment is smooth and Simpson
    converges at fourth order. On each segment the panel count is doubled until the
    Richardson error estimate ``|I_{2n} - I_n| / 15`` falls at or below the segment's
    equal share of ``abs_tol_cycles``; exhausting ``max_doublings`` raises rather than
    returning a silently degraded value.

    Parameters
    ----------
    t_end_s : float
        Upper integration limit in seconds, ``> 0``.
    knot_times_s : array_like
        Baseline ``F0`` knot times in seconds, strictly increasing.
    knot_values_hz : array_like
        Baseline ``F0`` knot values in Hz.
    amount_pct : float
        Flutter amount ``FL`` in percent; 0 integrates the bare baseline.
    abs_tol_cycles : float, optional
        Absolute convergence tolerance on the whole integral, in cycles.
    initial_panels : int, optional
        Simpson panel count per segment before any doubling.
    max_doublings : int, optional
        Maximum panel-count doublings per segment before failing.

    Returns
    -------
    float
        Accumulated cycles at ``t_end_s``, converged to ``abs_tol_cycles``.

    Raises
    ------
    ValueError
        If ``t_end_s`` is not positive.
    RuntimeError
        If any segment fails the convergence check within ``max_doublings``.
    """
    if not t_end_s > 0.0:
        raise ValueError(f"t_end_s must be positive, got {t_end_s!r}")
    knot_times = np.asarray(knot_times_s, dtype=np.float64)
    interior = [float(t) for t in knot_times if 0.0 < t < t_end_s]
    boundaries = [0.0, *interior, float(t_end_s)]
    n_segments = len(boundaries) - 1
    tol_per_segment = abs_tol_cycles / n_segments

    def segment_integral(a: float, b: float) -> float:
        def simpson(panels: int) -> float:
            grid = np.linspace(a, b, 2 * panels + 1)
            f_inst = instantaneous_frequency_hz(grid, knot_times_s, knot_values_hz, amount_pct)
            return _composite_simpson(f_inst, (b - a) / (2.0 * panels))

        panels = initial_panels
        previous = simpson(panels)
        for _ in range(max_doublings):
            panels *= 2
            current = simpson(panels)
            if abs(current - previous) / 15.0 <= tol_per_segment:
                return current
            previous = current
        raise RuntimeError(
            f"Simpson quadrature on [{a}, {b}] did not converge to {tol_per_segment} cycles"
            f" within {max_doublings} doublings (final panel count {panels})"
        )

    total = 0.0
    for a, b in zip(boundaries[:-1], boundaries[1:], strict=True):
        total += segment_integral(a, b)
    return total


def local_jitter_pct(periods_s: ArrayLike) -> float:
    """Praat local jitter of a realized finite period sequence, in percent.

    .. code-block:: text

        J_local = 100 * mean_{k=1..N-1} |T_k - T_{k-1}| / mean_{k=0..N-1} T_k

    The numerator averages the ``N - 1`` absolute successive differences; the
    denominator averages all ``N`` periods. Evaluated on the exact finite sequence —
    never on a distribution parameter.

    Parameters
    ----------
    periods_s : array_like
        Consecutive periods ``T_0 .. T_{N-1}`` in seconds, ``N >= 2``.

    Returns
    -------
    float
        Local jitter in percent.

    Raises
    ------
    ValueError
        If fewer than two periods are supplied (the metric does not exist).
    """
    periods = np.asarray(periods_s, dtype=np.float64).ravel()
    if periods.size < 2:
        raise ValueError(f"local jitter requires >= 2 periods, got {periods.size}")
    return 100.0 * float(np.mean(np.abs(np.diff(periods)))) / float(np.mean(periods))


def normalized_flow_pulse(phase_in_cycle: ArrayLike, open_quotient: float) -> NDArray[np.float64]:
    """Unit-peak KLGLOTT88 flow pulse, re-derived from the published two-parameter form.

    With ``x = phase / OQ``, the open-phase polynomial with double root at open onset and
    a simple root at closure is ``x^2 - x^3``; scaling by ``27/4`` (the reciprocal of its
    value ``4/27`` at the interior extremum ``x = 2/3``) makes the peak exactly 1. The
    pulse is nonzero exactly for ``phase in (0, OQ)`` and zero on the closed phase.

    Parameters
    ----------
    phase_in_cycle : array_like
        Normalized cycle phase values in ``[0, 1)``, any shape.
    open_quotient : float
        Open quotient ``OQ`` in ``(0, 1]``.

    Returns
    -------
    numpy.ndarray
        Pulse values in ``[0, 1]``, float64, shape of ``phase_in_cycle``.
    """
    phase = np.asarray(phase_in_cycle, dtype=np.float64)
    x = phase / float(open_quotient)
    x = np.where((x > 0.0) & (x < 1.0), x, 0.0)
    return np.asarray((27.0 / 4.0) * (x * x - x * x * x))


def first_difference_magnitude(freq_hz: float, sample_rate_hz: float) -> float:
    """Magnitude ``|1 - e^{-j omega}|`` of the bare first difference at a frequency.

    Evaluated directly in complex arithmetic — not via the ``2 sin(omega / 2)`` identity
    the implementation's normalization constant is derived from, so the two computations
    agree only if the algebra is right.

    Parameters
    ----------
    freq_hz : float
        Evaluation frequency in Hz.
    sample_rate_hz : float
        Sample rate the differentiator runs at, in Hz.

    Returns
    -------
    float
        The transfer magnitude of ``1 - z^{-1}`` at ``freq_hz``.
    """
    omega = 2.0 * np.pi * freq_hz / sample_rate_hz
    return float(np.abs(1.0 - np.exp(-1j * omega)))


def first_difference(
    x: ArrayLike, gain: float, previous_input: float = 0.0
) -> NDArray[np.float64]:
    """The §8.1 radiation difference equation ``y[n] = g (x[n] - x[n-1])``, directly.

    Parameters
    ----------
    x : array_like
        Input samples, one-dimensional.
    gain : float
        The normalization gain ``g_r``.
    previous_input : float, optional
        ``x[-1]``, zero at render start.

    Returns
    -------
    numpy.ndarray
        Differentiated samples, float64, same length as ``x``.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    shifted = np.concatenate((np.array([previous_input], dtype=np.float64), x_arr[:-1]))
    return np.asarray((x_arr - shifted) * float(gain))


def one_pole_lowpass(
    x: ArrayLike, pole: float, previous_output: float = 0.0
) -> NDArray[np.float64]:
    """The §8.2 unity-DC one-pole recursion ``y[n] = (1 - a) x[n] + a y[n-1]``, directly.

    A plain Python sample loop — deliberately not ``scipy.signal.lfilter``, which the
    implementation uses, so the reference shares no library code path with it.

    Parameters
    ----------
    x : array_like
        Input samples, one-dimensional.
    pole : float
        The pole ``a`` in ``[0, 1)``.
    previous_output : float, optional
        ``y[-1]``, zero at render start.

    Returns
    -------
    numpy.ndarray
        Filtered samples, float64, same length as ``x``.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    a = float(pole)
    b = 1.0 - a
    y = np.empty_like(x_arr)
    state = float(previous_output)
    for n in range(x_arr.size):
        state = b * x_arr[n] + a * state
        y[n] = state
    return y


def one_pole_attenuation_db(pole: float, freq_hz: float, sample_rate_hz: float) -> float:
    """Attenuation in dB of ``H(z) = (1 - a)/(1 - a z^{-1})`` at a frequency, directly.

    ``H(e^{j omega})`` is evaluated in complex arithmetic from the transfer function as
    written — no magnitude-squared expansion shared with the implementation's closed-form
    pole solution.

    Parameters
    ----------
    pole : float
        The pole ``a`` in ``[0, 1)``.
    freq_hz : float
        Evaluation frequency in Hz.
    sample_rate_hz : float
        Sample rate the filter runs at, in Hz.

    Returns
    -------
    float
        ``-20 log10 |H|`` in dB (positive for attenuation); ``0.0`` for ``a = 0``.
    """
    a = float(pole)
    if a == 0.0:
        return 0.0
    omega = 2.0 * np.pi * freq_hz / sample_rate_hz
    response = (1.0 - a) / (1.0 - a * np.exp(-1j * omega))
    return -20.0 * float(np.log10(np.abs(response)))


def solve_tilt_pole_bisection(
    tilt_db: float, freq_hz: float, sample_rate_hz: float
) -> float:
    """Recover the tilt pole by monotone bisection on the realized attenuation.

    The attenuation of the unity-DC one-pole low-pass at a fixed frequency is strictly
    increasing in the pole on ``[0, 1)``, so bisection converges unconditionally. This is
    the independent cross-check model-v1 §8.2 explicitly permits in tests and forbids on
    the render path.

    Parameters
    ----------
    tilt_db : float
        Requested attenuation at ``freq_hz``, in dB, ``>= 0``.
    freq_hz : float
        Reference frequency in Hz (3000 for the tilt control).
    sample_rate_hz : float
        Sample rate the filter runs at, in Hz.

    Returns
    -------
    float
        The pole ``a`` whose attenuation matches ``tilt_db``, to bisection exhaustion
        (adjacent representable values); exactly ``0.0`` for ``tilt_db = 0``.
    """
    if tilt_db == 0.0:
        return 0.0
    lo, hi = 0.0, 1.0 - 1e-16
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if one_pole_attenuation_db(mid, freq_hz, sample_rate_hz) < tilt_db:
            lo = mid
        else:
            hi = mid
    return lo
