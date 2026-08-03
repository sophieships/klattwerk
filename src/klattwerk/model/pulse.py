"""Normalized glottal pulse, radiation first difference, and source spectral tilt.

Implements ``specs/model-v1.md`` §7.2, §8.1, and §8.2 for ``cascade-klatt-v1``: the
unit-peak KLGLOTT88-derived flow pulse, the radiation differentiator with its exact 1 kHz
magnitude normalization, and the unity-DC one-pole tilt filter with the stable closed-form
pole solution. All three stages run at the oversampled rate ``fs_os = M x fs`` (§2.1); the
base rate never sees any of them directly. Stage *ordering* — pulse, shimmer, radiation,
voicing gain, tilt, decimate — is the frozen tap order of §2.2 and belongs to the source
chain, not to this module: these are the kernels, applied by the caller in that order.

Conventions used throughout
---------------------------
- Filter state is a single caller-carried float. For :func:`apply_radiation` it is the
  previous *input* sample (the one-sample delay of the first difference, §8.1); for
  :func:`apply_tilt` it is the previous *output* sample ``y[n-1]``. Both start at 0.0 at
  render start and are carried continuously thereafter — across cycle boundaries,
  trajectory knots, and tilt coefficient updates (§4.3, §8.2). A state reset at any of
  those points is the named click defect of model-v1 §4.3.
- Chunking contract: filtering a signal in consecutive chunks, passing each call's
  returned final state as the next call's ``zi``, reproduces the single-call output
  bit-identically (up to the sign of exact zeros in a degenerate all-zero corner). This
  is what lets the source chain apply the tilt filter block by block on the §3.3 grid.
- All arithmetic is IEEE-754 binary64 (§1.3). ``sin``, ``cos``, ``exp``/``expm1`` round
  per the host math library; every exactness claim below is either structural (unity DC
  gain, the T = 0 bypass, the unit pulse peak) or a measured floating-point margin.
- An unsupported sample rate raises :class:`klattwerk.model.errors.ModelError` with
  ``UNSUPPORTED_SAMPLE_RATE``. Structural misuse of the API — an out-of-domain open
  quotient or pole, a negative tilt, wrong array rank — raises :class:`TypeError`: those
  are caller bugs (the schema layer validates every public control before the model runs),
  not model refusals.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import lfilter

from klattwerk.model.constants import (
    GLOTTAL_PULSE_NORMALIZATION,
    RADIATION_NORMALIZATION_HZ,
    TILT_REFERENCE_HZ,
)
from klattwerk.model.errors import ModelError, ModelErrorCode

__all__ = [
    "apply_radiation",
    "apply_tilt",
    "normalized_pulse",
    "radiation_gain",
    "tilt_pole",
]


def _check_rate(sample_rate_hz: float, reference_hz: float) -> float:
    """Refuse a rate that cannot carry the given normalization reference frequency."""
    fs = float(sample_rate_hz)
    if not (math.isfinite(fs) and fs > 2.0 * reference_hz):
        raise ModelError(
            ModelErrorCode.UNSUPPORTED_SAMPLE_RATE,
            "sample rate must be finite and place the normalization reference strictly "
            "below Nyquist; every supported oversampled rate (>= 4 x 44100 Hz) does",
            {"sample_rate_hz": fs, "reference_hz": reference_hz},
        )
    return fs


def normalized_pulse(phase_in_cycle: np.ndarray, open_quotient: float) -> np.ndarray:
    """Evaluate the unit-peak KLGLOTT88 flow pulse of model-v1 §7.2.

    With ``x = phase / open_quotient``, the open-phase polynomial is, verbatim from
    §7.2:

    .. code-block:: text

        u(x) = (27/4) (x^2 - x^3)    for 0 <= x <= 1
        u(x) = 0                     otherwise (phase >= OQ, or outside the cycle)

    so the pulse is nonzero exactly for ``phase in (0, open_quotient)`` — the open
    interval measured by the strict source-domain open-quotient test — and identically
    zero on the closed phase. The peak sits at ``x = 2/3``
    (:data:`~klattwerk.model.constants.GLOTTAL_PULSE_PEAK_PHASE`) and equals exactly 1:
    the binary64 evaluation ``(27/4) * (x*x - x*x*x)`` at ``x = fl(2/3)`` returns exactly
    ``1.0``, and division by ``open_quotient`` recovers ``fl(2/3)`` from
    ``fl(2/3) * open_quotient`` across the accepted [0.2, 0.9] envelope (measured, all
    tested quotients), so the unit peak is exact, not approximate.

    Amplitude is deliberately **not** folded in. The unit peak is what keeps amplitude
    semantics separate from period and open quotient: the per-cycle shimmer multiplier
    ``q_k`` (§7.3) and the voicing gain (§9) multiply downstream, and both the gain
    contract and the mean-one shimmer contract of §12.3 are statable only because this
    function's peak is 1 regardless of ``open_quotient`` or period (§7.2).

    Parameters
    ----------
    phase_in_cycle : np.ndarray
        Normalized cycle phase values ``phi in [0, 1)`` (§5.5), any shape; converted to
        float64. Values outside ``(0, open_quotient)`` — including any nonfinite value —
        map to 0.0; the render path never produces nonfinite phase, and the chain-level
        nonfinite scan is the detector of record for corruption.
    open_quotient : float
        The latched per-cycle open quotient ``OQ_k`` (§6), in ``(0, 1]``. The schema
        layer restricts documents to [0.2, 0.9]; this kernel accepts the mathematical
        domain and raises ``TypeError`` outside it, because a quotient above 1 would
        break the open-interval contract and one at or below 0 has no open phase.

    Returns
    -------
    np.ndarray
        Pulse values ``u``, same shape as ``phase_in_cycle``, in ``[0, 1]``.
    """
    oq = float(open_quotient)
    if not (math.isfinite(oq) and 0.0 < oq <= 1.0):
        raise TypeError(f"open_quotient must be a finite value in (0, 1]; got {oq!r}")
    phi = np.asarray(phase_in_cycle, dtype=np.float64)
    x = phi / oq
    # Zero the closed phase BEFORE the polynomial: x = 0 makes the polynomial exactly
    # 0.0, avoids overflow warnings for far-out-of-cycle phases, and leaves the open
    # phase bit-identical to evaluating the polynomial directly.
    x = np.where((x > 0.0) & (x < 1.0), x, 0.0)
    return GLOTTAL_PULSE_NORMALIZATION * (x * x - x * x * x)


def radiation_gain(sample_rate_hz: float) -> float:
    """Radiation normalization gain ``g_r`` of model-v1 §8.1.

    .. code-block:: text

        g_r = 1 / (2 sin(pi * 1000 Hz / fs_os))

    For the first difference ``1 - z^-1`` the magnitude at frequency ``f`` is
    ``2 sin(pi f / fs_os)``, so this gain makes ``|R(e^{j omega_1})|`` exactly 1 at the
    1 kHz reference (:data:`~klattwerk.model.constants.RADIATION_NORMALIZATION_HZ`) at
    every supported oversampled rate, to floating-point error (§8.1 quotes <= 1.1e-16;
    this implementation measures the same order across all six supported ``fs_os``).
    The 1 kHz reference is a project convention [C], not historical compatibility.

    Parameters
    ----------
    sample_rate_hz : float
        The rate the radiation stage runs at — the *oversampled* rate ``fs_os``, never
        the base rate (§2.1). Must be finite with 1 kHz strictly below Nyquist, else
        ``ModelError`` (``UNSUPPORTED_SAMPLE_RATE``); every supported ``fs_os`` is
        orders of magnitude above that floor.

    Returns
    -------
    float
        The gain ``g_r``.
    """
    fs = _check_rate(sample_rate_hz, RADIATION_NORMALIZATION_HZ)
    return 1.0 / (2.0 * math.sin(math.pi * RADIATION_NORMALIZATION_HZ / fs))


def apply_radiation(
    x: np.ndarray, sample_rate_hz: float, *, zi: float = 0.0
) -> tuple[np.ndarray, float]:
    """Apply the radiation first difference ``R(z) = g_r (1 - z^-1)`` (model-v1 §8.1).

    .. code-block:: text

        y[n] = g_r * (x[n] - x[n-1])        with x[-1] = zi

    The state is one sample of the **pre-radiation** input signal, initialized to zero
    at render start and carried continuously thereafter — including across cycle
    boundaries and trajectory knots (§8.1). Because each output depends only on two
    inputs and the arithmetic is elementwise (subtract, then scale), chunked application
    with carried state is bit-identical to a single call.

    This filter is applied **exactly once** in the chain, to the periodic stem only —
    the aspiration stem is never differentiated (§2.2). A second application adds an
    unintended further 6 dB/octave rise that masquerades as reduced tilt; the
    single-application audit lives at the source-chain level, not here. The stage
    carries an analytic group delay of exactly half an oversampled sample,
    ``1/(2 fs_os)`` (§15.5), which the convergence comparison compensates.

    Parameters
    ----------
    x : np.ndarray
        Input samples at the oversampled rate, one-dimensional; converted to float64.
    sample_rate_hz : float
        The oversampled rate ``fs_os`` in Hz; validated as in :func:`radiation_gain`.
    zi : float, optional
        The input sample immediately before ``x[0]``. Zero (the default) is correct
        only at render start, where the source genuinely does not exist yet (§15.4).

    Returns
    -------
    tuple[np.ndarray, float]
        ``(y, final_state)``: the differentiated signal (same length as ``x``) and the
        last input sample, to pass as ``zi`` for the continuation. With empty input the
        state is returned unchanged.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 1:
        raise TypeError(f"x must be one-dimensional; got shape {x_arr.shape}")
    state = float(zi)
    gain = radiation_gain(sample_rate_hz)
    if x_arr.size == 0:
        return x_arr.copy(), state
    y = np.diff(x_arr, prepend=state) * gain
    return y, float(x_arr[-1])


def tilt_pole(tilt_db_at_3khz: float, sample_rate_hz: float) -> float:
    """Solve for the tilt pole ``a`` from the attenuation-at-3-kHz condition (§8.2).

    The filter is ``H_tilt(z) = (1 - a)/(1 - a z^-1)`` and the pole is defined by
    ``20 log10 |H_tilt(e^{j omega_3})| = -T`` with ``T = tilt_db_at_3khz`` and
    ``omega_3 = 2 pi * 3000 / fs_os``. This function evaluates the **stable closed
    form** of model-v1 §8.2, exactly as mandated — including both algebraic identities:

    .. code-block:: text

        G^2   = exp(-T ln10 / 10)          D = -expm1(-T ln10 / 10)
        c     = cos(omega_3)
        b - 1 = (1 - c) G^2 / D            (exact; avoids cancellation at small T)
        a     = 1 / (b + sqrt((b - 1)(b + 1)))   (avoids cancellation at large b)

    computed here as ``a = 1 / ((b-1) + 1 + sqrt((b-1) ((b-1) + 2)))`` so that ``b`` is
    never formed by the cancellation-prone route. Measured residual of the realized
    attenuation over ``T in [0, 40]`` dB and all supported ``fs_os``: below 3e-12 dB
    against the 1e-6 dB analytic requirement. A monotone bisection on ``a`` is permitted
    as a *test* cross-check only; it must never replace this closed form on the render
    path, because its tolerance would become an undocumented model parameter (§8.2).

    **Bypass.** ``T == 0`` returns exactly ``a = 0.0``. The special case exists only to
    avoid evaluating ``0/0`` in ``b``, not as a behavioural branch: the closed form is
    continuous with ``a -> 0`` as ``T -> 0+`` (§8.2). The same guard covers the one
    other input where ``D`` evaluates to exactly zero: a subnormal ``T`` small enough
    (below about 2e-323) that ``T ln10 / 10`` underflows to zero in binary64, where the
    mathematically nonzero pole is far below the smallest subnormal and 0.0 *is* the
    correctly rounded result.

    Parameters
    ----------
    tilt_db_at_3khz : float
        Extra attenuation ``T`` at 3 kHz relative to DC, in dB, ``T >= 0``. The schema
        envelope is [0, 40] dB; this kernel accepts any finite nonnegative value and
        raises ``TypeError`` otherwise (a negative tilt would demand a *boost*, which
        this one-pole low-pass cannot produce).
    sample_rate_hz : float
        The rate the tilt filter runs at — the *oversampled* rate ``fs_os`` (§8.2).
        Must be finite with 3 kHz (:data:`~klattwerk.model.constants.TILT_REFERENCE_HZ`)
        strictly below Nyquist, else ``ModelError`` (``UNSUPPORTED_SAMPLE_RATE``).

    Returns
    -------
    float
        The pole ``a``, with ``a == 0.0`` exactly for ``T == 0`` and ``0 < a < 1``
        for every ``T > 0``.
    """
    tilt_db = float(tilt_db_at_3khz)
    if not (math.isfinite(tilt_db) and tilt_db >= 0.0):
        raise TypeError(f"tilt_db_at_3khz must be finite and >= 0 dB; got {tilt_db!r}")
    fs = _check_rate(sample_rate_hz, TILT_REFERENCE_HZ)
    if tilt_db == 0.0:
        return 0.0
    omega_3 = 2.0 * math.pi * TILT_REFERENCE_HZ / fs
    c = math.cos(omega_3)
    exponent = -tilt_db * math.log(10.0) / 10.0
    g_sq = math.exp(exponent)
    d = -math.expm1(exponent)
    if d == 0.0:
        # Subnormal T: the exponent underflowed, so the true pole is below the smallest
        # subnormal and 0.0 is its correctly rounded value (see Bypass in the docstring).
        return 0.0
    beta_minus_1 = (1.0 - c) * g_sq / d
    return 1.0 / (beta_minus_1 + 1.0 + math.sqrt(beta_minus_1 * (beta_minus_1 + 2.0)))


def apply_tilt(x: np.ndarray, pole: float, *, zi: float = 0.0) -> tuple[np.ndarray, float]:
    """Apply the unity-DC one-pole tilt low-pass ``(1 - a)/(1 - a z^-1)`` (§8.2).

    .. code-block:: text

        y[n] = (1 - a) x[n] + a y[n-1]      with y[-1] = zi

    Unity DC gain is **structural**: ``H_tilt(1) = (1 - a)/(1 - a) = 1`` identically for
    every ``a``, so no normalization step exists to get wrong — and none is performed
    here. ``pole == 0.0`` is the exact identity bypass: the input is returned as an
    unmodified copy (§8.2).

    The filter is stateful and its state is the previous output sample, initialized to
    zero at render start and carried across coefficient updates and trajectory knots
    (§8.2, §4.3). The caller realizes the §3.3 block cadence by calling this function
    once per block with the block's pole and the carried state; the internal one-pole
    state rebuilt from ``zi`` is exactly ``a * y[n-1]`` — a single product, with no
    multiply-add ordering ambiguity — so chunked application with carried state is
    bit-identical to a single call over the same pole.

    Parameters
    ----------
    x : np.ndarray
        Input samples at the oversampled rate, one-dimensional; converted to float64.
    pole : float
        The pole ``a`` from :func:`tilt_pole`, in ``[0, 1)``. Anything else raises
        ``TypeError``: poles are produced by :func:`tilt_pole`, never free-hand.
    zi : float, optional
        The output sample immediately before ``x[0]``; zero (the default) is correct
        only at render start.

    Returns
    -------
    tuple[np.ndarray, float]
        ``(y, final_state)``: the filtered signal (same length as ``x``) and the last
        output sample, to pass as ``zi`` for the continuation. With empty input the
        state is returned unchanged.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 1:
        raise TypeError(f"x must be one-dimensional; got shape {x_arr.shape}")
    a = float(pole)
    if not (math.isfinite(a) and 0.0 <= a < 1.0):
        raise TypeError(f"pole must lie in [0, 1) as produced by tilt_pole; got {a!r}")
    state = float(zi)
    if x_arr.size == 0:
        return x_arr.copy(), state
    if a == 0.0:
        y = x_arr.copy()
        return y, float(y[-1])
    y, _ = lfilter(
        np.array([1.0 - a], dtype=np.float64),
        np.array([1.0, -a], dtype=np.float64),
        x_arr,
        zi=np.array([a * state], dtype=np.float64),
    )
    return y, float(y[-1])
