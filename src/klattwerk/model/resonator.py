"""Second-order resonator sections and the five-section formant cascade.

Implements ``specs/model-v1.md`` §14 for ``cascade-klatt-v1``: the normative Klatt
coefficient form, the equivalent pole form, section validity, the static filter kernel,
the per-sample and block time-varying paths of ADR-006, the frozen five-section cascade,
and the analytic diagnostic response used only by tests and reports.

Conventions used throughout
---------------------------
- The recursion is ``y[n] = a x[n] + b y[n-1] + c y[n-2]`` with the model-v1 §14.1 signs:
  ``b`` is a *positive* feedback coefficient and ``c`` a *negative* one, so the transfer
  function is ``H(z) = a / (1 - b z^-1 - c z^-2)``.
- Filter state is always the two-element pair ``[y[n-1], y[n-2]]`` — the two most recent
  *outputs*, newest first. Both filtering kernels accept and return this convention, so a
  caller can chain calls without knowing anything about the internal filter structure.
- All arithmetic is IEEE-754 binary64 (model-v1 §1.3). Transcendental evaluations round
  according to the host math library. Every guarantee below stated as "bit-exact" or
  "bit-identical" is a within-build guarantee: the module probes, once per process,
  whether the installed ``scipy.signal.lfilter`` build contracts its multiply-adds into
  fused operations, and matches that rounding profile in its own boundary state rebuilds
  and in the per-sample reference recursion. Different builds (fused vs. unfused) may
  differ from each other in the last place — model-v1 §1.3 scopes bit-exactness to the
  reference build for exactly this reason — but on any single build the contracts here
  hold exactly.
- Invalid model parameters raise :class:`klattwerk.model.errors.ModelError` with the
  specific :class:`klattwerk.model.errors.ModelErrorCode` documented on each function.
  Structural misuse of the API (wrong array rank, mismatched lengths, an unknown mode
  string) raises :class:`TypeError` instead: those are caller bugs, not model refusals.

A cascade magnitude peak is **not** a pole frequency (model-v1 §14.5). The formant
controls are pole parameters; overlapping resonances and the slopes imposed by
neighbouring sections move the observed spectral maxima away from the section pole
frequencies, and the -3 dB width of a peak in the full cascade is generally not the
section's nominal bandwidth. Correctness of this module is defined by the coefficient,
pole, and transfer-function contracts below — never by FFT peak positions.
"""

from __future__ import annotations

import cmath
import ctypes
import ctypes.util
import functools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import numpy as np
from scipy.signal import lfilter

from klattwerk.model.constants import N_ORAL_FORMANTS, TIME_VARYING_BLOCK_LEN
from klattwerk.model.errors import ModelError, ModelErrorCode

__all__ = [
    "ResonatorCoeffs",
    "cascade",
    "cascade_response",
    "coeffs_to_pole",
    "pole_to_frequency_bandwidth",
    "resonate_static",
    "resonate_varying",
    "resonator_coeffs",
    "validate_section",
]

#: The two evaluation cadences of ADR-006. ``"block"`` is the production fast path and
#: defines the golden hashes; ``"per_sample"`` is the permanent scalar reference.
_MODES: tuple[str, str] = ("block", "per_sample")


def _system_fma() -> Callable[[float, float, float], float]:
    """Return a fused multiply-add on every supported Python version.

    Python exposes :func:`math.fma` only from 3.13 onward. Python 3.11 and 3.12 use the
    platform C runtime's C99 ``fma`` so the DSP's one-rounding contract remains intact.
    """
    if hasattr(math, "fma"):
        # A typed name: the Python 3.11 and 3.12 stubs have no math.fma, so it is Any there.
        fma: Callable[[float, float, float], float] = math.fma
        return fma

    library_names: list[str | None] = [ctypes.util.find_library("m"), None]
    if hasattr(ctypes, "WinDLL"):
        library_names.append("ucrtbase")
    for library_name in library_names:
        try:
            library = ctypes.CDLL(library_name)
            function = library.fma
        except (AttributeError, OSError):
            continue
        function.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
        function.restype = ctypes.c_double

        def c_fma(
            x: float,
            y: float,
            z: float,
            _function: Callable[[float, float, float], float] = function,
        ) -> float:
            return float(_function(x, y, z))

        return c_fma
    raise RuntimeError("this platform does not expose the C99 fma function required by klattwerk")


_fma = _system_fma()


@dataclass(frozen=True)
class ResonatorCoeffs:
    """Coefficients of one second-order Klatt section (model-v1 §14.1).

    The recursion is ``y[n] = a x[n] + b y[n-1] + c y[n-2]``, i.e. the transfer function
    ``H(z) = a / (1 - b z^-1 - c z^-2)``. In model-v1 notation ``a = A``, ``b = B_c``
    (positive feedback), and ``c = C`` (negative). For a valid section ``a = 1 - b - c``
    exactly as evaluated, so the DC gain ``H(1) = a / (1 - b - c)`` is exactly 1 when
    numerator and denominator are computed with the same floating-point expression.

    Attributes
    ----------
    a : float
        Input gain ``A = 1 - B_c - C``; gives the fixed section unity DC gain.
    b : float
        First feedback coefficient ``B_c = 2 exp(-pi B T_s) cos(2 pi F T_s)``.
    c : float
        Second feedback coefficient ``C = -exp(-2 pi B T_s)``; always negative, and
        ``-c`` is the squared pole radius.
    """

    a: float
    b: float
    c: float


def _raw_coefficients(
    frequency_hz: float | np.ndarray,
    bandwidth_hz: float | np.ndarray,
    sample_rate_hz: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate the normative §14.1 coefficient formulas, elementwise, no validation.

    This is the single point where the coefficient formulas exist; every public path
    (scalar, per-sample, block, vectorized validation) evaluates exactly this code, so
    identical ``(F, B, fs)`` inputs always produce identical coefficient bits.
    """
    t_s = 1.0 / sample_rate_hz
    c = -np.exp(-2.0 * np.pi * bandwidth_hz * t_s)
    b = 2.0 * np.exp(-np.pi * bandwidth_hz * t_s) * np.cos(2.0 * np.pi * frequency_hz * t_s)
    a = 1.0 - b - c
    return a, b, c


def _validate_sections(
    frequency_hz: np.ndarray,
    bandwidth_hz: np.ndarray,
    sample_rate_hz: float,
) -> None:
    """Vectorized §14.4 validity checks over parallel parameter arrays of any shape.

    Check order is fixed: sample rate, then frequency, then bandwidth, then coefficient
    finiteness, then pole radius. When several defects coexist the first check in that
    order reports; ``flat_index`` in the error context locates the first offender in
    C-order over the flattened arrays.
    """
    if not (math.isfinite(sample_rate_hz) and sample_rate_hz > 0.0):
        raise ModelError(
            ModelErrorCode.UNSUPPORTED_SAMPLE_RATE,
            "sample rate must be a finite positive number of Hz",
            {"sample_rate_hz": sample_rate_hz},
        )
    freq = np.asarray(frequency_hz, dtype=np.float64)
    band = np.asarray(bandwidth_hz, dtype=np.float64)

    bad = ~np.isfinite(freq) | (freq <= 0.0) | (freq >= sample_rate_hz / 2.0)
    if bad.any():
        index = int(np.flatnonzero(bad.ravel())[0])
        raise ModelError(
            ModelErrorCode.INVALID_RESONATOR_FREQUENCY,
            "formant frequency must be finite and lie strictly inside (0, sample_rate/2)",
            {
                "frequency_hz": float(freq.ravel()[index]),
                "sample_rate_hz": sample_rate_hz,
                "flat_index": index,
            },
        )

    bad = ~np.isfinite(band) | (band <= 0.0)
    if bad.any():
        index = int(np.flatnonzero(bad.ravel())[0])
        raise ModelError(
            ModelErrorCode.INVALID_RESONATOR_BANDWIDTH,
            "formant bandwidth must be finite and strictly positive",
            {"bandwidth_hz": float(band.ravel()[index]), "flat_index": index},
        )

    a, b, c = _raw_coefficients(freq, band, sample_rate_hz)
    bad = ~(np.isfinite(a) & np.isfinite(b) & np.isfinite(c))
    if bad.any():
        index = int(np.flatnonzero(bad.ravel())[0])
        raise ModelError(
            ModelErrorCode.NONFINITE_COEFFICIENT,
            "resonator coefficients evaluated nonfinite for finite parameters",
            {
                "frequency_hz": float(freq.ravel()[index]),
                "bandwidth_hz": float(band.ravel()[index]),
                "sample_rate_hz": sample_rate_hz,
                "flat_index": index,
            },
        )

    # -c is the realized squared pole radius exp(-2 pi B / fs); it reaches 1.0 only when
    # B/fs is so small that exp rounds to 1, i.e. the *realized* filter sits on the unit
    # circle even though the requested bandwidth is positive.
    radius_sq = -np.asarray(c)
    bad = radius_sq >= 1.0
    if bad.any():
        index = int(np.flatnonzero(bad.ravel())[0])
        raise ModelError(
            ModelErrorCode.UNSTABLE_FILTER,
            "realized pole radius reached the unit circle; bandwidth is too small "
            "relative to the sample rate for a stable binary64 section",
            {
                "bandwidth_hz": float(band.ravel()[index]),
                "sample_rate_hz": sample_rate_hz,
                "pole_radius": float(np.sqrt(radius_sq.ravel()[index])),
                "flat_index": index,
            },
        )


def validate_section(frequency_hz: float, bandwidth_hz: float, sample_rate_hz: float) -> None:
    """Reject an invalid resonator section per model-v1 §14.4.

    Raises :class:`klattwerk.model.errors.ModelError` with the code shown; returns
    ``None`` when the section is valid. Checks run in this order:

    1. ``sample_rate_hz`` nonfinite or ``<= 0`` — ``UNSUPPORTED_SAMPLE_RATE``. Any
       finite positive rate is accepted here: membership in the model's released rate
       set is a schema-layer rule, not a kernel rule, and Gate-1 property tests sweep
       ``fs`` continuously.
    2. ``frequency_hz`` nonfinite, ``<= 0``, or ``>= sample_rate_hz / 2`` —
       ``INVALID_RESONATOR_FREQUENCY``.
    3. ``bandwidth_hz`` nonfinite or ``<= 0`` — ``INVALID_RESONATOR_BANDWIDTH``.
    4. Any §14.1 coefficient nonfinite — ``NONFINITE_COEFFICIENT``.
    5. Realized pole radius ``sqrt(-c) >= 1`` — ``UNSTABLE_FILTER``. Because
       ``-c = exp(-2 pi B / fs)``, this triggers only when ``B / fs`` is small enough
       (roughly ``B < 9e-18 * fs``) that the exponential rounds to exactly 1.0 in
       binary64; every ordinarily-sized positive bandwidth is stable by construction
       (model-v1 §14.2).

    Parameters
    ----------
    frequency_hz : float
        Requested pole frequency ``F`` in Hz.
    bandwidth_hz : float
        Requested pole bandwidth ``B`` in Hz.
    sample_rate_hz : float
        Rate the section will run at, in Hz.
    """
    _validate_sections(
        np.asarray(frequency_hz, dtype=np.float64),
        np.asarray(bandwidth_hz, dtype=np.float64),
        float(sample_rate_hz),
    )


def resonator_coeffs(
    frequency_hz: float, bandwidth_hz: float, sample_rate_hz: float
) -> ResonatorCoeffs:
    """Compute the normative §14.1 coefficients for one section.

    With ``T_s = 1 / sample_rate_hz`` the coefficients are, verbatim from model-v1
    §14.1 and evaluated in exactly this order:

    .. code-block:: text

        c = -exp(-2 pi B T_s)
        b =  2 exp(-pi B T_s) cos(2 pi F T_s)
        a =  1 - b - c

    ``a`` is the last expression exactly as written, so a fixed section has unity DC
    gain: ``H(1) = a / (1 - b - c)`` evaluates to exactly ``1.0`` when the denominator
    is computed as the same ``1 - b - c`` expression. The transcendentals round per the
    host math library (model-v1 §1.3); an independent transcription agrees to a few ulp
    (the ``mvp-analytic-v1`` requirement is absolute error ``<= 5e-14``).

    The section is validated first via :func:`validate_section`; invalid parameters
    raise :class:`klattwerk.model.errors.ModelError` and never return garbage
    coefficients.

    Parameters
    ----------
    frequency_hz : float
        Pole frequency ``F`` in Hz, ``0 < F < sample_rate_hz / 2``.
    bandwidth_hz : float
        Pole bandwidth ``B`` in Hz, ``B > 0``.
    sample_rate_hz : float
        Rate the section runs at, in Hz.

    Returns
    -------
    ResonatorCoeffs
        Frozen ``(a, b, c)`` triple for ``y[n] = a x[n] + b y[n-1] + c y[n-2]``.
    """
    validate_section(frequency_hz, bandwidth_hz, sample_rate_hz)
    a, b, c = _raw_coefficients(float(frequency_hz), float(bandwidth_hz), float(sample_rate_hz))
    return ResonatorCoeffs(a=float(a), b=float(b), c=float(c))


def coeffs_to_pole(coeffs: ResonatorCoeffs) -> complex:
    """Return the upper-half-plane pole of a section's denominator.

    The denominator ``1 - b z^-1 - c z^-2`` has roots ``z = (b ± sqrt(b² + 4c)) / 2``.
    For any valid section the discriminant ``b² + 4c = -4 r² sin²(theta)`` is strictly
    negative, and this function returns the principal (positive-imaginary) root

    .. code-block:: text

        pole = b/2 + j sqrt(-(b² + 4c)) / 2  =  r e^{+j theta}

    with ``r = exp(-pi B / fs)`` and ``theta = 2 pi F / fs`` (model-v1 §14.2). The other
    pole is its complex conjugate. Round-tripping through
    :func:`pole_to_frequency_bandwidth` recovers ``(F, B)`` to well below the
    ``mvp-analytic-v1`` threshold of 1e-7 Hz; measured worst case over
    ``fs in {44100, 48000}``, ``F`` spanning ``(0, fs/2)`` and ``B in [1, 5000]`` Hz is
    below 1e-8 Hz for frequency and below 1e-11 Hz for bandwidth.

    Degenerate coefficient triples that did not come from a valid section (discriminant
    ``>= 0``) return the larger real root with zero imaginary part rather than raising:
    this function describes coefficients, it does not police them.

    Parameters
    ----------
    coeffs : ResonatorCoeffs
        Section coefficients, normally from :func:`resonator_coeffs`.

    Returns
    -------
    complex
        The pole with nonnegative imaginary part.
    """
    discriminant = coeffs.b * coeffs.b + 4.0 * coeffs.c
    return (coeffs.b + cmath.sqrt(complex(discriminant, 0.0))) / 2.0


def pole_to_frequency_bandwidth(pole: complex, sample_rate_hz: float) -> tuple[float, float]:
    """Invert model-v1 §14.2: map a pole back to ``(frequency_hz, bandwidth_hz)``.

    For ``pole = r e^{j theta}``:

    .. code-block:: text

        frequency_hz = theta * fs / (2 pi)        theta = atan2(Im, Re), principal value
        bandwidth_hz = -ln(r) * fs / pi           r = |pole|

    Pass the upper-half-plane pole (the one :func:`coeffs_to_pole` returns); the
    lower-half-plane conjugate yields the negated frequency, by the principal-value
    convention. A pole at the origin maps to ``bandwidth_hz = inf``. The
    ``(F, B) -> coeffs -> pole -> (F, B)`` round trip is the project's primary exact
    check on formant frequency; see :func:`coeffs_to_pole` for the measured margins
    against the 1e-7 Hz threshold.

    Parameters
    ----------
    pole : complex
        Pole location in the z-plane.
    sample_rate_hz : float
        Rate the section runs at, in Hz.

    Returns
    -------
    tuple[float, float]
        ``(frequency_hz, bandwidth_hz)``.
    """
    radius = abs(pole)
    theta = math.atan2(pole.imag, pole.real)
    frequency_hz = theta * sample_rate_hz / (2.0 * math.pi)
    if radius == 0.0:
        return frequency_hz, math.inf
    bandwidth_hz = -math.log(radius) * sample_rate_hz / math.pi
    return frequency_hz, bandwidth_hz


@functools.cache
def _lfilter_fuses_multiply_add() -> bool:
    """Probe, once per process, the multiply-add rounding profile of ``lfilter``.

    ``scipy.signal.lfilter`` runs its transposed-direct-form-II update in compiled
    code, and whether the compiler contracted the loop's multiply-adds into fused
    operations (one rounding per product-sum instead of two) is a property of the
    installed scipy build, not of this model. macOS arm64 wheels are observed fused;
    classic x86-64 builds are not. The two streams differ in the last place, so the
    pure-Python reference recursion and the boundary state rebuilds must follow
    whichever profile the build uses — that is what keeps this module's bit-exactness
    contracts (chunk-with-carried-state equals one call; per-sample equals block on
    constant parameters) true on every platform.

    Returns
    -------
    bool
        ``True`` when the build fuses multiply-adds.

    Raises
    ------
    RuntimeError
        If the build matches neither the fused nor the plain profile over the probe
        signal: no rebuild formula could then reproduce the filter stream exactly, and
        the bit-exactness contracts would fail silently instead of loudly.
    """
    a0, b, c = 0.011, 1.93, -0.941
    x = np.sin(np.arange(512.0))
    y_plain = np.empty_like(x)
    y_fused = np.empty_like(x)
    y1p = y2p = y1f = y2f = 0.0
    for n in range(x.size):
        x_n = float(x[n])
        y_plain[n] = y_p = c * y2p + b * y1p + a0 * x_n
        y2p, y1p = y1p, y_p
        y_fused[n] = y_f = _fma(a0, x_n, _fma(b, y1f, c * y2f))
        y2f, y1f = y1f, y_f
    y_lf, _ = lfilter(np.array([a0]), np.array([1.0, -b, -c]), x, zi=np.zeros(2, dtype=np.float64))
    if np.array_equal(y_lf, y_plain):
        return False
    if np.array_equal(y_lf, y_fused):
        return True
    raise RuntimeError(
        "scipy.signal.lfilter on this build matches neither the fused nor the plain "
        "multiply-add rounding profile; the resonator kernel cannot guarantee its "
        "bit-exact state-carry contracts with this scipy build"
    )


def _as_state(zi: np.ndarray | None) -> np.ndarray:
    """Copy and check a public ``[y[n-1], y[n-2]]`` state pair; zeros when ``None``."""
    if zi is None:
        return np.zeros(2, dtype=np.float64)
    state = np.array(zi, dtype=np.float64)
    if state.shape != (2,):
        raise TypeError(f"zi must be a two-element state [y[n-1], y[n-2]]; got shape {state.shape}")
    return state


def _lfilter_zi(b: float, c: float, state: np.ndarray) -> np.ndarray:
    """Build scipy's transposed-direct-form-II initial state from output history.

    For the all-pole-plus-gain section ``H(z) = a / (1 - b z^-1 - c z^-2)`` the TDF-II
    internal state that continues the §14.1 recursion from history ``[y[n-1], y[n-2]]``
    is ``[b y[n-1] + c y[n-2], c y[n-1]]``, with the first element's multiply-add
    rounded exactly the way the installed scipy build rounds it (see
    :func:`_lfilter_fuses_multiply_add`). Rebuilding state at a boundary is therefore
    bit-identical to having filtered straight through without one.
    """
    y1 = float(state[0])
    y2 = float(state[1])
    z0 = _fma(b, y1, c * y2) if _lfilter_fuses_multiply_add() else c * y2 + b * y1
    return np.array([z0, c * y1], dtype=np.float64)


def _final_state(y: np.ndarray, state: np.ndarray) -> np.ndarray:
    """Public final state after emitting ``y``, given the state before it."""
    if y.size == 0:
        return state.copy()
    if y.size == 1:
        return np.array([y[-1], state[0]], dtype=np.float64)
    return np.array([y[-1], y[-2]], dtype=np.float64)


def resonate_static(
    x: np.ndarray,
    coeffs: ResonatorCoeffs,
    *,
    zi: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter ``x`` through one fixed section, carrying explicit state.

    Runs the §14.1 recursion ``y[n] = a x[n] + b y[n-1] + c y[n-2]`` via
    ``scipy.signal.lfilter``'s transposed direct form II with an explicit initial state
    derived from ``zi``, in f64 throughout.

    State contract (assertion-worthy, and load-bearing for chunked rendering): for any
    input ``x``, any valid coefficients, and any partition of ``x`` into consecutive
    chunks, filtering the chunks in order while passing each call's returned final state
    as the next call's ``zi`` produces output **bit-identical** to filtering ``x`` in a
    single call. This holds because the public state is the output history
    ``[y[n-1], y[n-2]]`` and the internal TDF-II state rebuilt from it reproduces,
    bit for bit, the state the uninterrupted filter would have carried — including the
    installed scipy build's own multiply-add rounding profile (see
    :func:`_lfilter_fuses_multiply_add`); it is not merely close.

    No validation is performed here: ``coeffs`` are trusted to come from
    :func:`resonator_coeffs` (which validates), and nonfinite input propagates to the
    output for the caller (:func:`cascade`) to detect.

    Parameters
    ----------
    x : np.ndarray
        Input samples, one-dimensional; converted to float64.
    coeffs : ResonatorCoeffs
        Fixed section coefficients.
    zi : np.ndarray or None, optional
        Two-element prior output history ``[y[n-1], y[n-2]]``. ``None`` means zero
        initial state (model-v1 §14.3: sections start at zero at render start). The
        array passed in is never mutated.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(y, final_state)``: the filtered signal (same length as ``x``) and the state
        ``[y[n-1], y[n-2]]`` to pass as ``zi`` for the continuation. With empty input
        the state is returned unchanged.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 1:
        raise TypeError(f"x must be one-dimensional; got shape {x_arr.shape}")
    state = _as_state(zi)
    if x_arr.size == 0:
        return x_arr.copy(), state.copy()
    y, _ = lfilter(
        np.array([coeffs.a], dtype=np.float64),
        np.array([1.0, -coeffs.b, -coeffs.c], dtype=np.float64),
        x_arr,
        zi=_lfilter_zi(coeffs.b, coeffs.c, state),
    )
    return y, _final_state(y, state)


def _resonate_per_sample(
    x: np.ndarray,
    frequency_hz: np.ndarray,
    bandwidth_hz: np.ndarray,
    sample_rate_hz: float,
    state: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Scalar reference path: recompute coefficients at every sample (ADR-006).

    This is permanently the correctness baseline. It applies the normative recursion
    directly, with the coefficients of sample ``n`` applied to the carried output
    history — a parameter change never touches state (model-v1 §4.3, §14.3).

    The multiply-add rounding is deliberate and load-bearing: the recursion is
    evaluated in the exact rounding sequence of the transposed-direct-form-II update
    inside the installed ``lfilter`` build (fused or plain, see
    :func:`_lfilter_fuses_multiply_add`), which makes this path agree bit-exactly with
    the block path whenever the parameter arrays are constant (ADR-006's static
    bit-identity requirement).
    """
    y = np.empty_like(x)
    y1 = float(state[0])
    y2 = float(state[1])
    fused = _lfilter_fuses_multiply_add()
    for n in range(x.size):
        a, b, c = cast(
            "tuple[float, float, float]",
            _raw_coefficients(frequency_hz[n], bandwidth_hz[n], sample_rate_hz),
        )
        if fused:
            y_n = _fma(a, float(x[n]), _fma(b, y1, c * y2))
        else:
            y_n = float(c * y2 + b * y1 + a * x[n])
        y[n] = y_n
        y2 = y1
        y1 = y_n
    return y, np.array([y1, y2], dtype=np.float64)


def _resonate_block(
    x: np.ndarray,
    frequency_hz: np.ndarray,
    bandwidth_hz: np.ndarray,
    sample_rate_hz: float,
    state: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Block fast path: coefficients held per block, state carried (ADR-006).

    Coefficients are evaluated once per block from the parameter values at the block's
    MIDPOINT sample, and the output history is carried across every block boundary — the
    internal filter state is rebuilt from it with the new coefficients, never reset.

    The midpoint is what makes the approximation unbiased. Evaluating at the block's
    leading edge holds every parameter at a value it had up to a full block ago, so the
    whole trajectory is delayed by half a block; that systematic lag, not the staircase,
    dominates the difference from the per-sample reference. Measured at the dynamic-safe
    slope caps, leading-edge evaluation gives -62.0 dB relative RMS and midpoint gives
    -82.6 dB from the identical block schedule.
    """
    y = np.empty_like(x)
    y1 = float(state[0])
    y2 = float(state[1])
    fused = _lfilter_fuses_multiply_add()
    for start in range(0, x.size, TIME_VARYING_BLOCK_LEN):
        stop = min(start + TIME_VARYING_BLOCK_LEN, x.size)
        mid = start + (stop - start) // 2
        a, b, c = cast(
            "tuple[float, float, float]",
            _raw_coefficients(frequency_hz[mid], bandwidth_hz[mid], sample_rate_hz),
        )
        for n in range(start, stop):
            if fused:
                y_n = _fma(a, float(x[n]), _fma(b, y1, c * y2))
            else:
                y_n = float(c * y2 + b * y1 + a * x[n])
            y[n] = y_n
            y2 = y1
            y1 = y_n
    return y, np.array([y1, y2], dtype=np.float64)


def resonate_varying(
    x: np.ndarray,
    frequency_hz: np.ndarray,
    bandwidth_hz: np.ndarray,
    sample_rate_hz: float,
    *,
    mode: str = "block",
    zi: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter ``x`` through one section with per-sample frequency and bandwidth.

    ``frequency_hz`` and ``bandwidth_hz`` are PER-SAMPLE arrays: element ``n`` is the
    resolved trajectory value at sample ``n`` of ``x``. Every element of both arrays is
    validated up front exactly as :func:`validate_section` would (same codes, same
    order), because §14.4 rejects invalid values at any resolved time — including
    mid-block instants the block path never converts to coefficients.

    Modes (ADR-006)
    ---------------
    ``mode="per_sample"``
        The scalar reference: coefficients are recomputed at every sample from the
        normative formulas and the §14.1 recursion is applied directly. Permanently the
        correctness baseline; written for clarity, not speed.
    ``mode="block"``
        The production fast path: the input is split into consecutive
        ``TIME_VARYING_BLOCK_LEN``-sample blocks anchored at element 0 of the arrays
        passed in; coefficients are evaluated once per block from the values at the
        block's MIDPOINT sample and held for the block.

    In both modes the filter state is continuous across blocks, coefficient changes,
    and trajectory knots: a parameter change updates coefficients only and never resets
    the carried output history. (A state reset at a parameter change is the named click
    defect of model-v1 §4.3.) For **constant** parameter arrays the two modes and
    :func:`resonate_static` produce bit-identical output — the ADR-006 static
    bit-identity requirement, guaranteed by matching the installed build's exact
    multiply-add rounding profile, not by tolerance.

    Chunking: in ``per_sample`` mode, splitting the arrays at any boundary and chaining
    the returned state reproduces the unsplit output bit-exactly. In ``block`` mode the
    same holds when every split lies on a multiple of ``TIME_VARYING_BLOCK_LEN``;
    splitting elsewhere re-anchors the block grid and is a different (nonconforming)
    coefficient schedule. The model's global grid ``t = 16 j / fs`` (model-v1 §3.3) is
    realized by passing arrays that start on it.

    Parameters
    ----------
    x : np.ndarray
        Input samples, one-dimensional; converted to float64.
    frequency_hz : np.ndarray
        Per-sample pole frequency in Hz, same length as ``x`` (a scalar or 0-d array is
        broadcast).
    bandwidth_hz : np.ndarray
        Per-sample pole bandwidth in Hz, same length as ``x`` (scalar broadcast as
        above).
    sample_rate_hz : float
        Rate the section runs at, in Hz.
    mode : str, optional
        ``"block"`` (default) or ``"per_sample"``; anything else raises ``TypeError``.
    zi : np.ndarray or None, optional
        Two-element prior output history ``[y[n-1], y[n-2]]``; ``None`` means zero
        initial state. Never mutated.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(y, final_state)`` exactly as in :func:`resonate_static`.
    """
    if mode not in _MODES:
        raise TypeError(f"mode must be one of {_MODES}; got {mode!r}")
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 1:
        raise TypeError(f"x must be one-dimensional; got shape {x_arr.shape}")
    freq = np.asarray(frequency_hz, dtype=np.float64)
    band = np.asarray(bandwidth_hz, dtype=np.float64)
    if freq.ndim == 0:
        freq = np.broadcast_to(freq, x_arr.shape)
    if band.ndim == 0:
        band = np.broadcast_to(band, x_arr.shape)
    if freq.shape != x_arr.shape or band.shape != x_arr.shape:
        raise TypeError(
            "frequency_hz and bandwidth_hz must be per-sample arrays matching x; got "
            f"x {x_arr.shape}, frequency {freq.shape}, bandwidth {band.shape}"
        )
    _validate_sections(freq, band, float(sample_rate_hz))
    state = _as_state(zi)
    if x_arr.size == 0:
        return x_arr.copy(), state.copy()
    if mode == "per_sample":
        return _resonate_per_sample(x_arr, freq, band, float(sample_rate_hz), state)
    return _resonate_block(x_arr, freq, band, float(sample_rate_hz), state)


def _cascade_shapes(
    freq: np.ndarray, band: np.ndarray, n_samples: int
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Normalize cascade parameter shapes; returns ``(freq, band, time_varying)``."""
    if freq.ndim not in (1, 2) or band.ndim not in (1, 2):
        raise TypeError(
            f"formants and bandwidths must be (5,) or (n_samples, 5) arrays; got "
            f"shapes {freq.shape} and {band.shape}"
        )
    n_sections = freq.shape[-1]
    if n_sections != N_ORAL_FORMANTS or band.shape[-1] != N_ORAL_FORMANTS:
        raise ModelError(
            ModelErrorCode.FORMANT_ORDERING_VIOLATION,
            f"cascade-klatt-v1 defines exactly {N_ORAL_FORMANTS} formant sections in "
            "strictly ascending order; a different section count violates the frozen "
            "cascade topology",
            {"formant_sections": int(n_sections), "bandwidth_sections": int(band.shape[-1])},
        )
    varying = freq.ndim == 2 or band.ndim == 2
    if varying:
        target = (n_samples, N_ORAL_FORMANTS)
        for name, arr in (("formants_hz", freq), ("bandwidths_hz", band)):
            if arr.ndim == 2 and arr.shape != target:
                raise TypeError(
                    f"time-varying {name} must have shape {target} to match x; got {arr.shape}"
                )
        freq = np.broadcast_to(freq, target)
        band = np.broadcast_to(band, target)
    return freq, band, varying


def cascade(
    x: np.ndarray,
    formants_hz: np.ndarray,
    bandwidths_hz: np.ndarray,
    sample_rate_hz: float,
    *,
    mode: str = "block",
) -> np.ndarray:
    """Apply the frozen five-section formant cascade (model-v1 §14.3).

    The five sections are applied in ascending formant order — section 1 = F1 through
    section 5 = F5, column order of the input arrays — each starting from zero state
    (render start, §14.3). Because the cascade is linear,
    ``cascade(x1 + x2) == cascade(x1) + cascade(x2)`` to floating-point tolerance for
    any shared parameter schedule; that superposition identity is a required test of
    the model (model-v1 §2.3).

    Parameter shapes
    ----------------
    ``formants_hz`` and ``bandwidths_hz`` may each independently be:

    - ``(5,)`` — a static pattern, or
    - ``(n_samples, 5)`` — per-sample time-varying values, rows aligned with ``x``.

    If either is time-varying the cascade runs time-varying with the other broadcast.
    When both are static the result is identical for both modes (ADR-006 static
    bit-identity), and the implementation uses the single-call static kernel.

    Validation, before any filtering
    --------------------------------
    - every section at every resolved time passes :func:`validate_section` (same codes:
      ``INVALID_RESONATOR_FREQUENCY``, ``INVALID_RESONATOR_BANDWIDTH``,
      ``NONFINITE_COEFFICIENT``, ``UNSTABLE_FILTER``);
    - formants are strictly ascending — ``F1 < F2 < F3 < F4 < F5`` — at every resolved
      row, else ``FORMANT_ORDERING_VIOLATION`` (model-v1 §4.4);
    - a section count other than five is ``FORMANT_ORDERING_VIOLATION`` (the frozen
      topology is five ascending sections).

    After each section the output is scanned and any nonfinite sample raises
    ``NONFINITE_SAMPLE`` immediately (model-v1 §14.4) — including nonfiniteness merely
    propagated from a nonfinite input sample. No file, no partial result.

    Parameters
    ----------
    x : np.ndarray
        Input samples at the final rate, one-dimensional; converted to float64.
    formants_hz : np.ndarray
        Formant frequencies in Hz, shape ``(5,)`` or ``(n_samples, 5)``.
    bandwidths_hz : np.ndarray
        Formant bandwidths in Hz, shape ``(5,)`` or ``(n_samples, 5)``.
    sample_rate_hz : float
        Final sample rate in Hz.
    mode : str, optional
        Evaluation cadence for the time-varying case, ``"block"`` (default) or
        ``"per_sample"``; see :func:`resonate_varying`.

    Returns
    -------
    np.ndarray
        The filtered signal, same length as ``x``.
    """
    if mode not in _MODES:
        raise TypeError(f"mode must be one of {_MODES}; got {mode!r}")
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 1:
        raise TypeError(f"x must be one-dimensional; got shape {x_arr.shape}")
    freq = np.asarray(formants_hz, dtype=np.float64)
    band = np.asarray(bandwidths_hz, dtype=np.float64)
    freq, band, varying = _cascade_shapes(freq, band, x_arr.size)
    _validate_sections(freq, band, float(sample_rate_hz))
    if not np.all(np.diff(freq, axis=-1) > 0.0):
        bad_row = np.flatnonzero(~np.all(np.diff(freq, axis=-1) > 0.0, axis=-1).ravel())[0]
        raise ModelError(
            ModelErrorCode.FORMANT_ORDERING_VIOLATION,
            "formants must be strictly ascending (F1 < F2 < F3 < F4 < F5) at every resolved time",
            {"row": int(bad_row)},
        )

    y = x_arr
    for section in range(N_ORAL_FORMANTS):
        if varying:
            y, _ = resonate_varying(
                y, freq[:, section], band[:, section], sample_rate_hz, mode=mode
            )
        else:
            coeffs = resonator_coeffs(
                float(freq[section]), float(band[section]), float(sample_rate_hz)
            )
            y, _ = resonate_static(y, coeffs)
        finite = np.isfinite(y)
        if not finite.all():
            raise ModelError(
                ModelErrorCode.NONFINITE_SAMPLE,
                "nonfinite sample detected in cascade output",
                {
                    "section": section,
                    "first_bad_index": int(np.flatnonzero(~finite)[0]),
                },
            )
    return y


def cascade_response(
    formants_hz: np.ndarray,
    bandwidths_hz: np.ndarray,
    sample_rate_hz: float,
    frequencies_hz: np.ndarray,
) -> np.ndarray:
    """Analytic complex frequency response of the section product, for diagnostics.

    Evaluates, from the §14.1 coefficients of each static section,

    .. code-block:: text

        H(f) = prod_i  a_i / (1 - b_i z^-1 - c_i z^-2),      z = exp(j 2 pi f / fs)

    This function **describes the filter**: it is the exact transfer function implied
    by the coefficients, suitable for comparing an implementation against analytic
    expectations (the ``mvp-analytic-v1`` transfer-response threshold is max absolute
    error 1e-10 on normalized cases). It is used by tests and reports only — it is not
    on the render path and filters no audio.

    Interpretation warning (model-v1 §14.5): a magnitude peak of this product is NOT
    the pole frequency of any section. Overlapping resonances and the skirts of
    neighbouring sections shift every observed maximum, and the -3 dB width of a peak
    is not the section's nominal bandwidth. The formant controls are pole parameters;
    treating the product's FFT-visible peaks as the poles is a named failure mode of
    the specification. Recover pole parameters with :func:`coeffs_to_pole` /
    :func:`pole_to_frequency_bandwidth`, never from this response's maxima.

    Parameters
    ----------
    formants_hz : np.ndarray
        Static section frequencies in Hz, one-dimensional with at least one element.
        Five ascending sections describe the render cascade, but any section count is
        accepted so single sections can be diagnosed in isolation; the product is
        order-independent, so ordering is not enforced here.
    bandwidths_hz : np.ndarray
        Static section bandwidths in Hz, same shape as ``formants_hz``.
    sample_rate_hz : float
        Rate the described filter runs at, in Hz.
    frequencies_hz : np.ndarray
        Evaluation frequencies in Hz, any shape; finite real values. The response is
        ``fs``-periodic in ``f`` and conjugate-symmetric about 0.

    Returns
    -------
    np.ndarray
        Complex128 response ``H(f)``, same shape as ``frequencies_hz``.
    """
    freq = np.asarray(formants_hz, dtype=np.float64)
    band = np.asarray(bandwidths_hz, dtype=np.float64)
    if freq.ndim != 1 or band.shape != freq.shape or freq.size == 0:
        raise TypeError(
            "formants_hz and bandwidths_hz must be equal-length one-dimensional arrays "
            f"with at least one section; got shapes {freq.shape} and {band.shape}"
        )
    _validate_sections(freq, band, float(sample_rate_hz))
    f_eval = np.asarray(frequencies_hz, dtype=np.float64)
    z_inv = np.exp(-2j * np.pi * f_eval / sample_rate_hz)
    response: np.ndarray = np.ones_like(z_inv)
    for section in range(freq.size):
        a, b, c = _raw_coefficients(
            float(freq[section]), float(band[section]), float(sample_rate_hz)
        )
        response = response * (a / (1.0 - b * z_inv - c * (z_inv * z_inv)))
    return response
