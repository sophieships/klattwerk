"""Cascade formant resonators and the radiation characteristic.

Implements the filter half of the Klatt cascade synthesizer (Klatt 1980,
JASA): second-order digital resonators applied in series with frame-varying
coefficients and carried filter state, plus the first-difference radiation
characteristic approximating the lip/free-field transfer.
"""

from __future__ import annotations

import numpy as np

from klattwerk.params import SynthConfig


def resonator_coeffs(f: float, bw: float, sample_rate: int) -> tuple[float, float, float]:
    """Coefficients of a Klatt second-order digital resonator.

    The resonator realizes the difference equation
    ``y[n] = A*x[n] + B*y[n-1] + C*y[n-2]`` with unity gain at DC.

    Parameters
    ----------
    f : float
        Resonance (centre) frequency in Hz.
    bw : float
        -3 dB bandwidth in Hz.
    sample_rate : int
        Sampling rate in Hz.

    Returns
    -------
    tuple of float
        ``(A, B, C)`` following Klatt (1980), with ``T = 1/sample_rate``:
        ``C = -exp(-2*pi*bw*T)``, ``B = 2*exp(-pi*bw*T)*cos(2*pi*f*T)``,
        and ``A = 1 - B - C``.
    """
    t = 1.0 / float(sample_rate)
    c = -np.exp(-2.0 * np.pi * bw * t)
    b = 2.0 * np.exp(-np.pi * bw * t) * np.cos(2.0 * np.pi * f * t)
    a = 1.0 - b - c
    return float(a), float(b), float(c)


def apply_cascade(
    x: np.ndarray,
    formants: np.ndarray,
    bandwidths: np.ndarray,
    config: SynthConfig,
) -> np.ndarray:
    """Filter a signal through cascaded (series) Klatt formant resonators.

    The signal is processed in frame blocks of ``config.hop`` samples.  For
    each block the resonator coefficients are taken from the corresponding
    frame row (clamped to the last row when the signal outruns the parameter
    arrays) and each resonator continues from its carried state, so constant
    parameters reproduce a single continuous filter run exactly, and
    time-varying parameters update at frame boundaries without state resets.
    The final partial block is processed as-is.

    Parameters
    ----------
    x : np.ndarray
        Input signal, one-dimensional, any length.
    formants : np.ndarray
        Frame-rate formant frequencies in Hz, shape ``(n_frames, n_res)``;
        for klattwerk ``n_res`` is 5 (F1..F5).  Column order is cascade
        order: the resonators are applied in series, F1 through F5.
    bandwidths : np.ndarray
        Frame-rate -3 dB bandwidths in Hz, same shape as ``formants``.
    config : SynthConfig
        Provides ``sample_rate`` and ``hop`` (frame length in samples).

    Returns
    -------
    np.ndarray
        Filtered signal, float64, same length as ``x``.

    Raises
    ------
    ValueError
        If ``x`` is not one-dimensional, if ``formants`` and ``bandwidths``
        differ in shape, or if no parameter frames are provided.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"x must be one-dimensional, got shape {x.shape}")
    formants = np.atleast_2d(np.asarray(formants, dtype=np.float64))
    bandwidths = np.atleast_2d(np.asarray(bandwidths, dtype=np.float64))
    if formants.shape != bandwidths.shape:
        raise ValueError(
            f"formants {formants.shape} and bandwidths {bandwidths.shape} must match"
        )
    n_frames, n_res = formants.shape
    if n_frames == 0:
        raise ValueError("need at least one frame of formant parameters")
    n = x.shape[0]
    if n == 0:
        return x.copy()

    hop = config.hop
    n_blocks = -(-n // hop)  # ceil(n / hop)
    frame_idx = np.minimum(np.arange(n_blocks), n_frames - 1)

    # Vectorized per-block coefficients, shape (n_blocks, n_res).
    t = 1.0 / float(config.sample_rate)
    fr = formants[frame_idx]
    bw = bandwidths[frame_idx]
    coef_c = -np.exp(-2.0 * np.pi * bw * t)
    coef_b = 2.0 * np.exp(-np.pi * bw * t) * np.cos(2.0 * np.pi * fr * t)
    coef_a = 1.0 - coef_b - coef_c

    # The cascade is linear and each resonator's state depends only on its own
    # past outputs, so filtering the whole signal one resonator at a time equals
    # interleaving resonators block by block.
    for k in range(n_res):
        x = all_pole(x, coef_a[:, k], coef_b[:, k], coef_c[:, k], hop)
    return x


def all_pole(
    x: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    hop: int,
) -> np.ndarray:
    """Run ``y[n] = a*x[n] + b*y[n-1] + c*y[n-2]`` with block-varying coefficients.

    Block ``i`` covers samples ``[i*hop, (i+1)*hop)`` and uses coefficient row
    ``min(i, len(a) - 1)``; the output history carries across block boundaries,
    so constant coefficients reproduce one continuous filter run. A one-pole
    low-pass is the case ``c = 0``. The sum is evaluated as
    ``(c*y[n-2] + b*y[n-1]) + a*x[n]`` in binary64 without fused multiply-add,
    the operation order of ``scipy.signal.lfilter`` for an order-zero
    numerator; a SciPy build that contracts to FMA differs in the last bits.

    Parameters
    ----------
    x : np.ndarray
        Input signal, one-dimensional.
    a, b, c : np.ndarray
        Per-block coefficients, equal non-zero lengths.
    hop : int
        Block length in samples (positive).

    Returns
    -------
    np.ndarray
        Filtered signal, float64, same length as ``x``.
    """
    xs = np.asarray(x, dtype=np.float64).tolist()
    a_rows = np.atleast_1d(np.asarray(a, dtype=np.float64)).tolist()
    b_rows = np.atleast_1d(np.asarray(b, dtype=np.float64)).tolist()
    c_rows = np.atleast_1d(np.asarray(c, dtype=np.float64)).tolist()
    n = len(xs)
    last = len(a_rows) - 1
    out = [0.0] * n
    y1 = y2 = 0.0
    for lo in range(0, n, hop):
        i = min(lo // hop, last)
        ai, bi, ci = a_rows[i], b_rows[i], c_rows[i]
        for k in range(lo, min(lo + hop, n)):
            y0 = ci * y2 + bi * y1 + ai * xs[k]
            out[k] = y0
            y2 = y1
            y1 = y0
    return np.array(out, dtype=np.float64)


def radiation(x: np.ndarray) -> np.ndarray:
    """First-difference radiation characteristic.

    Approximates radiation at the lips as ``y[n] = x[n] - x[n-1]`` with
    ``x[-1] = 0``: a zero at DC and roughly +6 dB/octave high-frequency
    emphasis (``|H(f)| = 2*sin(pi*f/sr)``).

    Parameters
    ----------
    x : np.ndarray
        Input signal, any length.

    Returns
    -------
    np.ndarray
        Differenced signal, float64, same length as ``x``.
    """
    x = np.asarray(x, dtype=np.float64)
    return np.diff(x, prepend=0.0)
