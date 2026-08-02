"""Cascade formant resonators and the radiation characteristic.

Implements the filter half of the Klatt cascade synthesizer (Klatt 1980,
JASA): second-order digital resonators applied in series with frame-varying
coefficients and carried filter state, plus the first-difference radiation
characteristic approximating the lip/free-field transfer.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter, lfiltic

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
    parameters reproduce a single continuous :func:`scipy.signal.lfilter`
    run exactly, and time-varying parameters update at frame boundaries
    without state resets.  The final partial block is processed as-is.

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

    out = np.empty(n, dtype=np.float64)
    # Physical resonator state: [y[n-1], y[n-2]] per resonator.  Rebuilding
    # zi from past outputs via lfiltic continues the Klatt difference
    # equation across coefficient changes (the numerator is order zero, so
    # past outputs fully determine the state).
    y_hist = np.zeros((n_res, 2), dtype=np.float64)
    for i in range(n_blocks):
        lo = i * hop
        hi = min(lo + hop, n)
        seg = x[lo:hi]
        for k in range(n_res):
            b_num = np.array([coef_a[i, k]])
            a_den = np.array([1.0, -coef_b[i, k], -coef_c[i, k]])
            zi = lfiltic(b_num, a_den, y_hist[k])
            seg, _ = lfilter(b_num, a_den, seg, zi=zi)
            if seg.shape[0] >= 2:
                y_hist[k, 0] = seg[-1]
                y_hist[k, 1] = seg[-2]
            else:  # length-1 final block: shift history by one sample
                y_hist[k, 1] = y_hist[k, 0]
                y_hist[k, 0] = seg[-1]
        out[lo:hi] = seg
    return out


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
