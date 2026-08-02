"""Independent acoustic analysis: the referee for analysis-by-synthesis tests.

Measures F0, formant frequencies, spectral balance (alpha ratio), and
harmonics-to-noise ratio directly from audio. By design this module imports
nothing from the synthesis side (``source``, ``filters``, ``synth``,
``presets``): a bug shared between synthesis and analysis could otherwise
validate itself. Only numpy/scipy are used.

All functions accept a 1-D float array ``x`` with sample rate ``sr`` and
degrade gracefully on silence, DC, and very short input, returning NaN
rather than raising.

Algorithm summary
-----------------
- Pitch (``measure_f0``, ``hnr``): frame-wise normalized cross-correlation
  (NCCF) over lags for [fmin, fmax], with a small Boersma-style octave cost
  to avoid pitch halving and parabolic interpolation of the peak. Frames of
  ``3 / fmin`` seconds, 10 ms hop. A frame is voiced when its interpolated
  peak exceeds :data:`VOICING_THRESHOLD`.
- Formants (``measure_formants``): resample to ~10 kHz, pre-emphasize,
  Hamming-window 25 ms mid-signal frames, autocorrelation-method LPC
  (Levinson-Durbin, order ``2 + fs/1000``), polynomial roots mapped to
  frequency/bandwidth candidates, median per formant slot across frames.
- Spectral balance (``alpha_ratio``): Welch power spectrum band energies,
  dB(1-5 kHz) minus dB(50 Hz-1 kHz).
"""

from __future__ import annotations

import math

import numpy as np
import scipy.fft
import scipy.signal

__all__ = ["alpha_ratio", "hnr", "measure_f0", "measure_formants"]

VOICING_THRESHOLD = 0.5
"""Minimum interpolated NCCF peak for a frame to count as voiced."""

OCTAVE_COST = 0.01
"""Per-octave lag penalty discouraging pitch-halving on strongly periodic frames."""

MAX_FORMANT_BW = 350.0
"""Formant candidates with an LPC-pole bandwidth above this (Hz) are rejected.

Empirically, "filler" LPC poles that model spectral valleys between true
formants come in around 390-440 Hz bandwidth on sparse-harmonic (high-F0)
signals, while true in-band formants stay below ~250 Hz after window
broadening; 350 Hz splits the two populations.
"""

MIN_FORMANT_HZ = 90.0
"""Formant candidates below this frequency (Hz) are rejected."""

_LPC_TARGET_SR = 10000
_PREEMPHASIS_HZ = 50.0


def _as_signal(x: np.ndarray) -> np.ndarray:
    """Return ``x`` as a contiguous 1-D float64 array with DC removed."""
    x = np.ascontiguousarray(np.asarray(x, dtype=np.float64).ravel())
    if x.size:
        x = x - np.mean(x)
    return x


def _frames_of(x: np.ndarray, frame_len: int, hop: int) -> np.ndarray:
    """Frame ``x`` into overlapping windows of ``frame_len`` every ``hop`` samples."""
    return np.lib.stride_tricks.sliding_window_view(x, frame_len)[::hop]


def _pitch_frames(
    x: np.ndarray, sr: int, fmin: float, fmax: float
) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame F0 and normalized autocorrelation peak for voiced frames.

    Frames are mean-removed and correlated against themselves with the
    normalized cross-correlation function
    ``r(tau) = sum(x[n] x[n+tau]) / sqrt(e_head(tau) * e_tail(tau))``,
    which stays near 1 at the true period independent of frame length.
    The winning lag maximizes ``r`` minus a small octave cost and is
    refined by parabolic interpolation.

    Parameters
    ----------
    x : np.ndarray
        Mono signal.
    sr : int
        Sample rate in Hz.
    fmin, fmax : float
        Pitch search range in Hz.

    Returns
    -------
    f0 : np.ndarray
        Interpolated F0 in Hz for each voiced frame (possibly empty).
    r : np.ndarray
        Interpolated NCCF peak in [0, 1) for each voiced frame.
    """
    empty = np.empty(0)
    x = _as_signal(x)
    if x.size == 0 or fmin <= 0.0 or fmax <= fmin:
        return empty, empty
    min_lag = max(2, math.floor(sr / fmax))
    max_lag = math.ceil(sr / fmin)
    frame_len = min(3 * max_lag, x.size)
    max_lag = min(max_lag, frame_len - 2)
    if max_lag <= min_lag:
        return empty, empty
    hop = max(1, round(0.010 * sr))
    frames = _frames_of(x, frame_len, hop)
    frames = frames - frames.mean(axis=1, keepdims=True)

    n = frame_len
    n_lags = max_lag + 2  # one lag past max for the parabolic neighbor
    nfft = scipy.fft.next_fast_len(2 * n)
    spec = np.fft.rfft(frames, nfft, axis=1)
    ac = np.fft.irfft(spec * np.conj(spec), nfft, axis=1)[:, :n_lags]
    sq = np.concatenate(
        [np.zeros((frames.shape[0], 1)), np.cumsum(frames * frames, axis=1)], axis=1
    )
    lags = np.arange(n_lags)
    e_head = sq[:, n - lags]  # energy of x[0 : n - tau]
    e_tail = sq[:, -1:] - sq[:, lags]  # energy of x[tau : n]
    r = ac / np.maximum(np.sqrt(e_head * e_tail), 1e-150)

    lag_grid = np.arange(min_lag, max_lag + 1)
    score = r[:, min_lag : max_lag + 1] - OCTAVE_COST * np.log2(lag_grid / min_lag)
    peak = lag_grid[np.argmax(score, axis=1)]
    rows = np.arange(frames.shape[0])
    r0, rm, rp = r[rows, peak], r[rows, peak - 1], r[rows, peak + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = 0.5 * (rm - rp) / (rm - 2.0 * r0 + rp)
    delta = np.where(np.isfinite(delta), np.clip(delta, -1.0, 1.0), 0.0)
    r_peak = r0 - 0.25 * (rm - rp) * delta
    f0 = sr / (peak + delta)

    voiced = (
        np.isfinite(r_peak)
        & np.isfinite(f0)
        & (r_peak >= VOICING_THRESHOLD)
        & (f0 >= 0.9 * fmin)
        & (f0 <= 1.1 * fmax)
    )
    return f0[voiced], np.clip(r_peak[voiced], 0.0, 1.0 - 1e-6)


def measure_f0(x: np.ndarray, sr: int, fmin: float = 60.0, fmax: float = 500.0) -> float:
    """Estimate the fundamental frequency of a sustained sound.

    Frame-wise normalized autocorrelation with parabolic peak interpolation;
    frames whose peak clears :data:`VOICING_THRESHOLD` are voiced, and the
    estimate is the median F0 over voiced frames.

    Parameters
    ----------
    x : np.ndarray
        Mono signal.
    sr : int
        Sample rate in Hz.
    fmin, fmax : float
        Pitch search range in Hz.

    Returns
    -------
    float
        Median F0 in Hz, or NaN when no frame is voiced (silence, noise,
        DC, or input too short for the search range).
    """
    f0, _ = _pitch_frames(np.asarray(x), int(sr), float(fmin), float(fmax))
    if f0.size == 0:
        return float("nan")
    return float(np.median(f0))


def hnr(x: np.ndarray, sr: int, fmin: float = 60.0, fmax: float = 500.0) -> float:
    """Harmonics-to-noise ratio via Boersma's autocorrelation method.

    Per voiced frame the harmonicity is ``10 * log10(r / (1 - r))`` with
    ``r`` the interpolated normalized autocorrelation peak in the pitch lag
    range (clipped below 1); the result is the median over voiced frames.

    Parameters
    ----------
    x : np.ndarray
        Mono signal.
    sr : int
        Sample rate in Hz.
    fmin, fmax : float
        Pitch search range in Hz.

    Returns
    -------
    float
        HNR in dB (capped at 60 dB by the clip on ``r``), or NaN when no
        frame is voiced.
    """
    _, r = _pitch_frames(np.asarray(x), int(sr), float(fmin), float(fmax))
    if r.size == 0:
        return float("nan")
    r = np.clip(r, 1e-6, 1.0 - 1e-6)
    return float(np.median(10.0 * np.log10(r / (1.0 - r))))


def alpha_ratio(x: np.ndarray, sr: int) -> float:
    """Spectral balance: band energy ratio dB(1-5 kHz) minus dB(50 Hz-1 kHz).

    Computed from a Welch power spectrum; more negative values mean a
    steeper spectral tilt (less high-frequency energy).

    Parameters
    ----------
    x : np.ndarray
        Mono signal.
    sr : int
        Sample rate in Hz.

    Returns
    -------
    float
        Alpha ratio in dB, or NaN for silent, degenerate, or too-short
        input (either band empty or without energy).
    """
    x = _as_signal(x)
    if x.size < 32 or not np.all(np.isfinite(x)):
        return float("nan")
    freqs, psd = scipy.signal.welch(x, fs=sr, nperseg=min(x.size, 4096))
    low = float(np.sum(psd[(freqs >= 50.0) & (freqs < 1000.0)]))
    high = float(np.sum(psd[(freqs >= 1000.0) & (freqs <= 5000.0)]))
    if low <= 0.0 or high <= 0.0 or not (math.isfinite(low) and math.isfinite(high)):
        return float("nan")
    return 10.0 * math.log10(high / low)


def _levinson(r: np.ndarray) -> np.ndarray:
    """Levinson-Durbin recursion, vectorized across frames.

    Parameters
    ----------
    r : np.ndarray, shape (n_frames, order + 1)
        Autocorrelation sequence (lags 0..order) per frame.

    Returns
    -------
    np.ndarray, shape (n_frames, order + 1)
        LPC polynomial coefficients ``[1, a1, ..., a_order]`` per frame.
        Frames with a non-positive prediction error come back as NaN.
    """
    n_frames, m = r.shape
    order = m - 1
    a = np.zeros((n_frames, order + 1))
    a[:, 0] = 1.0
    err = np.where(r[:, 0] > 0.0, r[:, 0], np.nan)
    for i in range(1, order + 1):
        acc = np.einsum("fj,fj->f", a[:, 1:i], r[:, i - 1 : 0 : -1])
        k = -(r[:, i] + acc) / err
        head = a[:, :i].copy()
        a[:, 1 : i + 1] += k[:, None] * head[:, ::-1]
        err = err * (1.0 - k * k)
        err = np.where(err > 0.0, err, np.nan)
    return a


def measure_formants(x: np.ndarray, sr: int, n_formants: int = 3) -> list[float]:
    """Estimate the lowest ``n_formants`` formant frequencies.

    Pipeline: resample to ~10 kHz (so LPC spends its poles below 5 kHz),
    pre-emphasize, Hamming-window 25 ms frames from the middle of the
    signal, autocorrelation-method LPC of order ``2 + fs/1000``, then map
    LPC-polynomial roots to candidates: positive-frequency poles inside the
    unit circle with frequency above :data:`MIN_FORMANT_HZ` and bandwidth
    ``-fs/pi * ln|root|`` below :data:`MAX_FORMANT_BW`. Candidates fill
    per-frame slots in ascending frequency; each slot is aggregated as its
    median across frames.

    Parameters
    ----------
    x : np.ndarray
        Mono signal.
    sr : int
        Sample rate in Hz.
    n_formants : int
        Number of formants to return.

    Returns
    -------
    list[float]
        ``n_formants`` frequencies in Hz, ascending; NaN entries for slots
        with no stable candidate (silent or degenerate input yields all
        NaN).
    """
    n_formants = int(n_formants)
    if n_formants <= 0:
        return []
    nan_result = [float("nan")] * n_formants
    x = _as_signal(x)
    if x.size < 64 or not np.all(np.isfinite(x)) or not np.any(np.abs(x) > 0.0):
        return nan_result

    if sr > 1.1 * _LPC_TARGET_SR:
        g = math.gcd(int(sr), _LPC_TARGET_SR)
        x = scipy.signal.resample_poly(x, _LPC_TARGET_SR // g, int(sr) // g)
        fs = float(_LPC_TARGET_SR)
    else:
        fs = float(sr)
    alpha = math.exp(-2.0 * math.pi * _PREEMPHASIS_HZ / fs)
    x = np.concatenate(([x[0]], x[1:] - alpha * x[:-1]))

    order = 2 + round(fs / 1000.0)
    frame_len = min(round(0.025 * fs), x.size)
    if frame_len <= order + 2:
        return nan_result
    hop = max(1, frame_len // 2)
    frames = _frames_of(x, frame_len, hop)
    centers = np.arange(frames.shape[0]) * hop + frame_len / 2.0
    mid = (centers >= 0.1 * x.size) & (centers <= 0.9 * x.size)
    if np.any(mid):
        frames = frames[mid]
    frames = frames * np.hamming(frame_len)

    nfft = scipy.fft.next_fast_len(2 * frame_len)
    spec = np.fft.rfft(frames, nfft, axis=1)
    ac = np.fft.irfft(spec * np.conj(spec), nfft, axis=1)[:, : order + 1]
    ac[:, 0] *= 1.0 + 1e-9  # tiny ridge so degenerate frames stay numerically tame
    coeffs = _levinson(ac)

    slots = np.full((coeffs.shape[0], n_formants), np.nan)
    for i, poly in enumerate(coeffs):
        if not np.all(np.isfinite(poly)):
            continue
        roots = np.roots(poly)
        roots = roots[(np.imag(roots) > 0.0) & (np.abs(roots) > 1e-9) & (np.abs(roots) < 1.0)]
        freq = np.angle(roots) * fs / (2.0 * math.pi)
        bw = -(fs / math.pi) * np.log(np.abs(roots))
        keep = (freq >= MIN_FORMANT_HZ) & (freq <= 0.95 * fs / 2.0) & (bw <= MAX_FORMANT_BW)
        found = np.sort(freq[keep])[:n_formants]
        slots[i, : found.size] = found

    result: list[float] = []
    for j in range(n_formants):
        col = slots[:, j]
        col = col[np.isfinite(col)]
        result.append(float(np.median(col)) if col.size else float("nan"))
    return result
