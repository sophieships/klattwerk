"""Harmonics-to-noise ratio via Boersma's window-corrected autocorrelation.

Implements the lag-domain HNR estimator of Boersma (1993, *Accurate short-term
analysis of the fundamental frequency and the harmonics-to-noise ratio of a
sampled sound*, IFA Proceedings 17). Per frame, the normalized autocorrelation
of the mean-removed, windowed frame is divided by the normalized
autocorrelation of the analysis window itself. This deconvolution of the
window is the heart of the method: windowing multiplies the signal in the time
domain, so the windowed autocorrelation is (approximately) the product of the
window's autocorrelation and the signal's true autocorrelation. A plain
windowed autocorrelation is therefore biased low at every nonzero lag — enough
to wreck the ratio ``r / (1 - r)`` precisely where it is most sensitive, near
``r = 1`` — while the corrected estimate recovers the signal's own
autocorrelation and with it the harmonic energy fraction.

The maximum ``r`` of the corrected autocorrelation over the candidate period
range estimates the fraction of signal energy attributable to the periodic
component, giving ``HNR_dB = 10 * log10(r / (1 - r))``.

Design choices
--------------
Window
    Symmetric Hann (``numpy.hanning``). Because the correction divides by the
    autocorrelation of the *exact* discrete window applied, the symmetric vs.
    periodic distinction cancels out of the estimate; symmetric is chosen for
    its zero endpoints, which fully taper frame-boundary discontinuities.
Frame length
    6 times the longest candidate period (``6 / f0_min_hz``). At least two
    periods are needed for the lag search at all; six keeps the largest
    searched lag at one sixth of the frame, where the Hann window's own
    autocorrelation is still about 0.69, so the correction never divides by a
    small number, and it puts >= 6 cycles of any admissible F0 under the
    window, keeping spectral leakage of the correction below the estimator's
    40 dB ceiling.
Hop
    10 ms — dense enough to give a robust median over ordinary utterance
    lengths while keeping adjacent frames mostly independent noise samples.
Edge policy
    Only frames lying entirely inside the signal are analyzed: frame ``i``
    covers samples ``[i * hop, i * hop + frame_len)`` and the last start is
    the largest multiple of ``hop`` with ``start + frame_len <= len(x)``. The
    signal is never zero-padded at either edge, because padded zeros are
    indistinguishable from silence: they dilute the periodic component within
    the frame and manufacture apparent noise, biasing HNR downward exactly at
    the edges. A signal shorter than one frame yields an empty track. Filter
    startup transients in the first few milliseconds simply fall inside the
    first frame, where the Hann taper already de-weights them.
Ceiling
    Frames whose corrected peak reaches ``r >= r(40 dB)`` (including the
    numerically legal ``r >= 1``) report exactly 40.0 dB. Finite-precision
    autocorrelation over a few thousand samples cannot certify harmonicity
    beyond roughly 35–40 dB — the residual ``1 - r`` is then at the level of
    the estimator's own leakage and rounding noise — so reporting, say,
    200 dB would be false precision. The cap is on record in the summary
    details (``hnr_ceiling_db``, ``n_frames_at_ceiling``).
Confidence
    Per frame, ``clip(r, 0, 1)``. The peak height ``r`` is itself the
    estimated fraction of frame energy explained by the periodic component,
    i.e. the natural voicing strength of this method; frames with ``r >= 0.5``
    (HNR >= 0 dB) count as confident in summaries. Frames with no defined
    peak (silence, non-finite input, ``r <= 0``) carry ``NaN`` value and zero
    confidence.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

from .result import FrameTrack, ScalarEstimate, inconclusive

__all__ = ["HNR_CEILING_DB", "METHOD_ID", "hnr_track", "summarize_hnr"]

METHOD_ID = "boersma-hnr-v1"

#: Frame length as a multiple of the longest candidate period (see module doc).
_PERIODS_PER_FRAME = 6.0

#: Hop between frame starts, in seconds.
_HOP_S = 0.010

#: Reported HNR is capped here; see the module docstring's "Ceiling" note.
HNR_CEILING_DB = 40.0

#: Autocorrelation peak height corresponding to :data:`HNR_CEILING_DB`.
_R_CEILING = 10.0 ** (HNR_CEILING_DB / 10.0) / (1.0 + 10.0 ** (HNR_CEILING_DB / 10.0))

#: Frames with confidence at or above this count as confident in summaries.
#: Matches :meth:`FrameTrack.summarize`'s internal threshold.
_CONFIDENT_THRESHOLD = 0.5

#: Minimum number of confident frames for a non-inconclusive summary. Fewer
#: than this and the median is dominated by single-frame flukes.
_MIN_CONFIDENT_FRAMES = 3


def hnr_track(
    x: np.ndarray,
    sample_rate_hz: int,
    *,
    f0_min_hz: float = 50.0,
    f0_max_hz: float = 500.0,
) -> FrameTrack:
    """Estimate per-frame HNR in dB with Boersma's corrected autocorrelation.

    Frames are placed only where they fit entirely inside the signal (see the
    module docstring's edge policy); each frame is mean-removed, Hann-windowed,
    and its normalized autocorrelation is divided by the window's own
    normalized autocorrelation before the peak search over the candidate
    period range ``[1 / f0_max_hz, 1 / f0_min_hz]`` with parabolic refinement.

    Parameters
    ----------
    x : numpy.ndarray
        1-D mono signal. Absolute level is irrelevant: the estimate is a
        ratio of energies within each frame.
    sample_rate_hz : int
        Sample rate in Hz.
    f0_min_hz : float, optional
        Lowest candidate fundamental, by default 50.0. Sets both the longest
        searched lag and the frame length (``6 / f0_min_hz`` seconds).
    f0_max_hz : float, optional
        Highest candidate fundamental, by default 500.0. Must leave at least
        4 samples per period (``f0_max_hz <= sample_rate_hz / 4``) so the
        peak and its interpolation neighbors are resolvable.

    Returns
    -------
    FrameTrack
        Frame-center times, per-frame HNR in dB (``NaN`` where no voiced
        peak exists), and per-frame confidence ``clip(r, 0, 1)``. Values are
        capped at :data:`HNR_CEILING_DB`. A signal shorter than one frame
        yields an empty track — never an exception.

    Raises
    ------
    ValueError
        Only for malformed arguments: non-1-D input, non-positive sample
        rate, or an invalid ``f0_min_hz``/``f0_max_hz`` range. Silence,
        noise, and short signals are legal and return honestly weak frames.
    """
    signal = np.asarray(x, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError(f"x must be 1-D, got {signal.ndim}-D")
    if sample_rate_hz <= 0:
        raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz}")
    if not (0.0 < f0_min_hz < f0_max_hz):
        raise ValueError(
            f"need 0 < f0_min_hz < f0_max_hz, got {f0_min_hz!r} and {f0_max_hz!r}"
        )
    if f0_max_hz > sample_rate_hz / 4.0:
        raise ValueError(
            f"f0_max_hz={f0_max_hz!r} leaves fewer than 4 samples per period "
            f"at {sample_rate_hz} Hz; the autocorrelation peak is unresolvable"
        )

    frame_len = int(round(_PERIODS_PER_FRAME * sample_rate_hz / f0_min_hz))
    hop = max(1, int(round(_HOP_S * sample_rate_hz)))
    # Integer lag search range covering periods of [f0_max, f0_min]. One
    # extra lag on each side feeds the parabolic interpolation neighbors.
    lag_min = int(np.floor(sample_rate_hz / f0_max_hz))
    lag_max = int(np.ceil(sample_rate_hz / f0_min_hz))

    empty = np.empty(0, dtype=np.float64)
    if signal.size < frame_len:
        # Edge policy: no zero-padding, so a too-short signal has no frames.
        return FrameTrack(times_s=empty, values=empty, confidence=empty)

    starts = np.arange(0, signal.size - frame_len + 1, hop)
    frames = np.lib.stride_tricks.sliding_window_view(signal, frame_len)[::hop]
    # Local mean removal before windowing (as in Boersma 1993): a DC offset is
    # a zero-frequency line that would read as perfect harmonicity at any lag.
    frames = frames - frames.mean(axis=1, keepdims=True)

    window = np.hanning(frame_len)  # symmetric Hann; see module docstring
    # Zero-padding to at least frame_len + lag_max + 1 makes the FFT
    # autocorrelation linear (no circular wrap-around) for all searched lags.
    n_fft = next_fast_len(frame_len + lag_max + 2)
    n_lags = lag_max + 2  # lags 0 .. lag_max + 1 (interpolation neighbor)

    # Normalized autocorrelation of the window itself — the divisor that
    # deconvolves the taper out of every frame's autocorrelation.
    r_window = irfft(np.abs(rfft(window, n_fft)) ** 2, n_fft)[:n_lags]
    r_window /= r_window[0]

    spectra = rfft(frames * window, n_fft, axis=1)
    r_frames = irfft(np.abs(spectra) ** 2, n_fft, axis=1)[:, :n_lags]
    r_zero = r_frames[:, 0]

    # A frame is analyzable only with positive finite energy; silence and
    # non-finite samples yield an unvoiced frame, never an exception.
    frame_ok = np.isfinite(r_zero) & (r_zero > 0.0)
    safe_zero = np.where(frame_ok, r_zero, 1.0)
    corrected = (r_frames / safe_zero[:, np.newaxis]) / r_window[np.newaxis, :]

    peak_r = _peak_with_parabolic_refinement(corrected, lag_min, lag_max)

    n_frames = starts.size
    values = np.full(n_frames, np.nan)
    confidence = np.zeros(n_frames)
    voiced = frame_ok & np.isfinite(peak_r) & (peak_r > 0.0)
    r_voiced = peak_r[voiced]
    hnr_db = np.full(r_voiced.size, HNR_CEILING_DB)
    below_ceiling = r_voiced < _R_CEILING
    r_below = r_voiced[below_ceiling]
    hnr_db[below_ceiling] = 10.0 * np.log10(r_below / (1.0 - r_below))
    values[voiced] = hnr_db
    confidence[voiced] = np.clip(r_voiced, 0.0, 1.0)

    times_s = (starts + (frame_len - 1) / 2.0) / sample_rate_hz
    return FrameTrack(times_s=times_s, values=values, confidence=confidence)


def _peak_with_parabolic_refinement(
    corrected: np.ndarray, lag_min: int, lag_max: int
) -> np.ndarray:
    """Max corrected autocorrelation over ``[lag_min, lag_max]`` per frame.

    Parameters
    ----------
    corrected : numpy.ndarray
        Window-corrected normalized autocorrelation, shape
        ``(n_frames, lag_max + 2)`` so both interpolation neighbors of any
        interior peak exist.
    lag_min, lag_max : int
        Inclusive integer lag search bounds, with ``lag_min >= 2``.

    Returns
    -------
    numpy.ndarray
        Refined peak height per frame. True periods are rarely an integer
        number of samples, so the sampled maximum underestimates the peak; a
        parabola through the maximum and its two neighbors recovers the
        between-sample height. Peaks at a search-range boundary, or whose
        neighborhood is not concave, keep the sampled value.
    """
    rows = np.arange(corrected.shape[0])
    k = np.argmax(corrected[:, lag_min : lag_max + 1], axis=1) + lag_min
    y_mid = corrected[rows, k]
    y_left = corrected[rows, k - 1]
    y_right = corrected[rows, k + 1]

    denom = y_left - 2.0 * y_mid + y_right
    interior = (k > lag_min) & (k < lag_max) & (denom < 0.0)

    peak = y_mid.copy()
    if np.any(interior):
        half_slope = 0.5 * (y_left[interior] - y_right[interior])
        offset = np.clip(half_slope / denom[interior], -0.5, 0.5)
        peak[interior] = y_mid[interior] - 0.5 * half_slope * offset
    return peak


def summarize_hnr(track: FrameTrack) -> ScalarEstimate:
    """Collapse an HNR track to one scalar estimate in dB.

    The median over confident frames (confidence >= 0.5, i.e. per-frame
    HNR >= 0 dB) via :meth:`FrameTrack.summarize`; the median is essential
    here because near the ceiling individual frames saturate at
    :data:`HNR_CEILING_DB` while the median stays on the true value. Summary
    confidence is the mean confident-frame confidence scaled by the voiced
    fraction, reflecting both per-frame strength and coverage.

    Parameters
    ----------
    track : FrameTrack
        Output of :func:`hnr_track`.

    Returns
    -------
    ScalarEstimate
        Unit ``"db"``, method ``"boersma-hnr-v1"``. Inconclusive when fewer
        than 3 confident frames exist (silence, noise-only, or too-short
        input). Details always record the reporting ceiling
        (``hnr_ceiling_db``) and how many frames hit it
        (``n_frames_at_ceiling``); a ``ceiling_note`` is added when any
        frame saturated.
    """
    n_frames = int(track.times_s.size)
    finite = np.isfinite(track.values)
    confident = finite & (track.confidence >= _CONFIDENT_THRESHOLD)
    n_confident = int(np.count_nonzero(confident))
    n_at_ceiling = int(np.count_nonzero(track.values[finite] >= HNR_CEILING_DB))

    details: dict[str, float | int | str] = {
        "n_frames": n_frames,
        "n_confident_frames": n_confident,
        "voiced_fraction": track.voiced_fraction(),
        "hnr_ceiling_db": HNR_CEILING_DB,
        "n_frames_at_ceiling": n_at_ceiling,
    }
    if n_at_ceiling:
        details["ceiling_note"] = (
            "finite-precision autocorrelation cannot certify HNR above "
            f"~{HNR_CEILING_DB:.0f} dB; saturated frames report exactly the ceiling"
        )

    summary = track.summarize()
    if summary is None or n_confident < _MIN_CONFIDENT_FRAMES:
        reason = (
            "no analysis frames (signal shorter than one frame)"
            if n_frames == 0
            else f"fewer than {_MIN_CONFIDENT_FRAMES} confident voiced frames"
        )
        return inconclusive("db", METHOD_ID, reason, **details)

    median_db, mean_confidence = summary
    return ScalarEstimate(
        value=median_db,
        unit="db",
        confidence=mean_confidence * track.voiced_fraction(),
        status="ok",
        method=METHOD_ID,
        details=details,
    )
