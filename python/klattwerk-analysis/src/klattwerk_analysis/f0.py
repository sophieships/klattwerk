"""YIN fundamental-frequency tracking with a continuity repair pass.

Implements the YIN estimator of de Cheveigné & Kawahara (2002), "YIN, a
fundamental frequency estimator for speech and music", JASA 111(4):

1. Frame-wise squared difference function ``d(tau)`` over an integration
   window ``W`` (steps 1-2 of the paper), computed exactly via FFT
   cross-correlation plus running energy terms.
2. Cumulative-mean-normalized difference function (CMNDF, step 3), which
   removes the bias of ``d`` toward small lags and yields a dimensionless
   aperiodicity measure with value 1 at lag 0.
3. Absolute-threshold candidate selection (step 4): the first local minimum
   of the CMNDF below the threshold is chosen; if no lag dips below the
   threshold, the global minimum over the search range is used instead.
4. Submultiple disambiguation: the fundamental period is the *smallest* lag
   with a comparably deep CMNDF minimum — the property the absolute
   threshold implements when it is crossed. When selection falls back to the
   global minimum (noisy frames where no dip reaches the threshold), the
   minima at ``tau*``, ``2 tau*``, ``3 tau*`` are statistically
   indistinguishable and the argmin can land on a submultiple of F0. After
   selection, the local minima near ``tau*/k`` (k = 2 .. tau*/tau_min) are
   examined and the smallest lag whose depth is within a small margin of the
   selected depth wins.
5. Parabolic interpolation (step 5) of the *raw* difference function around
   the selected lag for a sub-sample period estimate. The paper notes that
   interpolating the normalized curve slightly biases the abscissa, so the
   ordinates of ``d`` are used for the fit. Refined values are clamped to
   ``[f0_min, f0_max]`` so interpolation cannot escape the search range.

Boundary evidence
-----------------
A minimum pinned at the edge of the lag search range is evidence that the
true period lies *outside* the range, not a measurement inside it. Two
demotions guard against confidently folding an out-of-range fundamental
into range:

- A frame whose selected lag sits at or adjacent to ``tau_min`` or
  ``tau_max`` is demoted to unvoiced with capped confidence.
- The CMNDF at lags just below ``tau_min`` is inspected (never selected):
  a minimum there competitive with the selected depth is the signature of a
  fundamental above ``f0_max`` whose octave-down alias falls in range, and
  the frame is demoted.

:func:`summarize_f0` additionally refuses a summary whose median is pinned
at the F0 range edge, recording ``at_search_boundary`` in the details.

Chosen constants
----------------
- Integration window ``W = ceil(fs / f0_min)`` samples — one full period of
  the lowest trackable F0, the minimum the difference function needs to
  compare a complete cycle against its neighbor.
- Frame length ``2 * W`` samples (40 ms at the 50 Hz default), because
  ``d(tau)`` needs ``W + tau_max`` samples and ``tau_max = W``.
- Hop 10 ms: fast enough to follow the slow F0 modulation permitted by the
  signal contract while keeping frame counts modest on 60 s inputs.
- YIN threshold 0.1, the value recommended in the paper (Table II region).

Confidence mapping
------------------
Per-frame confidence is derived from the CMNDF depth at the chosen lag:
``confidence = clip(1 - cmndf(tau*), 0, 1)``. A perfectly periodic frame has
``cmndf -> 0`` and confidence ``-> 1``; an aperiodic or silent frame has
``cmndf`` near (or defined as) 1 and confidence near 0. A frame is treated
as voiced only when confidence >= 0.5 (equivalently ``cmndf <= 0.5``);
unvoiced frames carry ``NaN`` values with their low confidence on record.

Continuity pass
---------------
Raw per-frame estimates occasionally lock onto a harmonic or subharmonic
(octave errors). After raw estimation, each voiced frame is compared to the
median of its voiced neighbors within +/-3 frames. A frame deviating from
that median by more than 20 percent is either re-labeled by the harmonic
factor (1/3, 1/2, 2, or 3) that best matches the neighborhood, or — when no
factor explains the deviation — demoted to unvoiced. The pass only ever
corrects or removes voiced frames; it never turns an unvoiced frame into a
voiced one, so it cannot invent voicing.
"""

from __future__ import annotations

from typing import cast

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

from .result import FrameTrack, ScalarEstimate, inconclusive

__all__ = ["summarize_f0", "track_f0"]

#: Method identifier stamped on every estimate from this module.
_METHOD = "yin-v1"

#: Absolute CMNDF threshold for candidate selection (paper's recommendation).
_YIN_THRESHOLD = 0.1

#: Analysis hop in seconds.
_HOP_S = 0.010

#: Minimum confidence for a frame to be treated as voiced. With the mapping
#: ``confidence = 1 - cmndf`` this is a CMNDF aperiodicity cap of 0.5.
_VOICING_CONFIDENCE_MIN = 0.5

#: Confidence assigned (as a cap) to frames the continuity pass demotes:
#: strictly below the voicing threshold so demoted frames never count.
_DEMOTED_CONFIDENCE_CAP = 0.4

#: Continuity pass: neighborhood half-width in frames (+/-30 ms at 10 ms hop).
_CONTINUITY_HALF_WINDOW = 3

#: Continuity pass: minimum voiced neighbors required to judge a frame.
_CONTINUITY_MIN_NEIGHBORS = 2

#: Continuity pass: multiplicative deviation from the local median beyond
#: which a frame is considered an outlier (20 percent).
_CONTINUITY_TOLERANCE = 1.2

#: Harmonic/subharmonic factors an octave-type error can be explained by.
_HARMONIC_FACTORS = (1.0 / 3.0, 0.5, 2.0, 3.0)

#: CMNDF depth margin within which a smaller-lag minimum is "comparably
#: deep" and preferred over the selected one (submultiple disambiguation),
#: and within which a below-range minimum counts as competitive evidence of
#: an out-of-range fundamental.
_SUBMULTIPLE_MARGIN = 0.05

#: Frames whose selected lag lies within this many samples of a search
#: bound are treated as boundary-pinned and demoted: a minimum at the edge
#: is evidence the true period lies outside the range.
_EDGE_GUARD_LAGS = 1

#: Relative tolerance for a summary median "pinned" at the F0 range edge.
_BOUNDARY_MEDIAN_REL_TOL = 0.01

#: Minimum number of confident voiced frames for a scalar summary.
_MIN_CONFIDENT_FRAMES = 5

#: Frames processed per FFT batch; bounds memory on 60 s inputs.
_BATCH_FRAMES = 512


def _difference_function(frames: np.ndarray, window: int, tau_max: int) -> np.ndarray:
    """Exact YIN difference function for a batch of frames.

    Computes ``d(tau) = sum_{j=0}^{W-1} (x[j] - x[j+tau])^2`` for
    ``tau = 0..tau_max`` using the identity
    ``d(tau) = E(0) + E(tau) - 2 * r(tau)`` where ``E(tau)`` is the energy of
    the window starting at ``tau`` (running sums) and ``r(tau)`` is the
    cross-correlation of the frame with its first ``W`` samples (FFT).

    Parameters
    ----------
    frames : numpy.ndarray
        Batch of frames, shape ``(n_frames, window + tau_max)``.
    window : int
        Integration window ``W`` in samples.
    tau_max : int
        Largest lag to evaluate.

    Returns
    -------
    numpy.ndarray
        Difference function, shape ``(n_frames, tau_max + 1)``, clipped to
        be non-negative against FFT round-off.
    """
    n_frames, frame_len = frames.shape
    # Running energies: E(tau) = sum of squares over [tau, tau + W).
    padded_cumsum = np.zeros((n_frames, frame_len + 1), dtype=np.float64)
    np.cumsum(np.square(frames), axis=1, out=padded_cumsum[:, 1:])
    taus = np.arange(tau_max + 1)
    energy = padded_cumsum[:, taus + window] - padded_cumsum[:, taus]

    # Linear cross-correlation r(tau) = sum_j x[j] * x[j + tau] for the first
    # W samples against the whole frame. Zero-padding to nfft >= frame_len
    # keeps the circular correlation free of wrap-around for tau <= tau_max.
    nfft = next_fast_len(frame_len)
    spectrum_full = rfft(frames, n=nfft, axis=1)
    spectrum_head = rfft(frames[:, :window], n=nfft, axis=1)
    cross = irfft(spectrum_full * np.conj(spectrum_head), n=nfft, axis=1)[:, : tau_max + 1]

    diff = energy[:, :1] + energy - 2.0 * cross
    return cast("np.ndarray", np.maximum(diff, 0.0))


def _cmndf(diff: np.ndarray) -> np.ndarray:
    """Cumulative-mean-normalized difference function (paper step 3).

    ``d'(0) = 1`` by definition; ``d'(tau) = d(tau) * tau / sum_{1..tau} d``.
    A zero cumulative sum (silent or constant frame) yields ``d' = 1``, i.e.
    fully aperiodic, so silence can never look periodic.

    Parameters
    ----------
    diff : numpy.ndarray
        Difference function, shape ``(n_frames, tau_max + 1)``.

    Returns
    -------
    numpy.ndarray
        CMNDF with the same shape as ``diff``.
    """
    _, n_lags = diff.shape
    out = np.ones_like(diff)
    running = np.cumsum(diff[:, 1:], axis=1)
    taus = np.arange(1, n_lags, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        normalized = np.where(running > 0.0, diff[:, 1:] * taus / running, 1.0)
    out[:, 1:] = normalized
    return out


def _select_lag(cmndf_row: np.ndarray, tau_min: int, tau_max: int) -> int:
    """Absolute-threshold lag selection (paper step 4).

    Takes the first lag in ``[tau_min, tau_max]`` whose CMNDF drops below the
    threshold, then descends to the bottom of that local minimum. When no lag
    dips below the threshold, falls back to the global minimum of the range.

    Parameters
    ----------
    cmndf_row : numpy.ndarray
        CMNDF of one frame, indexed by lag.
    tau_min, tau_max : int
        Inclusive lag search bounds.

    Returns
    -------
    int
        Selected integer lag.
    """
    search = cmndf_row[tau_min : tau_max + 1]
    below = np.flatnonzero(search < _YIN_THRESHOLD)
    if below.size:
        tau = tau_min + int(below[0])
        # Walk down to the bottom of this dip: the threshold crossing may sit
        # on the falling edge of the minimum.
        while tau + 1 <= tau_max and cmndf_row[tau + 1] < cmndf_row[tau]:
            tau += 1
        return tau
    return tau_min + int(np.argmin(search))


def _disambiguate_submultiple(cmndf_row: np.ndarray, tau: int, tau_min: int, tau_max: int) -> int:
    """Prefer the smallest lag with a comparably deep CMNDF minimum.

    The fundamental period is the smallest lag at which the signal matches a
    shifted copy of itself; multiples of that period produce minima of the
    same depth. When candidate selection falls back to the global minimum
    (no dip crosses the absolute threshold), noise can make the argmin land
    on ``2 tau_t`` or ``3 tau_t`` instead of the true ``tau_t``. This probes
    the local minima near ``tau / k`` for each integer ``k`` with
    ``tau / k >= tau_min`` and returns the smallest lag whose depth is
    within ``_SUBMULTIPLE_MARGIN`` of the originally selected depth —
    exactly the "first comparably deep dip" property the absolute-threshold
    rule implements when the threshold is crossed.

    Parameters
    ----------
    cmndf_row : numpy.ndarray
        CMNDF of one frame, indexed by lag.
    tau : int
        Lag chosen by :func:`_select_lag`.
    tau_min, tau_max : int
        Inclusive lag search bounds.

    Returns
    -------
    int
        The smallest comparably deep lag; ``tau`` itself when no smaller
        submultiple qualifies.
    """
    depth = cmndf_row[tau]
    best = tau
    for k in range(2, tau // tau_min + 1):
        center = tau / k
        # A few percent of slack around the exact submultiple absorbs the
        # dip displacement caused by noise, jitter, and F0 drift.
        radius = max(3, round(0.05 * center))
        lo = max(tau_min, int(np.floor(center)) - radius)
        hi = min(tau_max, int(np.ceil(center)) + radius)
        if hi <= lo:
            continue
        local = lo + int(np.argmin(cmndf_row[lo : hi + 1]))
        if cmndf_row[local] <= depth + _SUBMULTIPLE_MARGIN and local < best:
            best = local
    if best != tau:
        # Settle to the bottom of the chosen dip so the depth (confidence)
        # and the parabolic fit both refer to a genuine local minimum.
        while best - 1 >= tau_min and cmndf_row[best - 1] < cmndf_row[best]:
            best -= 1
        while best + 1 <= tau_max and cmndf_row[best + 1] < cmndf_row[best]:
            best += 1
    return best


def _refine_lag(diff_row: np.ndarray, tau: int, tau_max: int) -> float:
    """Parabolic interpolation of the raw difference function (paper step 5).

    Fits a parabola through ``d`` at ``tau - 1, tau, tau + 1`` and returns
    the abscissa of its vertex. The raw ``d`` is used rather than the CMNDF
    because normalization slightly biases the interpolated abscissa. Degenerate
    fits (non-convex neighborhood or an off-range vertex) fall back to the
    integer lag.

    Parameters
    ----------
    diff_row : numpy.ndarray
        Raw difference function of one frame, indexed by lag.
    tau : int
        Selected integer lag; guaranteed ``>= 1`` by the search bounds.
    tau_max : int
        Largest valid lag index.

    Returns
    -------
    float
        Sub-sample lag estimate.
    """
    if tau >= tau_max:
        return float(tau)
    left, mid, right = diff_row[tau - 1], diff_row[tau], diff_row[tau + 1]
    curvature = left - 2.0 * mid + right
    if curvature <= 0.0:
        return float(tau)
    delta = 0.5 * (left - right) / curvature
    if abs(delta) > 1.0:
        return float(tau)
    return cast("float", tau + delta)


def _continuity_pass(
    values: np.ndarray,
    confidence: np.ndarray,
    f0_min_hz: float,
    f0_max_hz: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Repair isolated octave/harmonic errors against the local median.

    Each voiced frame is compared with the median of the *original* voiced
    values of its neighbors within ``+/-_CONTINUITY_HALF_WINDOW`` frames.
    Frames within 20 percent of that median are untouched. A deviating frame
    is re-labeled with the harmonic factor (1/3, 1/2, 2, 3) that brings it
    closest to the median — the classic octave-error signature, where the
    periodicity evidence is real but the lag is a multiple or submultiple of
    the true period. If no factor lands within tolerance, the frame is an
    unexplained outlier and is demoted to unvoiced (NaN, capped confidence).

    Unvoiced frames are never modified, so the pass cannot invent voicing.

    Parameters
    ----------
    values : numpy.ndarray
        Raw per-frame F0 values in Hz (NaN where unvoiced).
    confidence : numpy.ndarray
        Raw per-frame confidence in ``[0, 1]``.
    f0_min_hz, f0_max_hz : float
        Valid F0 range; corrections outside it are rejected.

    Returns
    -------
    tuple of (numpy.ndarray, numpy.ndarray)
        Repaired ``(values, confidence)`` copies.
    """
    repaired = values.copy()
    conf_out = confidence.copy()
    n = values.size
    voiced = np.isfinite(values) & (confidence >= _VOICING_CONFIDENCE_MIN)
    log_tolerance = np.log(_CONTINUITY_TOLERANCE)

    for i in np.flatnonzero(voiced):
        lo = cast("int", max(0, i - _CONTINUITY_HALF_WINDOW))
        hi = min(n, i + _CONTINUITY_HALF_WINDOW + 1)
        neighbor_mask = voiced[lo:hi].copy()
        neighbor_mask[i - lo] = False
        neighbors = values[lo:hi][neighbor_mask]
        if neighbors.size < _CONTINUITY_MIN_NEIGHBORS:
            continue
        local_median = float(np.median(neighbors))
        if local_median <= 0.0:
            continue
        deviation = abs(np.log(values[i] / local_median))
        if deviation <= log_tolerance:
            continue
        # Try to explain the outlier as a harmonic/subharmonic mislock.
        candidates = values[i] * np.asarray(_HARMONIC_FACTORS)
        cand_dev = np.abs(np.log(candidates / local_median))
        best = int(np.argmin(cand_dev))
        corrected = float(candidates[best])
        if cand_dev[best] <= log_tolerance and f0_min_hz <= corrected <= f0_max_hz:
            repaired[i] = corrected
        else:
            repaired[i] = np.nan
            conf_out[i] = min(conf_out[i], _DEMOTED_CONFIDENCE_CAP)
    return repaired, conf_out


def track_f0(
    x: np.ndarray,
    sample_rate_hz: int,
    *,
    f0_min_hz: float = 50.0,
    f0_max_hz: float = 500.0,
) -> FrameTrack:
    """Track fundamental frequency with YIN plus a continuity repair pass.

    Parameters
    ----------
    x : numpy.ndarray
        1-D signal, any absolute level (no normalization is assumed
        anywhere in the signal contract).
    sample_rate_hz : int
        Sample rate in Hz.
    f0_min_hz : float, optional
        Lowest trackable F0; sets the integration window (one full period)
        and the largest search lag. Default 50 Hz.
    f0_max_hz : float, optional
        Highest trackable F0; sets the smallest search lag. Must be below
        the Nyquist frequency. Default 500 Hz.

    Returns
    -------
    FrameTrack
        Frame-center times, per-frame F0 in Hz (NaN where unvoiced), and
        per-frame confidence. An input shorter than one analysis frame
        yields an empty track — a legal, inconclusive outcome, not an error.

    Raises
    ------
    ValueError
        For malformed input only: empty or non-1-D ``x``, non-positive
        sample rate, or an invalid ``[f0_min_hz, f0_max_hz]`` range. Silence,
        noise, and short signals never raise.
    """
    signal = np.asarray(x, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError(f"x must be 1-D, got {signal.ndim}-D")
    if signal.size == 0:
        raise ValueError("x must not be empty")
    if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int):
        raise ValueError(f"sample_rate_hz must be an int, got {type(sample_rate_hz).__name__}")
    if sample_rate_hz <= 0:
        raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz}")
    if not (np.isfinite(f0_min_hz) and f0_min_hz > 0.0):
        raise ValueError(f"f0_min_hz must be finite and positive, got {f0_min_hz!r}")
    if not (np.isfinite(f0_max_hz) and f0_max_hz > f0_min_hz):
        raise ValueError(f"f0_max_hz must be finite and exceed f0_min_hz, got {f0_max_hz!r}")
    if f0_max_hz >= sample_rate_hz / 2.0:
        raise ValueError(
            f"f0_max_hz must be below Nyquist ({sample_rate_hz / 2.0} Hz), got {f0_max_hz}"
        )

    # Lag search bounds: tau_min >= 2 is guaranteed by the Nyquist check, so
    # parabolic interpolation always has a left neighbor.
    tau_min = int(sample_rate_hz // f0_max_hz)
    tau_max = int(np.ceil(sample_rate_hz / f0_min_hz))
    window = tau_max
    frame_len = window + tau_max
    hop = max(1, round(_HOP_S * sample_rate_hz))

    n = signal.size
    if n < frame_len:
        empty = np.empty(0, dtype=np.float64)
        return FrameTrack(times_s=empty, values=empty.copy(), confidence=empty.copy())

    starts = np.arange(0, n - frame_len + 1, hop)
    # Center of an L-point frame spanning samples [s, s + L - 1] is s + (L-1)/2.
    times = (starts + 0.5 * (frame_len - 1)) / sample_rate_hz
    values = np.full(starts.size, np.nan, dtype=np.float64)
    confidence = np.zeros(starts.size, dtype=np.float64)

    for batch_start in range(0, starts.size, _BATCH_FRAMES):
        batch = starts[batch_start : batch_start + _BATCH_FRAMES]
        frames = np.stack([signal[s : s + frame_len] for s in batch])
        # Non-finite samples are a producing-chain defect, not periodicity
        # evidence: those frames are forced unvoiced and excluded from the
        # FFT math so NaN cannot propagate across the batch.
        finite_rows = cast("np.ndarray", np.isfinite(frames).all(axis=1))
        if not finite_rows.all():
            frames = np.where(np.isfinite(frames), frames, 0.0)

        diff = _difference_function(frames, window, tau_max)
        cmndf = _cmndf(diff)

        for k in range(batch.size):
            idx = batch_start + k
            if not finite_rows[k]:
                continue  # stays NaN with zero confidence
            tau = _select_lag(cmndf[k], tau_min, tau_max)
            tau = _disambiguate_submultiple(cmndf[k], tau, tau_min, tau_max)
            depth = float(cmndf[k, tau])
            frame_conf = float(np.clip(1.0 - depth, 0.0, 1.0))

            # Boundary evidence: a lag pinned at the search edge, or a
            # competitive minimum just below tau_min (the alias of a
            # fundamental above f0_max), means the true period is likely
            # outside the range — demote rather than report a folded value.
            demoted = tau <= tau_min + _EDGE_GUARD_LAGS or tau >= tau_max - _EDGE_GUARD_LAGS
            if not demoted:
                probe_lo = max(2, tau_min // 2)
                if probe_lo < tau_min:
                    sub_depth = float(np.min(cmndf[k, probe_lo:tau_min]))
                    demoted = sub_depth <= depth + _SUBMULTIPLE_MARGIN
            if demoted:
                confidence[idx] = min(frame_conf, _DEMOTED_CONFIDENCE_CAP)
                continue  # value stays NaN: unvoiced by demotion

            confidence[idx] = frame_conf
            if frame_conf >= _VOICING_CONFIDENCE_MIN:
                refined = _refine_lag(diff[k], tau, tau_max)
                # Interpolation may not escape the contracted F0 range.
                values[idx] = float(np.clip(sample_rate_hz / refined, f0_min_hz, f0_max_hz))

    values, confidence = _continuity_pass(values, confidence, f0_min_hz, f0_max_hz)
    return FrameTrack(times_s=times, values=values, confidence=confidence)


def summarize_f0(
    track: FrameTrack,
    *,
    f0_min_hz: float = 50.0,
    f0_max_hz: float = 500.0,
) -> ScalarEstimate:
    """Collapse an F0 track to one scalar estimate.

    Aggregates via :meth:`FrameTrack.summarize` — the median over frames
    with a finite value and confidence >= 0.5, with the mean confidence of
    those frames — and refuses to report a number when fewer than
    ``_MIN_CONFIDENT_FRAMES`` frames qualify, because a handful of frames
    cannot distinguish periodicity from coincidence. A median pinned at the
    edge of the F0 search range is likewise refused: a value at the bound
    is evidence of a fundamental outside it, not a measurement inside it.

    Parameters
    ----------
    track : FrameTrack
        Output of :func:`track_f0`.
    f0_min_hz, f0_max_hz : float, optional
        The search range the track was produced with (defaults match
        :func:`track_f0`), used only for the boundary-pinning check.

    Returns
    -------
    ScalarEstimate
        ``status="ok"`` with the median F0 in Hz when enough confident
        frames exist; ``status="inconclusive"`` (no value) otherwise, with
        the reason and frame counts in ``details``. A boundary-pinned
        median reports ``at_search_boundary=1`` with the rejected candidate
        value in ``details``.
    """
    n_frames = int(track.times_s.size)
    if n_frames == 0:
        return inconclusive(
            "hz",
            _METHOD,
            "no analysis frames: input shorter than one frame",
            n_frames=0,
        )
    confident = (track.confidence >= _VOICING_CONFIDENCE_MIN) & np.isfinite(track.values)
    n_confident = int(np.count_nonzero(confident))
    if n_confident < _MIN_CONFIDENT_FRAMES:
        return inconclusive(
            "hz",
            _METHOD,
            "too few confident voiced frames",
            n_frames=n_frames,
            n_confident=n_confident,
            min_required=_MIN_CONFIDENT_FRAMES,
        )
    summary = track.summarize()
    # summarize() uses the same confidence threshold, so it cannot be None
    # when n_confident > 0; the guard keeps the contract explicit.
    if summary is None:  # pragma: no cover - unreachable by construction
        return inconclusive("hz", _METHOD, "no confident voiced frames", n_frames=n_frames)
    median_hz, mean_confidence = summary
    if median_hz <= f0_min_hz * (1.0 + _BOUNDARY_MEDIAN_REL_TOL) or median_hz >= f0_max_hz * (
        1.0 - _BOUNDARY_MEDIAN_REL_TOL
    ):
        return inconclusive(
            "hz",
            _METHOD,
            "median pinned at the F0 search boundary",
            at_search_boundary=1,
            candidate_f0_hz=float(median_hz),
            n_frames=n_frames,
            n_confident=n_confident,
        )
    return ScalarEstimate(
        value=median_hz,
        unit="hz",
        confidence=mean_confidence,
        status="ok",
        method=_METHOD,
        details={
            "n_frames": n_frames,
            "n_confident": n_confident,
            "voiced_fraction": track.voiced_fraction(),
        },
    )
