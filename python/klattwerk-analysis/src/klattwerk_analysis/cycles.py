"""Waveform-matched cycle boundaries with sub-sample refinement.

Boundaries are found with the cross-correlation family of methods used by
Praat's ``Sound: To PointProcess (periodic, cc)``: starting from an anchor
placed on the strongest waveform peak, each successive boundary is the lag
that maximizes the zero-mean normalized cross-correlation (ZNCC) between a
template segment and the candidate segment roughly one period away, searched
over a window around the expected period, then refined to sub-sample
precision. Sub-sample refinement is load-bearing for perturbation
measurement: at typical F0 one sample is 0.2--0.5 % of a period, so
integer-sample boundaries would floor the measurable jitter at the same
order as the quantities under test.

Anchor choice
    The anchor is the largest-magnitude sample of the low-passed matching
    copy after the first 5 ms of the signal (the signal contract allows
    filter startup transients in the first few milliseconds). Tracking
    proceeds both backward and forward from the anchor, so leading silence
    or a slow onset costs only the cycles that genuinely fail to match.

Template and search window
    The template spans 60 % of the locally expected period, anchored at the
    current boundary. A template approaching a full period straddles the
    next excitation instant, and under jitter its best-matching lag is then
    a compromise between two adjacent periods — sliding excitation energy
    at the window edges also perturbs the ZNCC normalization — biasing each
    measured period toward the local average and shrinking measured jitter
    (verified empirically against constructed trains with known period
    sequences); 60 % keeps the template strictly inside a single cycle
    while retaining well over a hundred samples of waveform at any F0 in
    the 50--500 Hz contract. Candidate integer lags cover
    ``expected_period * (1 +/- max_jump_pct/100)``; the expected period is
    the F0 prior for the first transition and the last accepted lag after
    that.

Matching low-pass and sub-sample refinement
    Boundary matching runs on a zero-phase low-passed copy of the signal
    (windowed-sinc FIR, cutoff at half of Nyquist). Near-Nyquist signal
    content breaks sub-sample correlation refinement in two ways: the
    correlation main lobe narrows to a couple of samples, so a three-point
    parabola cannot place it, and — measured empirically on constructed
    0.9-Nyquist pulse trains — even the exact continuous-lag ZNCC of an
    integer-anchored windowed template wobbles with sampling phase,
    because the window-edge terms of both covariance and normalization
    are aliased sums of the squared (bandwidth-doubled) signal. All
    periodicity information for the contract's 50--500 Hz F0 range lives
    far below half of Nyquist, and zero-phase filtering delays every cycle
    equally, so matching on the low-passed copy changes no period while
    removing the wobble. The surviving refinement error is then dominated
    by interpolation quality, and the lag is refined on the exact
    continuous-lag ZNCC: the low-passed signal is reconstructed at
    fractionally shifted candidate positions with a Hann-windowed-sinc
    interpolator (the principled reconstructor for sampled band-limited
    data), the full normalized correlation is recomputed on a 1/16-lag
    grid within one lag of the integer peak, and the vertex of a parabola
    through the best fine-grid triplet gives the final position and value.
    Amplitude extrema (measured on the raw signal, see below) are refined
    on the same interpolator.

Acceptance rule
    A transition is accepted iff (a) the correlation peak lies strictly
    inside the search window -- a peak pinned to a window edge means the
    true maximum may lie outside; (b) the refined peak ZNCC is at least
    0.5, comparable to Praat's default voicing threshold, below which the
    periodicity hypothesis is not meaningfully supported; and (c) the
    refined lag stays within [0.5, 2.0] times the prior period, an octave
    guard against slow drift away from the seeded search region. Tracking
    in a direction stops at the first rejected transition, so accepted
    cycles form one contiguous run.

Per-cycle amplitude
    Amplitudes are measured on the RAW signal — absolute levels are part
    of the contract and the matching low-pass exists only to stabilize
    timing. The amplitude of cycle ``k`` is the peak-to-peak value
    (maximum minus minimum) of the band-limited waveform within half a
    local period
    centered on the cycle's left boundary (boundary +/- 37.5 % of the
    cycle's period). Boundaries sit on the excitation's dominant waveform
    peak -- which may be a positive or a negative lobe -- so a window
    centered there captures the whole excitation event of one cycle while
    excluding its neighbors, regardless of waveform polarity; a window
    spanning boundary-to-boundary would straddle the next excitation.
    Interior extrema are refined on the windowed-sinc interpolant (see
    above), and the two window endpoints are evaluated at their exact
    continuous-time positions: clipping the window to the integer grid
    would make the value measured at a non-extremal endpoint wobble with
    sampling phase from cycle to cycle -- up to the local slope times one
    sample -- manufacturing pseudo-shimmer on signals whose true extremum
    lies outside the window (e.g. a pure sine).

Measurement-floor diagnostics
    The residual refinement error grows with the fraction of signal energy
    near Nyquist, where even band-limited interpolation from a finite
    support degrades. ``find_cycles`` therefore records the fraction of
    spectral energy above half the Nyquist frequency
    (``high_band_energy_fraction``) plus the sample rate in ``details`` so
    downstream estimators can derive and report an honest measurement
    floor for their perturbation values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .result import Status

__all__ = ["CycleTrack", "find_cycles"]

#: Startup-transient guard: the anchor search begins after this many seconds.
_STARTUP_GUARD_S = 0.005

#: Template length as a fraction of the locally expected period (see module
#: docstring for why well under a full period).
_TEMPLATE_FRACTION = 0.6

#: Half-width of the per-cycle amplitude window, as a fraction of the local
#: period, centered on the cycle's left boundary.
_AMPLITUDE_HALF_FRACTION = 0.375

#: Minimum refined peak ZNCC for a transition to be accepted.
_MIN_CORRELATION = 0.5

#: Octave guard: accepted lags must stay within these multiples of the prior.
_PERIOD_PRIOR_BOUNDS = (0.5, 2.0)

#: Minimum expected period in samples for tracking to be attempted at all.
_MIN_PERIOD_SAMPLES = 16

#: Minimum number of accepted periods for an "ok" track.
_MIN_PERIODS_OK = 3

#: Half-support of the windowed-sinc interpolator, in samples.
_INTERP_HALF_WIDTH = 12

#: Cutoff of the zero-phase matching low-pass, in cycles per sample
#: (0.25 = half of Nyquist); see the module docstring.
_MATCH_LOWPASS_CUTOFF = 0.25

#: Half-support of the matching low-pass FIR, in samples.
_MATCH_LOWPASS_HALF_WIDTH = 48

#: Fine-grid resolution for band-limited extremum refinement, per sample.
_FINE_STEPS_PER_SAMPLE = 16

#: Fraction of Nyquist above which spectral energy counts as "high band"
#: for the measurement-floor diagnostics.
_HIGH_BAND_START_FRACTION = 0.5


@dataclass(frozen=True, eq=False)
class CycleTrack:
    """Accepted cycle boundaries and per-cycle measures for one signal.

    Parameters
    ----------
    boundary_times_s : numpy.ndarray
        Accepted cycle boundaries in seconds, strictly ascending, with
        sub-sample precision. Boundaries sit on corresponding waveform
        peaks, so consecutive differences are the local periods.
    periods_s : numpy.ndarray
        Local periods, ``len(boundary_times_s) - 1`` entries; entry ``k``
        is ``boundary_times_s[k + 1] - boundary_times_s[k]``.
    amplitudes : numpy.ndarray
        One peak-to-peak amplitude per accepted cycle (same length as
        ``periods_s``): the boundary-centered window and band-limited
        extremum refinement are documented in the module docstring.
    match_correlations : numpy.ndarray
        Refined peak ZNCC of each accepted boundary transition, in
        ``[-1, 1]``, same length as ``periods_s``.
    status : Status
        ``"ok"`` when at least three periods were accepted, otherwise
        ``"inconclusive"`` (silence, noise, too-short input, or too few
        matching cycles). Never ``"failed"``.
    details : dict of str to float, int, or str
        Diagnostics: anchor position, thresholds in force, stop reasons for
        each tracking direction, summary statistics, and the sample rate
        plus high-band energy fraction that feed downstream
        measurement-floor estimates.

    Raises
    ------
    ValueError
        If array lengths are inconsistent, boundaries are not strictly
        ascending, or ``status`` is not ``"ok"``/``"inconclusive"``.
    """

    boundary_times_s: np.ndarray
    periods_s: np.ndarray
    amplitudes: np.ndarray
    match_correlations: np.ndarray
    status: Status
    details: dict[str, float | int | str]

    def __post_init__(self) -> None:
        boundaries = np.array(self.boundary_times_s, dtype=np.float64, copy=True)
        periods = np.array(self.periods_s, dtype=np.float64, copy=True)
        amplitudes = np.array(self.amplitudes, dtype=np.float64, copy=True)
        correlations = np.array(self.match_correlations, dtype=np.float64, copy=True)

        named = (
            ("boundary_times_s", boundaries),
            ("periods_s", periods),
            ("amplitudes", amplitudes),
            ("match_correlations", correlations),
        )
        for name, array in named:
            if array.ndim != 1:
                raise ValueError(f"{name} must be 1-D, got {array.ndim}-D")
        n_cycles = max(boundaries.size - 1, 0)
        for name, array in named[1:]:
            if array.size != n_cycles:
                raise ValueError(
                    f"{name} must have {n_cycles} entries for "
                    f"{boundaries.size} boundaries, got {array.size}"
                )
        if boundaries.size > 1 and not np.all(np.diff(boundaries) > 0.0):
            raise ValueError("boundary_times_s must be strictly ascending")
        if self.status not in ("ok", "inconclusive"):
            raise ValueError(f'status must be "ok" or "inconclusive", got {self.status!r}')
        if not isinstance(self.details, dict):
            raise ValueError(f"details must be a dict, got {type(self.details).__name__}")

        for _, array in named:
            array.flags.writeable = False
        object.__setattr__(self, "boundary_times_s", boundaries)
        object.__setattr__(self, "periods_s", periods)
        object.__setattr__(self, "amplitudes", amplitudes)
        object.__setattr__(self, "match_correlations", correlations)


def find_cycles(
    x: np.ndarray, sample_rate_hz: int, f0_hz: float, *, max_jump_pct: float = 25.0
) -> CycleTrack:
    """Locate cycle boundaries by waveform matching around an F0 prior.

    Parameters
    ----------
    x : numpy.ndarray
        1-D signal, any dtype convertible to ``float64``. Never modified.
    sample_rate_hz : int
        Sample rate in Hz.
    f0_hz : float
        Prior mean F0 estimate (from a separate estimator) used only to
        seed the period search window; boundaries themselves come from
        waveform matching.
    max_jump_pct : float, optional
        Half-width of the lag search window as a percentage of the locally
        expected period, and thus also the maximum accepted period-to-period
        jump. Default ``25.0``; must lie strictly between 0 and 100.

    Returns
    -------
    CycleTrack
        Accepted boundaries, periods, amplitudes, and match correlations.
        Silence, noise-only, non-finite, or too-short input yields an empty
        track with ``status="inconclusive"``; no signal content ever raises.

    Raises
    ------
    ValueError
        Only for malformed arguments: non-1-D ``x``, non-positive
        ``sample_rate_hz``, non-finite or non-positive ``f0_hz``, or
        ``max_jump_pct`` outside ``(0, 100)``.
    """
    signal = np.asarray(x, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError(f"x must be 1-D, got {signal.ndim}-D")
    if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int):
        raise ValueError(f"sample_rate_hz must be an int, got {type(sample_rate_hz).__name__}")
    if sample_rate_hz <= 0:
        raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz}")
    f0 = float(f0_hz)
    if not math.isfinite(f0) or f0 <= 0.0:
        raise ValueError(f"f0_hz must be finite and positive, got {f0_hz!r}")
    jump = float(max_jump_pct)
    if not math.isfinite(jump) or not 0.0 < jump < 100.0:
        raise ValueError(f"max_jump_pct must lie in (0, 100), got {max_jump_pct!r}")

    fs = float(sample_rate_hz)
    period_prior = fs / f0
    if signal.size and not np.all(np.isfinite(signal)):
        return _inconclusive_track("non-finite samples present", f0)
    if period_prior < _MIN_PERIOD_SAMPLES:
        return _inconclusive_track("f0 prior leaves too few samples per period", f0)
    guard = int(round(_STARTUP_GUARD_S * fs))
    # Room for the anchor plus at least ~3 periods of trackable signal.
    if signal.size < guard + int(math.ceil(3.5 * period_prior)):
        return _inconclusive_track("signal too short for cycle tracking", f0)

    matching = _matching_lowpass(signal)
    magnitudes = np.abs(matching[guard:])
    if float(magnitudes.max()) <= 0.0:
        return _inconclusive_track("no energy below the matching low-pass cutoff", f0)
    anchor = guard + int(np.argmax(magnitudes))

    window = jump / 100.0
    back_marks, back_corrs, back_stop = _track(matching, anchor, period_prior, window, -1)
    fwd_marks, fwd_corrs, fwd_stop = _track(matching, anchor, period_prior, window, +1)

    marks = back_marks[::-1] + [float(anchor)] + fwd_marks
    correlations = back_corrs[::-1] + fwd_corrs
    boundary_times = np.asarray(marks, dtype=np.float64) / fs
    periods = np.diff(boundary_times)
    amplitudes = _cycle_amplitudes(signal, marks)

    n_periods = periods.size
    details: dict[str, float | int | str] = {
        "n_boundaries": len(marks),
        "n_periods": int(n_periods),
        "anchor_time_s": anchor / fs,
        "f0_prior_hz": f0,
        "sample_rate_hz": fs,
        "high_band_energy_fraction": _high_band_energy_fraction(signal),
        "search_window_pct": jump,
        "template_fraction": _TEMPLATE_FRACTION,
        "amplitude_half_window_fraction": _AMPLITUDE_HALF_FRACTION,
        "min_correlation": _MIN_CORRELATION,
        "stop_reason_backward": back_stop,
        "stop_reason_forward": fwd_stop,
    }
    if n_periods:
        details["mean_period_s"] = float(np.mean(periods))
        details["median_match_correlation"] = float(np.median(correlations))
        details["min_match_correlation"] = float(np.min(correlations))

    status: Status = "ok" if n_periods >= _MIN_PERIODS_OK else "inconclusive"
    if status == "inconclusive":
        details["reason"] = (
            f"only {n_periods} accepted period(s); at least {_MIN_PERIODS_OK} required"
        )
    return CycleTrack(
        boundary_times_s=boundary_times,
        periods_s=periods,
        amplitudes=amplitudes,
        match_correlations=np.asarray(correlations, dtype=np.float64),
        status=status,
        details=details,
    )


def _inconclusive_track(reason: str, f0_prior_hz: float) -> CycleTrack:
    """Empty track for legal-but-uninformative input, reason on record."""
    empty = np.empty(0, dtype=np.float64)
    return CycleTrack(
        boundary_times_s=empty,
        periods_s=empty,
        amplitudes=empty,
        match_correlations=empty,
        status="inconclusive",
        details={"reason": reason, "f0_prior_hz": float(f0_prior_hz)},
    )


def _track(
    signal: np.ndarray, anchor: int, period_prior: float, window: float, direction: int
) -> tuple[list[float], list[float], str]:
    """Track boundaries from ``anchor`` in one direction.

    Returns the accepted marks (sample positions, sub-sample precise, in
    encounter order), the refined peak ZNCC of each accepted transition,
    and the reason tracking stopped.
    """
    marks: list[float] = []
    correlations: list[float] = []
    expected = period_prior
    position = float(anchor)
    while True:
        start = int(round(position))
        length = max(8, int(round(_TEMPLATE_FRACTION * expected)))
        lag_lo = max(2, int(math.floor(expected * (1.0 - window))))
        lag_hi = int(math.ceil(expected * (1.0 + window)))
        if lag_hi - lag_lo < 3:
            return marks, correlations, "degenerate_search_window"
        # One extra lag on each side so an acceptance-range peak always has
        # integer neighbors, and one further sample of headroom so the
        # fine-grid refinement over +/- one lag stays inside the signal.
        lo_ext, hi_ext = lag_lo - 1, lag_hi + 1
        if direction > 0:
            if start + hi_ext + 1 + length > signal.size:
                return marks, correlations, "end_of_signal"
        elif start - hi_ext - 1 < 0 or start + length > signal.size:
            return marks, correlations, "end_of_signal"

        rho = _zncc_by_lag(signal, start, length, lo_ext, hi_ext, direction)
        peak_index = int(np.argmax(rho))
        lag_int = lo_ext + peak_index
        if lag_int <= lag_lo or lag_int >= lag_hi:
            return marks, correlations, "peak_at_window_edge"
        lag_sub, peak_rho = _refine_lag_zncc(signal, start, length, lag_int, direction)
        if peak_rho < _MIN_CORRELATION:
            return marks, correlations, "low_correlation"
        low, high = _PERIOD_PRIOR_BOUNDS
        if not low * period_prior <= lag_sub <= high * period_prior:
            return marks, correlations, "period_outside_prior_bounds"

        position += direction * lag_sub
        marks.append(position)
        correlations.append(min(1.0, max(-1.0, peak_rho)))
        expected = lag_sub


def _matching_lowpass(signal: np.ndarray) -> np.ndarray:
    """Zero-phase low-passed copy of ``signal`` for boundary matching.

    Blackman-windowed-sinc FIR at ``_MATCH_LOWPASS_CUTOFF`` cycles per
    sample (half of Nyquist), applied by symmetric same-length convolution
    so every cycle is delayed equally and no period is changed; see the
    module docstring for why matching must not see near-Nyquist content.
    """
    half = _MATCH_LOWPASS_HALF_WIDTH
    n = np.arange(-half, half + 1)
    kernel = 2.0 * _MATCH_LOWPASS_CUTOFF * np.sinc(2.0 * _MATCH_LOWPASS_CUTOFF * n)
    kernel *= np.blackman(2 * half + 1)
    kernel /= kernel.sum()
    return np.convolve(signal, kernel, mode="same")


def _zncc_by_lag(
    signal: np.ndarray, start: int, length: int, lag_lo: int, lag_hi: int, direction: int
) -> np.ndarray:
    """Zero-mean NCC between the template at ``start`` and lagged segments.

    The template is ``signal[start : start + length]``; the candidate at lag
    ``tau`` starts at ``start + direction * tau``. Returns one value per
    integer lag, ascending from ``lag_lo`` to ``lag_hi`` inclusive.
    Degenerate (flat) segments yield 0 rather than dividing by zero, so
    silence can never fake a match.
    """
    template = signal[start : start + length]
    template = template - template.mean()
    template_energy = float(template @ template)

    if direction > 0:
        region = signal[start + lag_lo : start + lag_hi + length]
    else:
        region = signal[start - lag_hi : start - lag_lo + length]
    # With a zero-mean template, sum((u - mean u)(v - mean v)) = sum(u_c * v),
    # so a plain sliding dot product gives the covariance term directly.
    covariances = np.correlate(region, template, mode="valid")
    cumulative = np.concatenate(([0.0], np.cumsum(region)))
    cumulative_sq = np.concatenate(([0.0], np.cumsum(region * region)))
    window_sums = cumulative[length:] - cumulative[:-length]
    window_sq = cumulative_sq[length:] - cumulative_sq[:-length]
    window_var = np.maximum(window_sq - window_sums * window_sums / length, 0.0)

    denom = np.sqrt(template_energy * window_var)
    rho = np.zeros_like(covariances)
    np.divide(covariances, denom, out=rho, where=denom > 0.0)
    if direction < 0:
        # Window index ascends as the lag descends; flip to ascending lag.
        rho = rho[::-1]
    return rho


def _refine_lag_zncc(
    signal: np.ndarray, start: int, length: int, lag_center: int, direction: int
) -> tuple[float, float]:
    """Exact continuous-lag ZNCC peak within one lag of ``lag_center``.

    Reconstructs the candidate segment at fractionally shifted positions
    with the windowed-sinc interpolator and recomputes the full normalized
    correlation on a 1/16-lag grid over ``[lag_center - 1, lag_center + 1]``;
    the vertex of a parabola through the best fine-grid triplet gives the
    final ``(lag, correlation)``. Interpolating the signal rather than the
    sampled correlation sequence keeps the normalization exact at every
    fine-grid lag; see the module docstring.
    """
    template = signal[start : start + length]
    template = template - template.mean()
    template_energy = float(template @ template)
    if template_energy <= 0.0:
        return float(lag_center), 0.0

    grid = np.linspace(lag_center - 1.0, lag_center + 1.0, 2 * _FINE_STEPS_PER_SAMPLE + 1)
    sample_offsets = np.arange(length)
    positions = (start + direction * grid)[:, None] + sample_offsets[None, :]
    candidates = _bl_values(signal, positions.ravel()).reshape(grid.size, length)
    sums = candidates.sum(axis=1)
    sq_sums = (candidates * candidates).sum(axis=1)
    variances = np.maximum(sq_sums - sums * sums / length, 0.0)
    covariances = candidates @ template

    denom = np.sqrt(template_energy * variances)
    rho_fine = np.zeros_like(covariances)
    np.divide(covariances, denom, out=rho_fine, where=denom > 0.0)

    best = int(np.argmax(rho_fine))
    if best == 0 or best == rho_fine.size - 1:
        return float(grid[best]), float(rho_fine[best])
    step = grid[1] - grid[0]
    left, center, right = rho_fine[best - 1], rho_fine[best], rho_fine[best + 1]
    curvature = left - 2.0 * center + right
    if curvature == 0.0:
        return float(grid[best]), float(center)
    offset = min(1.0, max(-1.0, 0.5 * (left - right) / curvature))
    value = center - 0.25 * (left - right) * offset
    return float(grid[best] + offset * step), float(value)


def _bl_values(samples: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Band-limited interpolation of ``samples`` at fractional positions.

    Hann-windowed sinc with half-support ``_INTERP_HALF_WIDTH``: the exact
    reconstruction kernel for band-limited sampled data, truncated by a
    smooth window to finite support. At integer positions it returns the
    samples themselves. Support falling outside the array is treated as
    zero, matching how the underlying finite signal is modeled.
    """
    positions = np.asarray(positions, dtype=np.float64)
    base = np.floor(positions).astype(np.int64)
    offsets = np.arange(1 - _INTERP_HALF_WIDTH, _INTERP_HALF_WIDTH + 1)
    indices = base[:, None] + offsets[None, :]
    distances = positions[:, None] - indices
    in_support = np.abs(distances) < _INTERP_HALF_WIDTH
    taper = np.where(
        in_support, 0.5 * (1.0 + np.cos(np.pi * distances / _INTERP_HALF_WIDTH)), 0.0
    )
    valid = (indices >= 0) & (indices < samples.size)
    kernel = np.sinc(distances) * taper * valid
    return (samples[np.clip(indices, 0, samples.size - 1)] * kernel).sum(axis=1)


def _refine_extremum_bl(
    samples: np.ndarray,
    index: int,
    lo: float | None = None,
    hi: float | None = None,
    *,
    find_max: bool,
) -> tuple[float, float]:
    """Refine a sampled extremum on the band-limited interpolant.

    Evaluates the windowed-sinc interpolant on a 1/16-sample grid over at
    most one sample either side of ``index`` (further clamped to
    ``[lo, hi]`` when given), then takes the vertex of a parabola through
    the best fine-grid triplet. Returns ``(position, value)``. Robust
    where a direct 3-point parabola on the integer grid is not: peaks
    whose main lobe spans only a couple of samples (near-Nyquist content).
    """
    grid_lo = max(float(index) - 1.0, 0.0, -np.inf if lo is None else lo)
    grid_hi = min(float(index) + 1.0, float(samples.size - 1), np.inf if hi is None else hi)
    if grid_hi <= grid_lo:
        return float(index), float(samples[index])
    n_steps = max(int(round((grid_hi - grid_lo) * _FINE_STEPS_PER_SAMPLE)), 2)
    grid = np.linspace(grid_lo, grid_hi, n_steps + 1)
    values = _bl_values(samples, grid)
    best = int(np.argmax(values)) if find_max else int(np.argmin(values))
    if best == 0 or best == values.size - 1:
        return float(grid[best]), float(values[best])
    step = grid[1] - grid[0]
    left, center, right = values[best - 1], values[best], values[best + 1]
    denom = left - 2.0 * center + right
    if denom == 0.0:
        return float(grid[best]), float(center)
    offset = min(1.0, max(-1.0, 0.5 * (left - right) / denom))
    value = center - 0.25 * (left - right) * offset
    return float(grid[best] + offset * step), float(value)


def _cycle_amplitudes(signal: np.ndarray, marks: list[float]) -> np.ndarray:
    """Peak-to-peak amplitude of each cycle, boundary-centered window.

    See the module docstring for why the window is centered on the cycle's
    left boundary, why interior extrema are refined on the band-limited
    interpolant, and why the continuous-time window endpoints are evaluated
    exactly rather than clipped to the integer grid.
    """
    amplitudes = np.empty(max(len(marks) - 1, 0), dtype=np.float64)
    for k in range(amplitudes.size):
        span = marks[k + 1] - marks[k]
        left_edge = max(marks[k] - _AMPLITUDE_HALF_FRACTION * span, 0.0)
        right_edge = min(marks[k] + _AMPLITUDE_HALF_FRACTION * span, float(signal.size - 1))
        i0 = int(math.ceil(left_edge))
        i1 = int(math.floor(right_edge))
        if i1 - i0 < 2:
            amplitudes[k] = 0.0
            continue
        segment = signal[i0 : i1 + 1]
        j_max = i0 + int(np.argmax(segment))
        j_min = i0 + int(np.argmin(segment))
        _, v_max = _refine_extremum_bl(signal, j_max, left_edge, right_edge, find_max=True)
        _, v_min = _refine_extremum_bl(signal, j_min, left_edge, right_edge, find_max=False)
        edge_values = _bl_values(signal, np.array([left_edge, right_edge]))
        amplitudes[k] = max(v_max, *edge_values) - min(v_min, *edge_values)
    return amplitudes


def _high_band_energy_fraction(signal: np.ndarray) -> float:
    """Fraction of spectral energy above half the Nyquist frequency.

    Computed over a Hann-windowed chunk of up to 65536 samples from the
    middle of the signal, with the DC bin excluded. This is the signal
    property that drives the residual error of finite-support band-limited
    refinement, and hence the measurement floor recorded by the
    perturbation estimators.
    """
    n = min(signal.size, 1 << 16)
    if n < 8:
        return 0.0
    start = (signal.size - n) // 2
    chunk = signal[start : start + n]
    spectrum = np.abs(np.fft.rfft(chunk * np.hanning(n))) ** 2
    total = float(spectrum[1:].sum())
    if total <= 0.0:
        return 0.0
    cut = int(math.floor(_HIGH_BAND_START_FRACTION * (spectrum.size - 1)))
    return float(spectrum[max(cut, 1) :].sum() / total)
