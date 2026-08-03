"""Local jitter and shimmer estimators over an accepted cycle track.

Both estimators implement Praat's "local" definitions exactly:

- local jitter %  = 100 * mean_{k>=1} |T_k - T_{k-1}| / mean_k T_k over the
  accepted consecutive periods ``T_k``;
- local shimmer % = 100 * mean_{k>=1} |A_k - A_{k-1}| / mean_k A_k over the
  accepted consecutive per-cycle amplitudes ``A_k`` (peak-to-peak, as
  documented in :mod:`klattwerk_analysis.cycles`).

Because the cycle detector only ever yields one contiguous run of accepted
cycles, every consecutive pair in the track is a genuine adjacent pair and
the formulas apply directly.

Confidence
    ``confidence = count_term * match_term`` where
    ``count_term = min(1, n_diffs / 30)`` — a perturbation mean over fewer
    than ~30 consecutive differences is materially noisier, so confidence
    scales up linearly until then — and
    ``match_term = clip((median match correlation - 0.5) / 0.5, 0, 1)`` —
    the acceptance threshold 0.5 maps to zero confidence and a perfect
    waveform match to one, so additive noise (which depresses every
    cycle-to-cycle correlation) lowers confidence even while the estimate
    itself remains usable.
"""

from __future__ import annotations

import numpy as np

from .cycles import CycleTrack
from .result import ScalarEstimate, inconclusive

__all__ = ["local_jitter_pct", "local_shimmer_pct"]

_JITTER_METHOD = "praat-local-jitter-v1"
_SHIMMER_METHOD = "praat-local-shimmer-v1"

#: Number of consecutive differences at which count confidence saturates.
_FULL_CONFIDENCE_DIFFS = 30

#: Correlation mapped to zero confidence; equals the cycle-acceptance floor.
_CORRELATION_FLOOR = 0.5

#: Minimum accepted periods for a jitter estimate.
_MIN_PERIODS = 3

#: Minimum accepted amplitudes for a shimmer estimate.
_MIN_AMPLITUDES = 2


def local_jitter_pct(cycles: CycleTrack) -> ScalarEstimate:
    """Praat local jitter over the accepted consecutive periods.

    Parameters
    ----------
    cycles : CycleTrack
        Output of :func:`klattwerk_analysis.cycles.find_cycles`.

    Returns
    -------
    ScalarEstimate
        Unit ``"percent"``; ``status="inconclusive"`` (never an exception)
        when the track itself is inconclusive or fewer than 3 periods were
        accepted.

    Raises
    ------
    ValueError
        If ``cycles`` is not a :class:`CycleTrack`.
    """
    _require_track(cycles)
    if cycles.status != "ok":
        return inconclusive(
            "percent",
            _JITTER_METHOD,
            "cycle track is inconclusive",
            track_reason=str(cycles.details.get("reason", "unspecified")),
        )
    periods = cycles.periods_s
    if periods.size < _MIN_PERIODS:
        return inconclusive(
            "percent",
            _JITTER_METHOD,
            f"fewer than {_MIN_PERIODS} accepted periods",
            n_periods=int(periods.size),
        )
    mean_period = float(np.mean(periods))
    if mean_period <= 0.0:
        return inconclusive("percent", _JITTER_METHOD, "non-positive mean period")

    n_diffs = periods.size - 1
    value = 100.0 * float(np.mean(np.abs(np.diff(periods)))) / mean_period
    confidence, median_corr = _confidence(n_diffs, cycles.match_correlations)
    return ScalarEstimate(
        value=value,
        unit="percent",
        confidence=confidence,
        status="ok",
        method=_JITTER_METHOD,
        details={
            "n_periods": int(periods.size),
            "n_diffs": int(n_diffs),
            "mean_period_s": mean_period,
            "median_match_correlation": median_corr,
        },
    )


def local_shimmer_pct(cycles: CycleTrack) -> ScalarEstimate:
    """Praat local shimmer over the accepted consecutive cycle amplitudes.

    Parameters
    ----------
    cycles : CycleTrack
        Output of :func:`klattwerk_analysis.cycles.find_cycles`; amplitudes
        are its documented per-cycle peak-to-peak measure.

    Returns
    -------
    ScalarEstimate
        Unit ``"percent"``; ``status="inconclusive"`` (never an exception)
        when the track itself is inconclusive, fewer than 2 amplitudes were
        accepted, or the mean amplitude is not positive.

    Raises
    ------
    ValueError
        If ``cycles`` is not a :class:`CycleTrack`.
    """
    _require_track(cycles)
    if cycles.status != "ok":
        return inconclusive(
            "percent",
            _SHIMMER_METHOD,
            "cycle track is inconclusive",
            track_reason=str(cycles.details.get("reason", "unspecified")),
        )
    amplitudes = cycles.amplitudes
    if amplitudes.size < _MIN_AMPLITUDES:
        return inconclusive(
            "percent",
            _SHIMMER_METHOD,
            f"fewer than {_MIN_AMPLITUDES} accepted cycle amplitudes",
            n_amplitudes=int(amplitudes.size),
        )
    mean_amplitude = float(np.mean(amplitudes))
    if mean_amplitude <= 0.0:
        return inconclusive(
            "percent",
            _SHIMMER_METHOD,
            "non-positive mean amplitude",
            mean_amplitude=mean_amplitude,
        )

    n_diffs = amplitudes.size - 1
    value = 100.0 * float(np.mean(np.abs(np.diff(amplitudes)))) / mean_amplitude
    confidence, median_corr = _confidence(n_diffs, cycles.match_correlations)
    return ScalarEstimate(
        value=value,
        unit="percent",
        confidence=confidence,
        status="ok",
        method=_SHIMMER_METHOD,
        details={
            "n_amplitudes": int(amplitudes.size),
            "n_diffs": int(n_diffs),
            "mean_amplitude": mean_amplitude,
            "median_match_correlation": median_corr,
        },
    )


def _require_track(cycles: object) -> None:
    if not isinstance(cycles, CycleTrack):
        raise ValueError(f"cycles must be a CycleTrack, got {type(cycles).__name__}")


def _confidence(n_diffs: int, match_correlations: np.ndarray) -> tuple[float, float]:
    """Confidence per the module docstring, plus the median correlation."""
    count_term = min(1.0, n_diffs / _FULL_CONFIDENCE_DIFFS)
    if match_correlations.size == 0:
        return 0.0, 0.0
    median_corr = float(np.median(match_correlations))
    match_term = (median_corr - _CORRELATION_FLOOR) / (1.0 - _CORRELATION_FLOOR)
    match_term = min(1.0, max(0.0, match_term))
    return count_term * match_term, median_corr
