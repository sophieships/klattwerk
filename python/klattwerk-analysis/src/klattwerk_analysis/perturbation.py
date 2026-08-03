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

Measurement floor
    Sub-sample boundary and amplitude refinement has a residual error that
    grows with the fraction of signal energy near Nyquist (see
    :mod:`klattwerk_analysis.cycles`); on a perfectly periodic signal that
    residual masquerades as a small perturbation. Each estimate therefore
    records ``measurement_floor_pct`` in its details, an empirical model
    calibrated on constructed, perfectly periodic band-limited pulse
    trains with kernel cutoffs at 0.25/0.5/0.9 of Nyquist (calibrated with
    a 2--3x margin over the residuals observed there):

    - jitter floor % = ``100 * (0.001 + 0.002 * eta) / period_samples``
    - shimmer floor % = ``0.001 + 0.17 * eta``

    where ``eta`` is the track's recorded ``high_band_energy_fraction``
    (spectral energy above half of Nyquist) and ``period_samples`` the
    mean period in samples. A value within ``3x`` its floor cannot be
    distinguished from zero perturbation, so confidence is additionally
    multiplied by ``floor_term = clip(value / (3 * floor), 0, 1)``. When a
    hand-built track lacks the fields needed to evaluate the model, no
    floor is recorded and no discount is applied.

Confidence
    ``confidence = count_term * match_term * floor_term`` where
    ``count_term = min(1, n_diffs / 30)`` — a perturbation mean over fewer
    than ~30 consecutive differences is materially noisier, so confidence
    scales up linearly until then — and
    ``match_term = clip((median match correlation - 0.5) / 0.5, 0, 1)`` —
    the acceptance threshold 0.5 maps to zero confidence and a perfect
    waveform match to one, so additive noise (which depresses every
    cycle-to-cycle correlation) lowers confidence even while the estimate
    itself remains usable — and ``floor_term`` is defined above.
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

#: Jitter-floor model, in samples: base interpolation residual plus the
#: high-band term (see module docstring; empirically calibrated).
_JITTER_FLOOR_BASE_SAMPLES = 0.001
_JITTER_FLOOR_HIGH_BAND_SAMPLES = 0.002

#: Shimmer-floor model, in percent (see module docstring).
_SHIMMER_FLOOR_BASE_PCT = 0.001
_SHIMMER_FLOOR_HIGH_BAND_COEFF = 0.17

#: A value within this multiple of its measurement floor cannot be told
#: apart from zero perturbation; confidence is discounted below it.
_FLOOR_CONFIDENCE_MULTIPLE = 3.0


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
    details: dict[str, float | int | str] = {
        "n_periods": int(periods.size),
        "n_diffs": int(n_diffs),
        "mean_period_s": mean_period,
        "median_match_correlation": median_corr,
    }
    floor = _jitter_floor_pct(cycles, mean_period)
    confidence = _apply_floor(confidence, value, floor, details)
    return ScalarEstimate(
        value=value,
        unit="percent",
        confidence=confidence,
        status="ok",
        method=_JITTER_METHOD,
        details=details,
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
    details: dict[str, float | int | str] = {
        "n_amplitudes": int(amplitudes.size),
        "n_diffs": int(n_diffs),
        "mean_amplitude": mean_amplitude,
        "median_match_correlation": median_corr,
    }
    floor = _shimmer_floor_pct(cycles)
    confidence = _apply_floor(confidence, value, floor, details)
    return ScalarEstimate(
        value=value,
        unit="percent",
        confidence=confidence,
        status="ok",
        method=_SHIMMER_METHOD,
        details=details,
    )


def _require_track(cycles: object) -> None:
    if not isinstance(cycles, CycleTrack):
        raise ValueError(f"cycles must be a CycleTrack, got {type(cycles).__name__}")


def _high_band_fraction(cycles: CycleTrack) -> float | None:
    """The track's recorded high-band energy fraction, if present and sane."""
    eta = cycles.details.get("high_band_energy_fraction")
    if isinstance(eta, bool) or not isinstance(eta, int | float):
        return None
    return min(1.0, max(0.0, float(eta)))


def _jitter_floor_pct(cycles: CycleTrack, mean_period_s: float) -> float | None:
    """Jitter measurement floor per the module docstring, or None."""
    eta = _high_band_fraction(cycles)
    fs = cycles.details.get("sample_rate_hz")
    if eta is None or isinstance(fs, bool) or not isinstance(fs, int | float) or fs <= 0:
        return None
    period_samples = mean_period_s * float(fs)
    if period_samples <= 0.0:
        return None
    floor_samples = _JITTER_FLOOR_BASE_SAMPLES + _JITTER_FLOOR_HIGH_BAND_SAMPLES * eta
    return 100.0 * floor_samples / period_samples


def _shimmer_floor_pct(cycles: CycleTrack) -> float | None:
    """Shimmer measurement floor per the module docstring, or None."""
    eta = _high_band_fraction(cycles)
    if eta is None:
        return None
    return _SHIMMER_FLOOR_BASE_PCT + _SHIMMER_FLOOR_HIGH_BAND_COEFF * eta


def _apply_floor(
    confidence: float, value: float, floor: float | None, details: dict[str, float | int | str]
) -> float:
    """Record the floor and discount confidence for near-floor values.

    A measured perturbation within ``_FLOOR_CONFIDENCE_MULTIPLE`` times its
    floor cannot be distinguished from zero, so confidence scales down
    linearly to zero as the value approaches zero. Tracks without the
    fields needed to evaluate the floor model leave confidence unchanged.
    """
    if floor is None:
        return confidence
    details["measurement_floor_pct"] = float(floor)
    if floor <= 0.0:
        return confidence
    floor_term = min(1.0, max(0.0, value / (_FLOOR_CONFIDENCE_MULTIPLE * floor)))
    details["floor_confidence_term"] = float(floor_term)
    return confidence * floor_term


def _confidence(n_diffs: int, match_correlations: np.ndarray) -> tuple[float, float]:
    """Confidence per the module docstring, plus the median correlation."""
    count_term = min(1.0, n_diffs / _FULL_CONFIDENCE_DIFFS)
    if match_correlations.size == 0:
        return 0.0, 0.0
    median_corr = float(np.median(match_correlations))
    match_term = (median_corr - _CORRELATION_FLOOR) / (1.0 - _CORRELATION_FLOOR)
    match_term = min(1.0, max(0.0, match_term))
    return count_term * match_term, median_corr
