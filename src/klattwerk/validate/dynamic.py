"""Target-blind dynamic tracks and post-analysis trajectory comparisons."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from klattwerk.spec.model import Trajectory
from klattwerk_analysis.audio import load_wav
from klattwerk_analysis.f0 import track_f0
from klattwerk_analysis.formants import estimate_formants

from .profile import ValidationProfile

__all__ = [
    "DynamicTracks",
    "TrajectoryError",
    "blind_tracks_from_wav",
    "click_ratio_at_knots",
    "count_identity_swaps",
    "latency_corrected_rmse",
]

_MAX_FRAME_JUMP_RATIO = 1.35


@dataclass(frozen=True, slots=True)
class DynamicTracks:
    """Target-blind F0 and formant tracks extracted on fixed analysis grids."""

    f0_times_s: np.ndarray
    f0_hz: np.ndarray
    f0_confidence: np.ndarray
    formant_times_s: np.ndarray
    formants_hz: np.ndarray
    formant_confidence: np.ndarray


@dataclass(frozen=True, slots=True)
class TrajectoryError:
    """Best fixed-latency alignment and RMSE for one observed track."""

    lag_s: float
    rmse: float
    n_observations: int


def blind_tracks_from_wav(
    wav_path: str | Path,
    profile: ValidationProfile,
    *,
    formant_window_s: float = 0.30,
    formant_hop_s: float = 0.10,
) -> DynamicTracks:
    """Extract tracks without accepting target values or target-shaped settings."""
    audio = load_wav(wav_path)
    settings = profile.analysis_profile()
    f0 = track_f0(
        audio.samples,
        audio.sample_rate_hz,
        f0_min_hz=settings.f0_min_hz,
        f0_max_hz=settings.f0_max_hz,
    )
    window = max(1, int(round(formant_window_s * audio.sample_rate_hz)))
    hop = max(1, int(round(formant_hop_s * audio.sample_rate_hz)))
    starts = range(0, max(0, audio.samples.size - window + 1), hop)
    formant_times: list[float] = []
    rows: list[list[float]] = []
    confidences: list[list[float]] = []
    for start in starts:
        segment = audio.samples[start : start + window]
        result = estimate_formants(
            segment,
            audio.sample_rate_hz,
            n_formants=settings.n_formants,
            ceiling_hz=settings.formant_ceiling_hz,
            f0_hz=None,
        )
        formant_times.append((start + 0.5 * window) / audio.sample_rate_hz)
        rows.append(
            [
                np.nan if estimate.value is None else float(estimate.value)
                for estimate in result.frequencies
            ]
        )
        confidences.append([float(estimate.confidence) for estimate in result.frequencies])
    width = settings.n_formants
    values = np.asarray(rows, dtype=np.float64).reshape((-1, width))
    confidence = np.asarray(confidences, dtype=np.float64).reshape((-1, width))
    values, confidence = _reject_slot_jumps(values, confidence)
    return DynamicTracks(
        f0_times_s=f0.times_s,
        f0_hz=f0.values,
        f0_confidence=f0.confidence,
        formant_times_s=np.asarray(formant_times, dtype=np.float64),
        formants_hz=values,
        formant_confidence=confidence,
    )


def _reject_slot_jumps(
    formants_hz: np.ndarray, confidence: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Demote abrupt slot changes without consulting any target trajectory."""
    values = np.array(formants_hz, dtype=np.float64, copy=True)
    support = np.array(confidence, dtype=np.float64, copy=True)
    for slot in range(values.shape[1]):
        previous: float | None = None
        for frame in range(values.shape[0]):
            value = values[frame, slot]
            if not np.isfinite(value):
                continue
            if previous is not None:
                ratio = max(value / previous, previous / value)
                if ratio > _MAX_FRAME_JUMP_RATIO:
                    values[frame, slot] = np.nan
                    support[frame, slot] = 0.0
                    continue
            previous = float(value)
    return values, support


def latency_corrected_rmse(
    times_s: np.ndarray,
    observed: np.ndarray,
    target: Trajectory,
    *,
    max_lag_s: float = 0.20,
    lag_step_s: float = 0.005,
    minimum_observations: int = 3,
) -> TrajectoryError | None:
    """Compare a completed track after a bounded, parameter-free latency search."""
    times = np.asarray(times_s, dtype=np.float64)
    values = np.asarray(observed, dtype=np.float64)
    mask = np.isfinite(times) & np.isfinite(values)
    if np.count_nonzero(mask) < minimum_observations:
        return None
    valid_times = times[mask]
    valid_values = values[mask]
    lags = np.arange(-max_lag_s, max_lag_s + 0.5 * lag_step_s, lag_step_s)
    best: TrajectoryError | None = None
    for lag in lags:
        expected = target.evaluate(valid_times - lag)
        rmse = float(np.sqrt(np.mean(np.square(valid_values - expected))))
        candidate = TrajectoryError(float(lag), rmse, int(valid_values.size))
        if best is None or candidate.rmse < best.rmse:
            best = candidate
    return best


def count_identity_swaps(formants_hz: np.ndarray) -> int:
    """Count frames whose simultaneously observed formants are not ascending."""
    values = np.asarray(formants_hz, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("formants_hz must have shape (frames, slots)")
    swaps = 0
    for row in values:
        finite = row[np.isfinite(row)]
        if finite.size > 1 and np.any(np.diff(finite) <= 0.0):
            swaps += 1
    return swaps


def click_ratio_at_knots(
    waveform: np.ndarray, sample_rate_hz: int, knot_times_s: list[float], *, radius_s: float = 0.01
) -> float:
    """Return knot-local first-difference peak over the global robust difference floor."""
    samples = np.asarray(waveform, dtype=np.float64)
    differences = np.abs(np.diff(samples))
    if differences.size == 0:
        return 0.0
    reference = float(np.percentile(differences, 99.5))
    if reference == 0.0:
        return 0.0
    radius = max(1, int(round(radius_s * sample_rate_hz)))
    local_peak = 0.0
    for time_s in knot_times_s:
        center = int(round(time_s * sample_rate_hz))
        lo = max(0, center - radius)
        hi = min(differences.size, center + radius)
        if hi > lo:
            local_peak = max(local_peak, float(np.max(differences[lo:hi])))
    return local_peak / reference
