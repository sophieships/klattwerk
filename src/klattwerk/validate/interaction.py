"""Detrended blind-track measures for perturbation interaction validation."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from klattwerk_analysis.result import FrameTrack

__all__ = ["detrended_track", "flutter_line_amplitudes"]


def detrended_track(track: FrameTrack, *, degree: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Return finite confident samples after polynomial baseline removal."""
    mask = np.isfinite(track.values) & (track.confidence >= 0.5)
    times = track.times_s[mask]
    values = track.values[mask]
    if times.size <= degree:
        return times, np.empty(0, dtype=np.float64)
    centered = times - float(np.mean(times))
    coefficients = np.polyfit(centered, values, degree)
    residual = values - np.polyval(coefficients, centered)
    return times, residual


def flutter_line_amplitudes(
    track: FrameTrack, frequencies_hz: Iterable[float] = (4.7, 7.1, 12.7)
) -> dict[float, float]:
    """Measure named flutter lines after target-independent polynomial detrending."""
    times, residual = detrended_track(track)
    frequencies = tuple(float(frequency) for frequency in frequencies_hz)
    if residual.size < 4:
        return {frequency: 0.0 for frequency in frequencies}
    amplitudes: dict[float, float] = {}
    for frequency in frequencies:
        basis = np.exp(-2j * np.pi * frequency * times)
        amplitudes[frequency] = float(2.0 * abs(np.sum(residual * basis)) / residual.size)
    return amplitudes
