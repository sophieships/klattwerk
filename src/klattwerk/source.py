"""Glottal source generation: KLGLOTT88 voiced pulses plus aspiration noise.

The voiced source follows the KLGLOTT88 polynomial flow model (Klatt & Klatt
1990): over the open phase ``tau in [0, OQ * T0]`` the glottal flow is
``Ug(tau) = a * tau**2 - b * tau**3`` with ``a = b * Te`` so the flow is zero
at both ends of the open phase; the emitted signal is the flow *derivative*,
whose negative peak at glottal closure is the main excitation, and the closed
phase is zero. Generation is period-synchronous: time is walked one period at
a time, reading frame-rate parameters at each period start. Flutter is the
deterministic slow sine drift of Klatt & Klatt (1990); jitter and shimmer are
per-period Gaussian perturbations of period and amplitude. Spectral tilt is a
one-pole low-pass calibrated so its attenuation at 3 kHz equals ``tl`` dB,
recalibrated per frame with filter state carried across frame boundaries.

Determinism: all randomness flows through the injected
``numpy.random.Generator`` with a fixed draw order — ``n_samples`` Gaussian
variates for aspiration noise first, then two variates (jitter, shimmer) per
realized voiced period — so identical seed and parameters give identical
output.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np
from scipy import signal

from klattwerk.params import SynthConfig
from klattwerk.util import db_to_lin

__all__ = ["SourceResult", "generate_source"]

_TILT_REF_HZ = 3000.0
"""Frequency at which ``tl`` dB of attenuation is calibrated."""

_FLUTTER_RATES_HZ = (12.7, 7.1, 4.7)
"""Sine frequencies of the Klatt & Klatt (1990) flutter drift."""

_ASPIRATION_TILT_DB = 6.0
"""Fixed mild low-pass on aspiration noise: dB attenuation at 3 kHz."""

_MIN_F0_HZ = 20.0
"""Fundamental frequencies below this are treated as unvoiced."""

_OQ_LIMITS = (0.05, 0.95)
"""Open quotient is clipped to this range to keep pulses well-formed."""


@dataclass
class SourceResult:
    """Output of :func:`generate_source`.

    Attributes
    ----------
    voiced : np.ndarray
        Flow-derivative pulse train with spectral tilt applied, length
        ``n_samples``.
    aspiration : np.ndarray
        AH-scaled, mildly low-passed Gaussian noise, length ``n_samples``.
    periods : np.ndarray
        Realized period durations in seconds (diagnostics).
    """

    voiced: np.ndarray
    aspiration: np.ndarray
    periods: np.ndarray


def _tilt_pole(tl_db: float, sample_rate: int) -> float:
    """Pole of a one-pole low-pass with ``tl_db`` dB attenuation at 3 kHz.

    The filter is ``H(z) = (1 - c) / (1 - c * z**-1)`` (unity DC gain), whose
    squared magnitude at angular frequency ``w`` is
    ``(1 - c)**2 / (1 - 2 c cos(w) + c**2)``. Setting that equal to the
    target power ratio ``g2 = 10**(-tl_db / 10)`` at ``w = 2 pi 3000 / sr``
    gives the quadratic ``(1 - g2) c**2 - 2 (1 - g2 cos w) c + (1 - g2) = 0``
    whose stable root in ``[0, 1)`` is returned.

    Parameters
    ----------
    tl_db : float
        Desired attenuation in dB at 3 kHz; ``<= 0`` returns 0 (identity).
    sample_rate : int
        Sample rate in Hz.

    Returns
    -------
    float
        Pole coefficient ``c`` in ``[0, 1)``.
    """
    if tl_db <= 0.0:
        return 0.0
    g2 = 10.0 ** (-tl_db / 10.0)
    w = 2.0 * np.pi * _TILT_REF_HZ / sample_rate
    p = 1.0 - g2
    q = 1.0 - g2 * np.cos(w)
    return float((q - np.sqrt(q * q - p * p)) / p)


def _flutter_delta(t: float, f0: float, flutter: float) -> float:
    """Slow quasi-random F0 drift in Hz per Klatt & Klatt (1990).

    ``flutter`` in [0, 1] maps to Klatt's FL percentage as
    ``FL = 100 * flutter``, so the published formula
    ``(FL / 50) * (F0 / 100) * sum(sin(2 pi rate t))`` becomes
    ``2 * flutter * (f0 / 100) * sum(...)``.

    Parameters
    ----------
    t : float
        Absolute time in seconds (period start).
    f0 : float
        Nominal fundamental frequency in Hz.
    flutter : float
        Flutter amount in [0, 1].

    Returns
    -------
    float
        F0 deviation in Hz.
    """
    drift = sum(np.sin(2.0 * np.pi * rate * t) for rate in _FLUTTER_RATES_HZ)
    return 2.0 * flutter * (f0 / 100.0) * float(drift)


def _apply_tilt(x: np.ndarray, tl: np.ndarray, config: SynthConfig) -> np.ndarray:
    """Apply the frame-varying spectral-tilt low-pass to ``x``.

    The pole is recalibrated per frame (piecewise-constant ``tl``) and the
    single filter state (previous output sample) is carried across frame
    boundaries so constant ``tl`` matches a one-shot filter exactly.

    Parameters
    ----------
    x : np.ndarray
        Untilted voiced source.
    tl : np.ndarray
        Frame-rate tilt values in dB at 3 kHz.
    config : SynthConfig
        Global synthesis configuration.

    Returns
    -------
    np.ndarray
        Tilted signal, same length as ``x``.
    """
    if x.size == 0 or not np.any(tl > 0.0):
        return x.copy()
    sr = config.sample_rate
    if np.ptp(tl) == 0.0:
        c = _tilt_pole(float(tl[0]), sr)
        return signal.lfilter([1.0 - c], [1.0, -c], x)
    hop = config.hop
    n_frames = tl.size
    y = np.empty_like(x)
    state = 0.0
    for start in range(0, x.size, hop):
        frame = min(start // hop, n_frames - 1)
        c = _tilt_pole(float(tl[frame]), sr)
        chunk, _ = signal.lfilter(
            [1.0 - c], [1.0, -c], x[start : start + hop], zi=np.array([c * state])
        )
        y[start : start + hop] = chunk
        state = float(chunk[-1])
    return y


def _voiced_pulses(
    params: dict[str, np.ndarray],
    config: SynthConfig,
    n_samples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Render the untilted KLGLOTT88 flow-derivative pulse train.

    Walks time period by period. Each period reads ``f0``, ``oq``, ``av``,
    ``flutter``, ``jitter``, and ``shimmer`` from the frame containing the
    period start. With ``Te = OQ * T`` the flow is
    ``Ug(tau) = (A / Te**2) * tau**2 * (Te - tau)`` and the emitted
    derivative is ``A * tau * (2 Te - 3 tau) / Te**2``, which reaches its
    negative extremum ``-A`` exactly at closure, so the per-period excitation
    peak is ``A = db_to_lin(av)`` times the shimmer factor.

    Parameters
    ----------
    params : dict[str, np.ndarray]
        Frame-rate parameter arrays.
    config : SynthConfig
        Global synthesis configuration.
    n_samples : int
        Number of output samples.
    rng : np.random.Generator
        Source of the per-period jitter/shimmer draws.

    Returns
    -------
    voiced : np.ndarray
        Untilted pulse train, length ``n_samples``.
    periods : np.ndarray
        Realized period durations in seconds.
    """
    sr = config.sample_rate
    hop = config.hop
    n_frames = params["f0"].size
    voiced = np.zeros(n_samples)
    periods: list[float] = []
    duration = n_samples / sr
    t = 0.0
    while t < duration:
        frame = min(int(t * sr / hop), n_frames - 1)
        f0 = float(params["f0"][frame])
        flutter = float(params["flutter"][frame])
        if f0 >= _MIN_F0_HZ and flutter > 0.0:
            f0 += _flutter_delta(t, f0, flutter)
        if f0 < _MIN_F0_HZ:
            t += hop / sr  # unvoiced here: advance one frame and re-test
            continue
        jitter_z, shimmer_z = rng.standard_normal(2)
        jitter = float(params["jitter"][frame])
        period = (1.0 / f0) * (1.0 + jitter / 100.0 * jitter_z)
        period = max(period, 2.0 / sr)
        shimmer = float(params["shimmer"][frame])
        amp = db_to_lin(float(params["av"][frame]))
        amp = max(amp * (1.0 + shimmer / 100.0 * shimmer_z), 0.0)
        oq = float(np.clip(params["oq"][frame], *_OQ_LIMITS))
        te = oq * period
        start = ceil(t * sr)
        stop = min(ceil((t + period) * sr), n_samples)
        if amp > 0.0 and stop > start:
            tau = np.arange(start, stop, dtype=np.float64) / sr - t
            pulse = np.zeros(stop - start)
            in_open = tau < te
            tau_open = tau[in_open]
            pulse[in_open] = amp * tau_open * (2.0 * te - 3.0 * tau_open) / (te * te)
            voiced[start:stop] = pulse
        periods.append(period)
        t += period
    return voiced, np.asarray(periods)


def _aspiration_noise(
    params: dict[str, np.ndarray],
    config: SynthConfig,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """AH-scaled, mildly low-passed Gaussian noise.

    Unit-variance Gaussian noise is passed through a fixed one-pole low-pass
    (:data:`_ASPIRATION_TILT_DB` dB down at 3 kHz — a voiceless breath
    spectrum), then scaled per frame by ``db_to_lin(ah)``, which gates
    ``ah <= 0`` to exact zeros.

    Parameters
    ----------
    params : dict[str, np.ndarray]
        Frame-rate parameter arrays.
    config : SynthConfig
        Global synthesis configuration.
    n_samples : int
        Number of output samples.
    rng : np.random.Generator
        Source of the noise (consumes exactly ``n_samples`` variates).

    Returns
    -------
    np.ndarray
        Aspiration signal, length ``n_samples``.
    """
    noise = rng.standard_normal(n_samples)
    c = _tilt_pole(_ASPIRATION_TILT_DB, config.sample_rate)
    noise = signal.lfilter([1.0 - c], [1.0, -c], noise)
    gain = np.repeat(np.asarray(db_to_lin(params["ah"]), dtype=np.float64), config.hop)
    if gain.size < n_samples:
        gain = np.concatenate([gain, np.full(n_samples - gain.size, gain[-1])])
    return noise * gain[:n_samples]


def generate_source(
    params: dict[str, np.ndarray],
    config: SynthConfig,
    n_samples: int,
    rng: np.random.Generator,
) -> SourceResult:
    """Generate the glottal source: voiced pulse train plus aspiration noise.

    Parameters
    ----------
    params : dict[str, np.ndarray]
        Frame-rate parameter arrays from
        :meth:`klattwerk.params.ParamTrack.sample`.
    config : SynthConfig
        Global synthesis configuration.
    n_samples : int
        Number of output samples to render.
    rng : np.random.Generator
        Source of all randomness; identical seed and parameters give
        identical output.

    Returns
    -------
    SourceResult
        Voiced source (tilt applied), aspiration noise, and realized period
        durations.
    """
    if n_samples <= 0 or params["f0"].size == 0:
        empty = np.zeros(max(n_samples, 0))
        return SourceResult(voiced=empty, aspiration=empty.copy(), periods=np.zeros(0))
    aspiration = _aspiration_noise(params, config, n_samples, rng)
    voiced, periods = _voiced_pulses(params, config, n_samples, rng)
    voiced = _apply_tilt(voiced, np.asarray(params["tl"], dtype=np.float64), config)
    return SourceResult(voiced=voiced, aspiration=aspiration, periods=periods)
