"""Synthesis engine: the pipeline that turns a ParamTrack into a waveform.

:func:`synthesize` composes the wave-1 modules exactly as diagrammed in
``docs/SPEC.md``: the track is sampled on the synthesis frame grid, the
glottal source (KLGLOTT88 voiced pulses plus aspiration noise) is rendered at
sample rate, the mix is shaped by the cascade of formant resonators F1..F5,
differentiated by the radiation characteristic, and finally scaled by the
frame-rate ``gain`` parameter. Spectral tilt is applied inside the source
module and is not reapplied here.

Determinism: all stochastic behavior flows from one
``numpy.random.Generator`` seeded from ``seed`` and consumed entirely by
:func:`klattwerk.source.generate_source`, so identical track, config, and
seed give identical output. The result is float64 and deliberately not
normalized -- writers normalize (see :func:`klattwerk.util.write_wav`).
"""

from __future__ import annotations

from typing import cast

import numpy as np

from klattwerk.filters import apply_cascade, radiation
from klattwerk.params import ParamTrack, SynthConfig
from klattwerk.source import generate_source
from klattwerk.util import db_to_lin

__all__ = ["synthesize"]

_DEFAULT_CONFIG = SynthConfig()
"""Default configuration; ``SynthConfig`` is frozen, so one shared instance is safe."""


def _hold_to_samples(frame_values: np.ndarray, hop: int, n_samples: int) -> np.ndarray:
    """Upsample a frame-rate array to sample rate by holding each frame.

    Parameters
    ----------
    frame_values : np.ndarray
        One value per synthesis frame, at least one frame.
    hop : int
        Frame length in samples.
    n_samples : int
        Target length; the repeated array is trimmed, or padded by holding
        its last value, to exactly this length.

    Returns
    -------
    np.ndarray
        Per-sample values, float64, length ``n_samples``.
    """
    out = np.repeat(np.asarray(frame_values, dtype=np.float64), hop)
    if out.size < n_samples:
        out = np.concatenate([out, np.full(n_samples - out.size, out[-1])])
    return out[:n_samples]


def synthesize(
    track: ParamTrack, config: SynthConfig = _DEFAULT_CONFIG, seed: int = 0
) -> np.ndarray:
    """Render a parameter track to a waveform.

    Pipeline: sample ``track`` at ``config.frame_times(track.duration)``;
    generate the glottal source (voiced pulses with spectral tilt already
    applied, plus aspiration noise); sum the two; filter the whole utterance
    through the F1..F5 resonator cascade in a single call (resonator state is
    carried across frame boundaries internally); apply the first-difference
    radiation characteristic; scale by the frame-rate ``gain`` parameter
    mapped through :func:`klattwerk.util.db_to_lin` and held per frame.

    Parameters
    ----------
    track : ParamTrack
        Parameter curves for one utterance.
    config : SynthConfig, optional
        Global synthesis configuration (sample rate and frame length).
    seed : int, optional
        Seed for the ``numpy.random.Generator`` driving all stochastic
        behavior (aspiration noise, jitter, shimmer). Same seed, same output.

    Returns
    -------
    np.ndarray
        Waveform, float64, length exactly ``config.n_samples(track.duration)``,
        not normalized.
    """
    n_samples = config.n_samples(track.duration)
    if n_samples <= 0:
        return np.zeros(0)
    params = track.sample(config.frame_times(track.duration))
    rng = np.random.default_rng(seed)
    source = generate_source(params, config, n_samples, rng)
    mix = source.voiced + source.aspiration
    formants = np.stack([params[f"f{i}"] for i in range(1, 6)], axis=1)
    bandwidths = np.stack([params[f"b{i}"] for i in range(1, 6)], axis=1)
    filtered = radiation(apply_cascade(mix, formants, bandwidths, config))
    gain = _hold_to_samples(np.asarray(db_to_lin(params["gain"])), config.hop, n_samples)
    return cast("np.ndarray", filtered * gain)
