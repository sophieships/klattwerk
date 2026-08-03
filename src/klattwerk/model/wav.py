"""Float32 WAV export and level metrics (model-v1 §16.1–§16.3).

The reference artifact is a 32-bit floating-point mono WAV at the base rate (§16.2). The
encoder is hand-rolled RIFF — ``WAVE_FORMAT_IEEE_FLOAT`` with the ``fact`` chunk the
non-PCM format requires — so the byte stream is fully owned by this module: no library's
header conventions can drift under a manifest whose ``wav_sha256`` binds these exact
bytes. The only lossy step is the declared float64 → float32 sample conversion
(round-to-nearest); no dither, no normalization, no fade, no sample-value change of any
kind (§16.1). Optional PCM export with dither would be a named, versioned post-process —
it does not exist in this module.

Level metrics are computed on the float64 waveform the model produced, not on the float32
export, because they describe the render, and the export quantization is the writer's own
declared step.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["LevelMetrics", "encode_float32_wav", "level_metrics", "write_float32_wav"]

#: RIFF format tag for IEEE-754 float samples.
_WAVE_FORMAT_IEEE_FLOAT: int = 0x0003

#: §16.3 steady-state margin rule: ``d = min(0.2 s, 0.2 * duration_s)``.
_STEADY_STATE_MAX_MARGIN_S: float = 0.2
_STEADY_STATE_MARGIN_FRACTION: float = 0.2


@dataclass(frozen=True, slots=True)
class LevelMetrics:
    """Level and integrity metrics of a rendered waveform (model-v1 §16.3).

    Attributes
    ----------
    peak
        Maximum ``|sample|`` over the full render, linear amplitude.
    rms_full
        Root-mean-square over the full render.
    rms_steady_state
        Root-mean-square over ``steady_state_region_s``.
    steady_state_region_s
        ``[d, duration_s - d]`` with ``d = min(0.2 s, 0.2 * duration_s)`` — the model
        default, a manifest convenience only; validation profiles own their own
        analysis regions and must state them independently (§16.3).
    dc_offset
        Mean sample value over the full render.
    clipped_sample_count
        Samples with ``|sample| > 1.0``. Must be 0 under ``headroom_policy: error``.
    nonfinite_sample_count
        NaN/Inf samples; nonzero is always a failure (§16.3). Counted honestly here
        even though the render path already refuses nonfinite output.
    """

    peak: float
    rms_full: float
    rms_steady_state: float
    steady_state_region_s: tuple[float, float]
    dc_offset: float
    clipped_sample_count: int
    nonfinite_sample_count: int


def level_metrics(
    waveform: np.ndarray, sample_rate_hz: int, duration_s: float
) -> LevelMetrics:
    """Compute the §16.3 level metrics of a rendered waveform.

    Parameters
    ----------
    waveform
        The rendered float64 signal, one-dimensional, ``N_out`` samples.
    sample_rate_hz
        Base sample rate in Hz (sample ``n`` sits at ``n / fs``).
    duration_s
        The *logical* render duration the steady-state rule is defined on — the
        specified value, never ``N_out / fs`` (§3.2).

    Returns
    -------
    LevelMetrics
        All metrics over the given waveform. The steady-state region always has
        positive length (``d <= 0.2 * duration_s`` leaves at least ``0.6 * duration_s``).
    """
    x = np.asarray(waveform, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise TypeError(f"waveform must be one-dimensional and nonempty; got shape {x.shape}")
    margin_s = min(_STEADY_STATE_MAX_MARGIN_S, _STEADY_STATE_MARGIN_FRACTION * duration_s)
    region = (margin_s, float(duration_s) - margin_s)
    times_s = np.arange(x.size, dtype=np.float64) / float(sample_rate_hz)
    in_region = (times_s >= region[0]) & (times_s <= region[1])
    steady = x[in_region]
    finite = np.isfinite(x)
    abs_finite = np.abs(x[finite])
    return LevelMetrics(
        peak=float(np.max(abs_finite)) if abs_finite.size else 0.0,
        rms_full=float(np.sqrt(np.mean(np.square(x)))),
        rms_steady_state=(
            float(np.sqrt(np.mean(np.square(steady)))) if steady.size else 0.0
        ),
        steady_state_region_s=region,
        dc_offset=float(np.mean(x)),
        clipped_sample_count=int(np.count_nonzero(abs_finite > 1.0)),
        nonfinite_sample_count=int(x.size - int(np.count_nonzero(finite))),
    )


def encode_float32_wav(samples: np.ndarray, sample_rate_hz: int) -> bytes:
    """Encode samples as a 32-bit float mono WAV byte stream (model-v1 §16.2).

    Layout, fully owned by this function so the bytes are manifest-stable:

    .. code-block:: text

        RIFF <size> WAVE
          fmt  (16 bytes): tag 3 (IEEE float), 1 channel, fs, fs*4, block 4, 32 bits
          fact ( 4 bytes): sample count (required convention for non-PCM formats)
          data (4N bytes): little-endian float32 samples

    The float64 → float32 conversion (round-to-nearest) is the export's only lossy
    step and is declared, not hidden; sample values are otherwise untouched — values
    beyond full scale are written as they are (§16.1: policies report, never repair).

    Parameters
    ----------
    samples
        The waveform, one-dimensional; converted to float32 for the data chunk.
    sample_rate_hz
        Sample rate written to the header, in Hz.

    Returns
    -------
    bytes
        The complete WAV file contents.
    """
    x = np.asarray(samples)
    if x.ndim != 1 or x.size == 0:
        raise TypeError(f"samples must be one-dimensional and nonempty; got shape {x.shape}")
    data = x.astype("<f4").tobytes()
    fs = int(sample_rate_hz)
    byte_rate = fs * 4
    fmt = struct.pack("<HHIIHH", _WAVE_FORMAT_IEEE_FLOAT, 1, fs, byte_rate, 4, 32)
    fact = struct.pack("<I", x.size)
    chunks = (
        b"fmt " + struct.pack("<I", len(fmt)) + fmt,
        b"fact" + struct.pack("<I", len(fact)) + fact,
        b"data" + struct.pack("<I", len(data)) + data,
    )
    body = b"WAVE" + b"".join(chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def write_float32_wav(path: str | Path, samples: np.ndarray, sample_rate_hz: int) -> bytes:
    """Write the §16.2 reference WAV and return the exact bytes written.

    Returning the bytes lets the caller hash precisely what landed on disk
    (``wav_sha256`` in the manifest) without a read-back race.

    Parameters
    ----------
    path
        Destination file path; parent directory must exist.
    samples
        The waveform, one-dimensional.
    sample_rate_hz
        Sample rate in Hz.

    Returns
    -------
    bytes
        The complete file contents, byte-identical to what was written.
    """
    payload = encode_float32_wav(samples, sample_rate_hz)
    Path(path).write_bytes(payload)
    return payload
