"""WAV loading and signal integrity reporting.

The analyzer's inputs are mono WAV files carrying synthetic voice-like audio
in which absolute levels are meaningful: no normalization is applied anywhere
in the producing chain, so samples may legitimately exceed ``|1.0|``. Loading
therefore never rescales, clips, or otherwise repairs the signal — integrity
problems are *reported*, and the samples pass through untouched.

Two failure classes are kept strictly apart:

- Malformed inputs (unreadable file, wrong channel count) raise exceptions:
  the caller handed us something outside the contract.
- Signal-content findings (clipping-range samples, DC offset, even non-finite
  samples) are recorded in an :class:`IntegrityReport`, because a legal file
  with troubling content is an analysis result, not a caller error.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .result import Status

__all__ = ["IntegrityReport", "LoadedAudio", "integrity_report", "load_wav"]


@dataclass(frozen=True, eq=False)
class LoadedAudio:
    """A decoded mono signal and its native sample rate.

    Parameters
    ----------
    samples : numpy.ndarray
        1-D ``float64`` samples exactly as decoded — never normalized,
        clipped, or resampled.
    sample_rate_hz : int
        Sample rate of the file, in Hz. Kept alongside the samples because
        no resampling is performed: every time-domain quantity downstream
        must be derived from this rate.

    Raises
    ------
    ValueError
        If ``samples`` is not 1-D or ``sample_rate_hz`` is not positive.

    Notes
    -----
    Samples are copied to ``float64`` and marked read-only so no downstream
    stage can silently "repair" the signal in place. Equality comparison is
    disabled (``eq=False``) because element-wise array comparison has no
    single truth value.
    """

    samples: np.ndarray
    sample_rate_hz: int

    def __post_init__(self) -> None:
        samples = np.array(self.samples, dtype=np.float64, copy=True)
        if samples.ndim != 1:
            raise ValueError(f"samples must be 1-D, got {samples.ndim}-D")
        if not isinstance(self.sample_rate_hz, int) or isinstance(self.sample_rate_hz, bool):
            raise ValueError(
                f"sample_rate_hz must be an int, got {type(self.sample_rate_hz).__name__}"
            )
        if self.sample_rate_hz <= 0:
            raise ValueError(f"sample_rate_hz must be positive, got {self.sample_rate_hz}")
        samples.flags.writeable = False
        object.__setattr__(self, "samples", samples)


@dataclass(frozen=True)
class IntegrityReport:
    """Descriptive statistics and defect flags for a decoded signal.

    Parameters
    ----------
    n_samples : int
        Total sample count, including non-finite samples.
    duration_s : float
        ``n_samples / sample_rate_hz``.
    peak : float
        Maximum absolute value over the *finite* samples (``0.0`` when no
        finite sample exists). Meaningful in absolute terms because the
        producing chain applies no normalization.
    rms : float
        Root-mean-square over the finite samples.
    dc_offset : float
        Mean of the finite samples.
    clipped_sample_count : int
        Number of finite samples with ``|sample| > 1.0``. Because absolute
        levels are the producer's business and may legitimately exceed
        ``|1.0|``, this is reported but never treated as a failure, and the
        samples are never altered.
    nonfinite_sample_count : int
        Number of NaN or infinite samples. Always a defect in the producing
        chain when nonzero: no legal synthesis path emits non-finite audio.
    status : Status
        ``"failed"`` when non-finite samples are present or the signal is
        empty; ``"ok"`` otherwise. Never ``"inconclusive"`` — integrity is
        always decidable from the samples themselves.
    issues : tuple of str
        Human-readable notes for anything worth a reviewer's eye; empty when
        the signal is clean.
    """

    n_samples: int
    duration_s: float
    peak: float
    rms: float
    dc_offset: float
    clipped_sample_count: int
    nonfinite_sample_count: int
    status: Status
    issues: tuple[str, ...]

    def to_document(self) -> dict[str, Any]:
        """Return a JSON-ready plain dict of this report.

        Returns
        -------
        dict
            Plain-Python mapping mirroring the dataclass fields, with
            ``issues`` as a list. Safe to pass to :func:`json.dumps`.
        """
        return {
            "n_samples": int(self.n_samples),
            "duration_s": float(self.duration_s),
            "peak": float(self.peak),
            "rms": float(self.rms),
            "dc_offset": float(self.dc_offset),
            "clipped_sample_count": int(self.clipped_sample_count),
            "nonfinite_sample_count": int(self.nonfinite_sample_count),
            "status": self.status,
            "issues": list(self.issues),
        }


def load_wav(path: str | Path) -> LoadedAudio:
    """Load a mono WAV file without resampling or normalization.

    Any float or PCM subtype that ``soundfile`` can decode is accepted;
    samples are converted to ``float64``. Float subtypes preserve samples
    beyond ``|1.0|`` exactly as stored, which matters here because the
    producing chain applies no normalization and such samples are legal.

    Parameters
    ----------
    path : str or Path
        Path to the WAV file.

    Returns
    -------
    LoadedAudio
        The decoded 1-D ``float64`` signal and its native sample rate.

    Raises
    ------
    ValueError
        If the file is not mono. Multi-channel input is a malformed input
        under the analyzer's contract, not a hard signal, so it raises
        rather than returning an inconclusive result.
    soundfile.LibsndfileError
        If the file cannot be read at all.
    """
    # always_2d gives a stable (frames, channels) shape so the mono check
    # does not depend on soundfile's squeezing behavior.
    data, sample_rate = sf.read(str(path), dtype="float64", always_2d=True)
    n_channels = data.shape[1]
    if n_channels != 1:
        raise ValueError(f"expected mono audio, got {n_channels} channels: {path}")
    return LoadedAudio(samples=data[:, 0], sample_rate_hz=int(sample_rate))


def integrity_report(samples: np.ndarray, sample_rate_hz: int) -> IntegrityReport:
    """Measure a signal's basic health without altering it.

    Parameters
    ----------
    samples : numpy.ndarray
        1-D signal to inspect. Read only; never modified.
    sample_rate_hz : int
        Sample rate in Hz, used solely to express duration.

    Returns
    -------
    IntegrityReport
        Statistics over the finite samples plus defect counts.

    Raises
    ------
    ValueError
        If ``samples`` is not 1-D or ``sample_rate_hz`` is not positive.

    Notes
    -----
    Level statistics (peak, RMS, DC offset) are computed over the finite
    samples only, so a single injected NaN cannot poison every other number
    in the report — the non-finite count and ``"failed"`` status already
    carry that defect.
    """
    signal = np.asarray(samples, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError(f"samples must be 1-D, got {signal.ndim}-D")
    if sample_rate_hz <= 0:
        raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz}")

    n_samples = int(signal.size)
    finite = signal[np.isfinite(signal)]
    nonfinite_sample_count = n_samples - int(finite.size)

    if finite.size:
        peak = float(np.max(np.abs(finite)))
        rms = float(np.sqrt(np.mean(np.square(finite))))
        dc_offset = float(np.mean(finite))
        clipped_sample_count = int(np.count_nonzero(np.abs(finite) > 1.0))
    else:
        peak = rms = dc_offset = 0.0
        clipped_sample_count = 0

    issues: list[str] = []
    if n_samples == 0:
        issues.append("empty signal: zero samples")
    if nonfinite_sample_count:
        issues.append(
            f"{nonfinite_sample_count} non-finite sample(s): always a defect in the producing chain"
        )
    if clipped_sample_count:
        issues.append(
            f"{clipped_sample_count} sample(s) exceed |1.0|; levels are the producer's "
            "business, so this is reported, not repaired"
        )

    status: Status = "failed" if (n_samples == 0 or nonfinite_sample_count > 0) else "ok"
    return IntegrityReport(
        n_samples=n_samples,
        duration_s=n_samples / sample_rate_hz,
        peak=peak,
        rms=rms,
        dc_offset=dc_offset,
        clipped_sample_count=clipped_sample_count,
        nonfinite_sample_count=nonfinite_sample_count,
        status=status,
        issues=tuple(issues),
    )
