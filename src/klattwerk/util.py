"""Shared numeric and I/O helpers."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
import soundfile as sf

REF_DB = 60.0

__all__ = ["db_to_lin", "render_wav_bytes", "rms", "write_wav"]


def db_to_lin(db: float | np.ndarray) -> float | np.ndarray:
    """Klatt-style amplitude mapping: <= 0 dB is off, 60 dB is unity."""
    db_arr = np.asarray(db, dtype=np.float64)
    lin = np.where(db_arr <= 0.0, 0.0, 10.0 ** ((db_arr - REF_DB) / 20.0))
    if np.isscalar(db) or db_arr.ndim == 0:
        return float(lin)
    return lin


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


def write_wav(
    path: str | Path,
    samples: np.ndarray,
    sample_rate: int,
    normalize: bool = True,
    peak: float = 0.95,
) -> Path:
    """Write mono float samples as 16-bit PCM WAV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        render_wav_bytes(samples, sample_rate, normalize=normalize, peak=peak)
    )
    return path


def render_wav_bytes(
    samples: np.ndarray,
    sample_rate: int,
    *,
    normalize: bool = True,
    peak: float = 0.95,
) -> bytes:
    """Encode mono float samples as an in-memory 16-bit PCM WAV."""
    x = np.asarray(samples, dtype=np.float64)
    max_abs = float(np.max(np.abs(x))) if len(x) else 0.0
    x = x * (peak / max_abs) if normalize and max_abs > 0.0 else np.clip(x, -1.0, 1.0)
    output = BytesIO()
    sf.write(output, x, sample_rate, format="WAV", subtype="PCM_16")
    return output.getvalue()
