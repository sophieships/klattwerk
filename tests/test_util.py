"""Acceptance tests for shared library output helpers."""

from __future__ import annotations

from io import BytesIO

import numpy as np
import pytest
import soundfile as sf

from klattwerk.util import render_wav_bytes, write_wav


@pytest.mark.parametrize("normalize", [True, False])
def test_render_wav_bytes_matches_write_wav(tmp_path, normalize: bool) -> None:
    samples = np.array([-1.2, -0.25, 0.0, 0.5, 1.1], dtype=np.float64)
    encoded = render_wav_bytes(samples, 48000, normalize=normalize, peak=0.8)
    path = write_wav(tmp_path / "voice.wav", samples, 48000, normalize=normalize, peak=0.8)
    assert encoded == path.read_bytes()

    decoded, sample_rate = sf.read(BytesIO(encoded))
    assert sample_rate == 48000
    assert decoded.shape == samples.shape


def test_render_wav_bytes_encodes_empty_audio() -> None:
    encoded = render_wav_bytes(np.array([], dtype=np.float64), 44100)
    decoded, sample_rate = sf.read(BytesIO(encoded))
    assert sample_rate == 44100
    assert decoded.size == 0


def test_render_wav_bytes_quantizes_like_libsndfile_pcm16() -> None:
    """Hand-built 8 kHz file: 0.5 -> 16384, -0.5 -> -16384, full scale clips to 32767."""
    encoded = render_wav_bytes(np.array([0.0, 0.5, -0.5, 1.0]), 8000, normalize=False)
    assert encoded == (
        b"RIFF,\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00"
        b"@\x1f\x00\x00\x80>\x00\x00\x02\x00\x10\x00data\x08\x00\x00\x00"
        b"\x00\x00\x00\x40\x00\xc0\xff\x7f"
    )


def test_render_wav_bytes_equals_soundfile_pcm16() -> None:
    """The standard-library encoder writes the bytes SoundFile wrote before it."""
    samples = np.random.default_rng(11).uniform(-1.0, 1.0, 50000)
    reference = BytesIO()
    sf.write(reference, samples, 44100, format="WAV", subtype="PCM_16")
    assert render_wav_bytes(samples, 44100, normalize=False) == reference.getvalue()


def test_render_wav_bytes_writes_nan_as_silence() -> None:
    with np.errstate(invalid="raise"):
        encoded = render_wav_bytes(np.array([np.nan, 0.5]), 8000, normalize=False)
    assert encoded[-4:] == b"\x00\x00\x00\x40"
