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
