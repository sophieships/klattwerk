"""Pin the supported top-level Python API."""

from __future__ import annotations

import klattwerk


def test_public_api_is_explicit_and_importable() -> None:
    assert klattwerk.__all__ == [
        "PROFILES",
        "VOWELS",
        "Curve",
        "ParamTrack",
        "SynthConfig",
        "VoiceProfile",
        "alpha_ratio",
        "glide_track",
        "hnr",
        "measure_f0",
        "measure_formants",
        "morph_track",
        "render_wav_bytes",
        "synthesize",
        "tube_profile",
        "vowel_track",
        "write_wav",
        "__version__",
    ]
    for name in klattwerk.__all__:
        assert hasattr(klattwerk, name)
