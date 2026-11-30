"""klattwerk: a modern Klatt-style parametric voice synthesizer.

The rendering API needs only NumPy. The analysis helpers re-exported here come
from :mod:`klattwerk.analyze`, which needs SciPy, and are imported on first
attribute access so that ``import klattwerk`` stays NumPy-only.
"""

from typing import Any

from klattwerk.params import Curve, ParamTrack, SynthConfig, VoiceProfile
from klattwerk.presets import (
    PROFILES,
    VOWELS,
    glide_track,
    morph_track,
    tube_profile,
    vowel_track,
)
from klattwerk.synth import synthesize
from klattwerk.util import render_wav_bytes, write_wav

__version__ = "0.2.1"

_ANALYSIS_NAMES = frozenset({"alpha_ratio", "hnr", "measure_f0", "measure_formants"})


def __getattr__(name: str) -> Any:
    if name in _ANALYSIS_NAMES:
        from klattwerk import analyze

        return getattr(analyze, name)
    raise AttributeError(f"module 'klattwerk' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _ANALYSIS_NAMES)


__all__ = [  # noqa: RUF022 - the order is the public surface test_api_surface asserts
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
