"""klattwerk: a modern Klatt-style parametric voice synthesizer."""

from klattwerk.analyze import alpha_ratio, hnr, measure_f0, measure_formants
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

__version__ = "0.2.0"

__all__ = [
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
