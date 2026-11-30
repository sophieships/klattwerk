"""Voice profiles, vowel targets, and utterance builders.

This module carries the phonetic taste of klattwerk: the voices you can pick from
and the formant targets that make them say something.

Vowel data
----------
:data:`VOWELS` reproduces the mean steady-state formant frequencies reported by
Hillenbrand, Getty, Clark & Wheeler (1995), "Acoustic characteristics of American
English vowels", *JASA* 97(5), 3099-3111, Table V -- the men's column for the
``"masc"`` class and the women's column for the ``"fem"`` class. Hillenbrand is
preferred over Peterson & Barney (1952) because it is a larger, more modern corpus
measured at the vowel steady state with LPC, which is exactly the quantity a
cascade formant synthesizer needs.

Bandwidths are not tabulated by Hillenbrand, so they are derived from the formant
frequency by :func:`vowel_bandwidths` using a monotone affine rule in the spirit of
Fant's (1972) loss measurements: bandwidth grows with formant frequency, because
wall, viscous and radiation losses all rise with frequency, so high vowels (low F1,
narrow constriction) get a narrow first formant and open vowels get a wide one.

Voice profiles
--------------
:data:`PROFILES` holds five voices. Their formant frames are neutral-tract
("schwa-like") frames, since :func:`vowel_track` and friends override F1-F3 from
the vowel table and keep the profile's F4/F5, which is where vocal tract length
mostly shows up:

``masc``
    17.5 cm uniform tube, odd quarter-wavelength resonances 500/1500/2500/3500/4500
    Hz, modal phonation, f0 115 Hz.
``fem``
    The same frame scaled by 1.17 (a vocal tract ~15% shorter), f0 215 Hz, plus the
    source differences Klatt & Klatt (1990) report for female speakers on average:
    a larger open quotient, more spectral tilt and a little aspiration noise.
``breathy_fem``
    ``fem`` pushed into breathy phonation: OQ 0.75, 18 dB of tilt, 47 dB of
    aspiration, and a much wider B1 (an abducted glottis loads the tract and widens
    the first formant -- Klatt & Klatt 1990, Hanson 1997).
``creaky_masc``
    Low, pressed phonation: f0 90 Hz, OQ 0.38, 2.5% jitter, narrow bandwidths
    (a long closed phase means less glottal loss).
``androgynous``
    The fifth voice. It sits at the geometric midpoint of the masc/fem tract
    scaling (factor 1.082) with f0 165 Hz, inside the ~145-185 Hz band that
    listeners hear as gender-ambiguous. It exists because klattwerk's stated use is
    voice training: the interesting target is usually not "the other voice" but the
    ambiguous middle, and a preset lets you *hold* that target instead of only
    passing through it during a morph.

Vowel class resolution
----------------------
A profile does not carry a vowel class field (``VoiceProfile`` is frozen and
shared), so this module resolves it in two documented steps:

1. :data:`PROFILE_VOWEL_BLEND` maps a known profile name to a blend in ``[0, 1]``,
   where 0 means "use the masc table" and 1 means "use the fem table". Values
   between the two linearly interpolate the two tables, which is what lets
   ``androgynous`` (0.5) have coherent vowel targets.
2. For any profile not in that map (a user-built one, or a ``VoiceProfile.lerp``
   result), :func:`vowel_blend` falls back to a nearest-by-formant heuristic: it
   compares the geometric mean of the profile's F3/F4/F5 -- the formants that track
   vocal tract length rather than vowel identity -- against the ``masc`` and ``fem``
   reference frames, in the log domain, clipped to ``[0, 1]``.

The two agree to within 0.01 for every shipped profile, which the test suite
asserts.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import cast

import numpy as np

from klattwerk.params import ParamTrack, VoiceProfile

__all__ = [
    "DEFAULT_DECLINATION",
    "DEFAULT_RAMP",
    "DEFAULT_STEADY_FRACTION",
    "INTRINSIC_F0_SCALE",
    "MORPH_BREAKPOINTS",
    "PROFILES",
    "PROFILE_VOWEL_BLEND",
    "VOWELS",
    "VOWEL_CLASSES",
    "VOWEL_IPA",
    "VOWEL_NAMES",
    "glide_track",
    "morph_track",
    "tube_profile",
    "vowel_bandwidths",
    "vowel_blend",
    "vowel_class",
    "vowel_formants",
    "vowel_track",
]

# --------------------------------------------------------------------------- #
# Vowel targets
# --------------------------------------------------------------------------- #

VOWEL_IPA: dict[str, str] = {
    "a": "ɑ (hod)",
    "ae": "æ (had)",
    "e": "ɛ (head)",
    "i": "i (heed)",
    "ih": "ɪ (hid)",
    "o": "ɔ (hawed)",
    "u": "u (who'd)",
    "uh": "ʌ (hud)",
}
"""Display labels: vowel key -> IPA symbol plus the Hillenbrand keyword."""

VOWEL_NAMES: tuple[str, ...] = tuple(VOWEL_IPA)
"""Canonical vowel keys, in a stable display order."""

VOWEL_CLASSES: tuple[str, str] = ("masc", "fem")
"""The two tabulated vowel classes."""

VOWELS: dict[str, dict[str, tuple[float, float, float]]] = {
    "masc": {
        "a": (768.0, 1333.0, 2522.0),
        "ae": (588.0, 1952.0, 2601.0),
        "e": (580.0, 1799.0, 2605.0),
        "i": (342.0, 2322.0, 3000.0),
        "ih": (427.0, 2034.0, 2684.0),
        "o": (652.0, 997.0, 2538.0),
        "u": (378.0, 997.0, 2343.0),
        "uh": (623.0, 1200.0, 2550.0),
    },
    "fem": {
        "a": (936.0, 1551.0, 2815.0),
        "ae": (669.0, 2349.0, 2972.0),
        "e": (731.0, 2058.0, 2979.0),
        "i": (437.0, 2761.0, 3372.0),
        "ih": (483.0, 2365.0, 3053.0),
        "o": (781.0, 1136.0, 2824.0),
        "u": (459.0, 1105.0, 2735.0),
        "uh": (753.0, 1426.0, 2933.0),
    },
}
"""Vowel class -> vowel key -> (F1, F2, F3) in Hz (Hillenbrand et al. 1995, Table V)."""

# --------------------------------------------------------------------------- #
# Voice profiles
# --------------------------------------------------------------------------- #

#: Vocal tract length scaling applied to the masc frame to get the fem frame.
FEM_TRACT_SCALE = 1.17

PROFILES: dict[str, VoiceProfile] = {
    "masc": VoiceProfile(
        name="masc",
        f0=115.0,
        formants=(500.0, 1500.0, 2500.0, 3500.0, 4500.0),
        bandwidths=(60.0, 90.0, 150.0, 200.0, 250.0),
        oq=0.60,
        tl=0.0,
        ah=0.0,
        flutter=0.25,
        jitter=0.4,
        shimmer=2.5,
        av=60.0,
    ),
    "fem": VoiceProfile(
        name="fem",
        f0=215.0,
        formants=(585.0, 1755.0, 2925.0, 4095.0, 5265.0),
        bandwidths=(70.0, 105.0, 175.0, 235.0, 295.0),
        oq=0.65,
        tl=6.0,
        ah=28.0,
        flutter=0.25,
        jitter=0.3,
        shimmer=2.0,
        av=60.0,
    ),
    "breathy_fem": VoiceProfile(
        name="breathy_fem",
        f0=210.0,
        formants=(585.0, 1755.0, 2925.0, 4095.0, 5265.0),
        bandwidths=(130.0, 140.0, 200.0, 260.0, 320.0),
        oq=0.75,
        tl=18.0,
        ah=47.0,
        flutter=0.30,
        jitter=0.6,
        shimmer=4.0,
        av=58.0,
    ),
    "creaky_masc": VoiceProfile(
        name="creaky_masc",
        f0=90.0,
        formants=(490.0, 1470.0, 2450.0, 3430.0, 4410.0),
        bandwidths=(50.0, 75.0, 130.0, 180.0, 230.0),
        oq=0.38,
        tl=5.0,
        ah=0.0,
        flutter=0.50,
        jitter=2.5,
        shimmer=5.5,
        av=58.0,
    ),
    "androgynous": VoiceProfile(
        name="androgynous",
        f0=165.0,
        formants=(541.0, 1622.0, 2704.0, 3786.0, 4868.0),
        bandwidths=(65.0, 97.0, 162.0, 217.0, 271.0),
        oq=0.62,
        tl=3.0,
        ah=12.0,
        flutter=0.25,
        jitter=0.35,
        shimmer=2.2,
        av=60.0,
    ),
}
"""The shipped voices, keyed by ``VoiceProfile.name``."""

_SOURCE_FIELDS = ("oq", "tl", "ah", "flutter", "jitter", "shimmer", "av")


def _formant_tract_scale(formants: Sequence[float]) -> float:
    """Geometric mean of F3/F4/F5 for a formant frame."""
    upper = formants[2:5]
    return math.exp(sum(math.log(f) for f in upper) / len(upper))


def tube_profile(
    dispersion_hz: float,
    f0: float,
    *,
    name: str | None = None,
    base: VoiceProfile = PROFILES["masc"],
    **source_overrides: float,
) -> VoiceProfile:
    """Build a uniform-tube voice frame while retaining a base source quality.

    ``dispersion_hz`` is the spacing between adjacent odd quarter-wave resonances,
    so the five formants are ``D/2, 3D/2, ..., 9D/2``. Bandwidths scale with the
    geometric mean of the upper formants relative to ``base``.

    Parameters
    ----------
    dispersion_hz : float
        Adjacent formant spacing in Hz, from 600 through 1600.
    f0 : float
        Fundamental frequency in Hz; must be finite and positive.
    name : str or None, optional
        Profile label. A descriptive label is generated when omitted.
    base : VoiceProfile, optional
        Source-quality and bandwidth reference.
    **source_overrides : float
        Overrides for ``oq``, ``tl``, ``ah``, ``flutter``, ``jitter``, ``shimmer``,
        or ``av``.
    """
    dispersion = float(dispersion_hz)
    fundamental = float(f0)
    if not math.isfinite(dispersion) or not 600.0 <= dispersion <= 1600.0:
        raise ValueError("dispersion_hz must be finite and lie in [600, 1600]")
    if not math.isfinite(fundamental) or fundamental <= 0.0:
        raise ValueError("f0 must be finite and positive")
    unknown = sorted(set(source_overrides) - set(_SOURCE_FIELDS))
    if unknown:
        raise TypeError(f"unknown source override(s): {', '.join(unknown)}")

    formants = tuple((2 * k - 1) * dispersion / 2.0 for k in range(1, 6))
    bandwidth_scale = _formant_tract_scale(formants) / _formant_tract_scale(base.formants)
    source = {field: getattr(base, field) for field in _SOURCE_FIELDS}
    source.update(source_overrides)
    return VoiceProfile(
        name=name or f"tube-{dispersion:g}hz-{fundamental:g}hz",
        f0=fundamental,
        formants=cast("tuple[float, float, float, float, float]", formants),
        bandwidths=cast(
            "tuple[float, float, float, float, float]",
            tuple(bandwidth * bandwidth_scale for bandwidth in base.bandwidths),
        ),
        **source,
    )


PROFILE_VOWEL_BLEND: dict[str, float] = {
    "masc": 0.0,
    "creaky_masc": 0.0,
    "androgynous": 0.5,
    "fem": 1.0,
    "breathy_fem": 1.0,
}
"""Profile name -> vowel table blend (0 = masc table, 1 = fem table)."""

# --------------------------------------------------------------------------- #
# Builder defaults
# --------------------------------------------------------------------------- #

DEFAULT_RAMP = 0.04
"""AV onset/offset ramp length in seconds (clamped to 20% of the duration)."""

DEFAULT_DECLINATION = 0.05
"""Total f0 fall from the early peak to the end, as a fraction of the profile f0."""

DEFAULT_STEADY_FRACTION = 0.45
"""Fraction of each glide segment held steady at the vowel target."""

INTRINSIC_F0_SCALE = 0.05
"""Strength of intrinsic vowel f0 in glides (high vowels ride slightly sharp)."""

MORPH_BREAKPOINTS = 7
"""Number of ``VoiceProfile.lerp`` evaluations used to build a morph contour."""

_F0_ONSET_FRACTION = 0.10
"""Time of the f0 peak in a declination contour, as a fraction of the duration."""


# --------------------------------------------------------------------------- #
# Vowel resolution
# --------------------------------------------------------------------------- #


def vowel_bandwidths(f1: float, f2: float, f3: float) -> tuple[float, float, float]:
    """Plausible B1-B3 for a set of vowel formants.

    Bandwidth rises with formant frequency (wall, viscous and radiation losses all
    do), so a high vowel with a low F1 gets a narrow first formant and an open vowel
    gets a wide one. The affine coefficients are chosen to land inside the ranges
    Fant (1972) and Klatt (1980) report for modal voice.

    Parameters
    ----------
    f1, f2, f3 : float
        Formant frequencies in Hz.

    Returns
    -------
    tuple of float
        ``(b1, b2, b3)`` bandwidths in Hz.
    """
    b1 = min(130.0, max(40.0, 30.0 + 0.08 * f1))
    b2 = min(200.0, max(60.0, 40.0 + 0.04 * f2))
    b3 = min(300.0, max(100.0, 60.0 + 0.04 * f3))
    return (b1, b2, b3)


def _tract_scale(profile: VoiceProfile) -> float:
    """Geometric mean of F3/F4/F5, the length-sensitive part of a formant frame."""
    return _formant_tract_scale(profile.formants)


def vowel_blend(profile: VoiceProfile) -> float:
    """Resolve how far a profile's vowel targets sit toward the fem table.

    Known profiles are looked up in :data:`PROFILE_VOWEL_BLEND`. Anything else falls
    back to a nearest-by-formant heuristic: the geometric mean of F3/F4/F5 is
    compared, in the log domain, against the ``masc`` and ``fem`` reference frames.

    Parameters
    ----------
    profile : VoiceProfile
        The voice to resolve.

    Returns
    -------
    float
        Blend in ``[0, 1]``: 0 uses ``VOWELS["masc"]``, 1 uses ``VOWELS["fem"]``.
    """
    known = PROFILE_VOWEL_BLEND.get(profile.name)
    if known is not None:
        return known
    masc_ref = _tract_scale(PROFILES["masc"])
    fem_ref = _tract_scale(PROFILES["fem"])
    raw = math.log(_tract_scale(profile) / masc_ref) / math.log(fem_ref / masc_ref)
    return min(1.0, max(0.0, raw))


def vowel_class(profile: VoiceProfile) -> str:
    """Nearest discrete vowel class for a profile.

    Parameters
    ----------
    profile : VoiceProfile
        The voice to classify.

    Returns
    -------
    str
        ``"fem"`` when :func:`vowel_blend` is at least 0.5, else ``"masc"``.
    """
    return "fem" if vowel_blend(profile) >= 0.5 else "masc"


def _check_vowel(vowel: str) -> None:
    if vowel not in VOWELS["masc"]:
        raise KeyError(f"Unknown vowel {vowel!r}; expected one of {VOWEL_NAMES}")


def vowel_formants(profile: VoiceProfile, vowel: str) -> tuple[float, float, float]:
    """Vowel F1-F3 targets for a profile, blending the two tables.

    Parameters
    ----------
    profile : VoiceProfile
        The speaking voice; its :func:`vowel_blend` picks the table mix.
    vowel : str
        A key of :data:`VOWEL_NAMES`.

    Returns
    -------
    tuple of float
        ``(F1, F2, F3)`` in Hz.

    Raises
    ------
    KeyError
        If ``vowel`` is not in the table.
    """
    _check_vowel(vowel)
    alpha = vowel_blend(profile)
    masc = VOWELS["masc"][vowel]
    fem = VOWELS["fem"][vowel]
    mixed = [(1.0 - alpha) * m + alpha * f for m, f in zip(masc, fem, strict=True)]
    return (mixed[0], mixed[1], mixed[2])


def _vowel_frame(profile: VoiceProfile, vowel: str) -> tuple[float, ...]:
    """``(f1, f2, f3, b1, b2, b3)`` for one vowel in one voice."""
    formants = vowel_formants(profile, vowel)
    return (*formants, *vowel_bandwidths(*formants))


def _mean_f1(profile: VoiceProfile) -> float:
    """Mean F1 over the whole table for this voice, the intrinsic-f0 reference."""
    return sum(vowel_formants(profile, v)[0] for v in VOWEL_NAMES) / len(VOWEL_NAMES)


def _intrinsic_f0_factor(profile: VoiceProfile, vowel: str) -> float:
    """Intrinsic vowel pitch: high vowels (low F1) are produced slightly sharp.

    A well-attested effect (Whalen & Levitt 1995 survey it across languages); scaled
    down to :data:`INTRINSIC_F0_SCALE` here so glides sound alive rather than sung.
    """
    reference = _mean_f1(profile)
    f1 = vowel_formants(profile, vowel)[0]
    return 1.0 + INTRINSIC_F0_SCALE * (reference - f1) / reference


# --------------------------------------------------------------------------- #
# Contour helpers
# --------------------------------------------------------------------------- #

Points = list[tuple[float, float]]


def _check_duration(duration: float) -> float:
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError(f"duration must be positive and finite, got {duration!r}")
    return float(duration)


def _resolve_ramp(duration: float, ramp: float) -> float:
    """Clamp an amplitude ramp so onset and offset cannot overlap."""
    return max(0.0, min(ramp, 0.2 * duration))


def _interp(points: Points, t: float) -> float:
    ts = np.array([p[0] for p in points], dtype=float)
    vs = np.array([p[1] for p in points], dtype=float)
    return float(np.interp(t, ts, vs))


def _declination(duration: float, f0: float, declination: float) -> Points:
    """Rise-then-fall f0 contour whose time average is ~the profile f0.

    The peak sits at 10% of the duration; the contour falls by ``declination``
    (a fraction of ``f0``) from that peak to the end, and starts just below the
    peak, which keeps the mean within a few tenths of a percent of ``f0``.
    """
    peak = duration * _F0_ONSET_FRACTION
    return [
        (0.0, f0 * (1.0 - 0.2 * declination)),
        (peak, f0 * (1.0 + 0.5 * declination)),
        (duration, f0 * (1.0 - 0.5 * declination)),
    ]


def _ramped_db(level: Points, duration: float, ramp: float) -> Points:
    """Force a dB contour to 0 (silence) at both edges with short ramps.

    ``util.db_to_lin`` gates values <= 0 dB to zero, so a contour that both starts
    and ends at 0 dB fades in and out instead of clicking.
    """
    if ramp <= 0.0:
        return list(level)
    lo, hi = ramp, duration - ramp
    points: Points = [(0.0, 0.0), (lo, _interp(level, lo))]
    points.extend((t, v) for t, v in level if lo < t < hi)
    points.append((hi, _interp(level, hi)))
    points.append((duration, 0.0))
    return points


def _segment_points(duration: float, values: Sequence[float], steady_fraction: float) -> Points:
    """Piecewise-linear contour hitting ``values[k]`` at the centre of segment ``k``.

    Each of the ``n`` equal segments holds its target over ``steady_fraction`` of its
    length; the remainder is a linear transition to the next target.
    """
    n = len(values)
    seg = duration / n
    half = 0.5 * steady_fraction * seg
    points: Points = [(0.0, float(values[0]))]
    for k, value in enumerate(values):
        centre = (k + 0.5) * seg
        points.append((max(0.0, centre - half), float(value)))
        points.append((min(duration, centre + half), float(value)))
    points.append((duration, float(values[-1])))
    return points


def _scaled(points: Points, factors: Points) -> Points:
    """Multiply two piecewise-linear contours at the union of their breakpoints."""
    times = sorted({t for t, _ in points} | {t for t, _ in factors})
    return [(t, _interp(points, t) * _interp(factors, t)) for t in times]


# --------------------------------------------------------------------------- #
# Track builders
# --------------------------------------------------------------------------- #


def vowel_track(
    profile: VoiceProfile,
    vowel: str,
    duration: float,
    *,
    ramp: float = DEFAULT_RAMP,
    declination: float = DEFAULT_DECLINATION,
) -> ParamTrack:
    """Build a sustained vowel in one voice.

    The profile supplies the source settings and F4/F5; F1-B3 come from the vowel
    table. Two naturalness touches are layered on: a gentle f0 declination (centred
    so the mean pitch still matches the profile, which keeps the track usable as a
    measurement stimulus) and ~40 ms AV/AH ramps so renders do not click.

    Parameters
    ----------
    profile : VoiceProfile
        Voice identity.
    vowel : str
        A key of :data:`VOWEL_NAMES`.
    duration : float
        Length in seconds; must be positive.
    ramp : float, optional
        Amplitude onset/offset ramp in seconds, clamped to 20% of ``duration``.
    declination : float, optional
        Total f0 fall from the early peak to the end, as a fraction of ``profile.f0``.

    Returns
    -------
    ParamTrack
        A track of length ``duration`` ready for ``sample``/``synthesize``.

    Raises
    ------
    KeyError
        If ``vowel`` is unknown.
    ValueError
        If ``duration`` is not positive.
    """
    duration = _check_duration(duration)
    _check_vowel(vowel)
    ramp = _resolve_ramp(duration, ramp)

    track = profile.track(duration)
    f1, f2, f3, b1, b2, b3 = _vowel_frame(profile, vowel)
    for name, value in (("f1", f1), ("f2", f2), ("f3", f3), ("b1", b1), ("b2", b2), ("b3", b3)):
        track.set(name, value)

    track.set("f0", _declination(duration, profile.f0, declination))
    track.set("av", _ramped_db([(0.0, profile.av), (duration, profile.av)], duration, ramp))
    if profile.ah > 0.0:
        track.set("ah", _ramped_db([(0.0, profile.ah), (duration, profile.ah)], duration, ramp))
    return track


def glide_track(
    profile: VoiceProfile,
    vowels: Sequence[str],
    duration: float,
    *,
    ramp: float = DEFAULT_RAMP,
    declination: float = DEFAULT_DECLINATION,
    steady_fraction: float = DEFAULT_STEADY_FRACTION,
) -> ParamTrack:
    """Build a glide through a sequence of vowels in one voice.

    Each vowel owns an equal slice of the duration and is held steady over
    ``steady_fraction`` of that slice; F1-B3 move linearly between the steady
    portions. Pitch carries the same declination as :func:`vowel_track`, modulated
    by a small intrinsic-f0 term per vowel (see :func:`_intrinsic_f0_factor`).

    Parameters
    ----------
    profile : VoiceProfile
        Voice identity.
    vowels : sequence of str
        One or more keys of :data:`VOWEL_NAMES`, in order.
    duration : float
        Total length in seconds.
    ramp : float, optional
        Amplitude onset/offset ramp in seconds.
    declination : float, optional
        Total f0 fall from the early peak to the end, as a fraction of ``profile.f0``.
    steady_fraction : float, optional
        Fraction of each segment held at its vowel target, in ``[0, 1)``.

    Returns
    -------
    ParamTrack
        A track of length ``duration``.

    Raises
    ------
    KeyError
        If any vowel is unknown.
    ValueError
        If ``vowels`` is empty, ``duration`` is not positive, or
        ``steady_fraction`` is outside ``[0, 1)``.
    """
    duration = _check_duration(duration)
    if not vowels:
        raise ValueError("glide_track needs at least one vowel")
    if not 0.0 <= steady_fraction < 1.0:
        raise ValueError(f"steady_fraction must be in [0, 1), got {steady_fraction!r}")
    for vowel in vowels:
        _check_vowel(vowel)
    ramp = _resolve_ramp(duration, ramp)

    track = profile.track(duration)
    frames = [_vowel_frame(profile, v) for v in vowels]
    for index, name in enumerate(("f1", "f2", "f3", "b1", "b2", "b3")):
        track.set(name, _segment_points(duration, [f[index] for f in frames], steady_fraction))

    intrinsic = _segment_points(
        duration, [_intrinsic_f0_factor(profile, v) for v in vowels], steady_fraction
    )
    track.set("f0", _scaled(_declination(duration, profile.f0, declination), intrinsic))
    track.set("av", _ramped_db([(0.0, profile.av), (duration, profile.av)], duration, ramp))
    if profile.ah > 0.0:
        track.set("ah", _ramped_db([(0.0, profile.ah), (duration, profile.ah)], duration, ramp))
    return track


def morph_track(
    a: VoiceProfile,
    b: VoiceProfile,
    vowel: str,
    duration: float,
    *,
    breakpoints: int = MORPH_BREAKPOINTS,
    ramp: float = DEFAULT_RAMP,
    log_pitch: bool = True,
) -> ParamTrack:
    """Sustain one vowel while the voice identity sweeps from ``a`` to ``b``.

    The sweep is built by evaluating ``VoiceProfile.lerp(a, b, alpha)`` at
    ``breakpoints`` equally spaced times and threading piecewise-linear curves
    through the results, so every source parameter (OQ, tilt, aspiration, jitter,
    shimmer, flutter) and the profile's F4/F5 travel together. F1-F3 interpolate
    between the two voices' *vowel* targets rather than their neutral frames, and
    B1-B3 are re-derived from the moving formants.

    Pitch is the one parameter not taken from ``lerp``: by default it moves
    geometrically (``a.f0 * (b.f0 / a.f0) ** alpha``), i.e. at a constant rate in
    semitones, which is how the ear hears a pitch glide. The endpoints are identical
    either way; pass ``log_pitch=False`` for a linear-in-Hz sweep.

    Parameters
    ----------
    a, b : VoiceProfile
        Start and end voices.
    vowel : str
        A key of :data:`VOWEL_NAMES`, held throughout.
    duration : float
        Length in seconds.
    breakpoints : int, optional
        Number of ``lerp`` evaluations, at least 2.
    ramp : float, optional
        Amplitude onset/offset ramp in seconds.
    log_pitch : bool, optional
        Interpolate f0 geometrically (default) instead of linearly.

    Returns
    -------
    ParamTrack
        A track of length ``duration`` whose parameters at ``t=0`` match ``a`` and at
        ``t=duration`` match ``b`` (AV and AH aside, which ramp from and to silence).

    Raises
    ------
    KeyError
        If ``vowel`` is unknown.
    ValueError
        If ``duration`` is not positive or ``breakpoints`` is below 2.
    """
    duration = _check_duration(duration)
    _check_vowel(vowel)
    if breakpoints < 2:
        raise ValueError(f"breakpoints must be at least 2, got {breakpoints!r}")
    ramp = _resolve_ramp(duration, ramp)

    start = vowel_formants(a, vowel)
    end = vowel_formants(b, vowel)
    contours: dict[str, Points] = {}
    for step in range(breakpoints):
        alpha = step / (breakpoints - 1)
        t = alpha * duration
        mixed = VoiceProfile.lerp(a, b, alpha).params()
        if log_pitch and a.f0 > 0.0 and b.f0 > 0.0:
            mixed["f0"] = a.f0 * (b.f0 / a.f0) ** alpha
        formants = [(1.0 - alpha) * x + alpha * y for x, y in zip(start, end, strict=True)]
        bands = vowel_bandwidths(*formants)
        for index, name in enumerate(("f1", "f2", "f3")):
            mixed[name] = formants[index]
            mixed[f"b{index + 1}"] = bands[index]
        for name, value in mixed.items():
            contours.setdefault(name, []).append((t, value))

    track = ParamTrack(duration=duration)
    for name, points in contours.items():
        if name in ("av", "ah"):
            track.set(name, _ramped_db(points, duration, ramp))
        else:
            track.set(name, points)
    return track
