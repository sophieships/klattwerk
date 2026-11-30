"""Acceptance tests for the voice profiles, vowel tables, and track builders."""

from __future__ import annotations

import numpy as np
import pytest

from klattwerk.params import PARAM_NAMES, SynthConfig, VoiceProfile
from klattwerk.presets import (
    DEFAULT_STEADY_FRACTION,
    PROFILE_VOWEL_BLEND,
    PROFILES,
    VOWEL_CLASSES,
    VOWEL_IPA,
    VOWEL_NAMES,
    VOWELS,
    glide_track,
    morph_track,
    tube_profile,
    vowel_bandwidths,
    vowel_blend,
    vowel_class,
    vowel_formants,
    vowel_track,
)

CONFIG = SynthConfig()
REQUIRED_PROFILES = ("masc", "fem", "breathy_fem", "creaky_masc")
REQUIRED_VOWELS = ("a", "i", "u", "e", "o")
ALL_PROFILES = sorted(PROFILES)


def sampled(track, duration: float) -> dict[str, np.ndarray]:
    """Sample a track on the synthesis frame grid."""
    return track.sample(CONFIG.frame_times(duration))


# --------------------------------------------------------------------------- #
# Vowel table sanity
# --------------------------------------------------------------------------- #


def test_vowel_table_has_both_classes_and_required_vowels():
    assert set(VOWELS) == set(VOWEL_CLASSES)
    assert set(VOWELS["masc"]) == set(VOWELS["fem"]) == set(VOWEL_NAMES)
    for vowel in REQUIRED_VOWELS:
        assert vowel in VOWEL_NAMES
    assert set(VOWEL_IPA) == set(VOWEL_NAMES)


@pytest.mark.parametrize("klass", VOWEL_CLASSES)
@pytest.mark.parametrize("vowel", VOWEL_NAMES)
def test_vowel_formants_ordered_and_plausible(klass: str, vowel: str):
    f1, f2, f3 = VOWELS[klass][vowel]
    assert f1 < f2 < f3
    # Formants must be separated enough to be resolvable as distinct resonances.
    assert f2 - f1 > 200.0
    assert f3 - f2 > 300.0
    assert 250.0 <= f1 <= 1100.0
    assert 700.0 <= f2 <= 3000.0
    assert 1800.0 <= f3 <= 3800.0


@pytest.mark.parametrize("vowel", VOWEL_NAMES)
def test_fem_formants_above_masc(vowel: str):
    masc = VOWELS["masc"][vowel]
    fem = VOWELS["fem"][vowel]
    for m, f in zip(masc, fem, strict=True):
        assert f > m
        # A shorter vocal tract, not a different species.
        assert 1.05 < f / m < 1.35


@pytest.mark.parametrize("klass", VOWEL_CLASSES)
@pytest.mark.parametrize("vowel", VOWEL_NAMES)
def test_derived_bandwidths_are_plausible(klass: str, vowel: str):
    formants = VOWELS[klass][vowel]
    bands = vowel_bandwidths(*formants)
    for f, b in zip(formants, bands, strict=True):
        assert 40.0 <= b <= 300.0
        assert b < f / 2.0


def test_bandwidth_rule_is_monotone_in_frequency():
    low = vowel_bandwidths(300.0, 1000.0, 2400.0)
    high = vowel_bandwidths(900.0, 2400.0, 3400.0)
    for lo, hi in zip(low, high, strict=True):
        assert hi > lo


# --------------------------------------------------------------------------- #
# Profile sanity
# --------------------------------------------------------------------------- #


def test_required_profiles_present():
    for name in REQUIRED_PROFILES:
        assert name in PROFILES
    assert len(PROFILES) >= 5
    for key, profile in PROFILES.items():
        assert profile.name == key


@pytest.mark.parametrize("name", ALL_PROFILES)
def test_profile_well_formed(name: str):
    profile = PROFILES[name]
    assert 0.0 < profile.oq < 1.0
    assert profile.f0 > 0.0
    assert profile.av > 0.0
    assert profile.tl >= 0.0
    assert profile.ah >= 0.0
    assert profile.jitter >= 0.0
    assert profile.shimmer >= 0.0
    assert 0.0 <= profile.flutter <= 1.0

    assert len(profile.formants) == 5
    assert len(profile.bandwidths) == 5
    assert all(b > a for a, b in zip(profile.formants, profile.formants[1:], strict=False))
    for f, b in zip(profile.formants, profile.bandwidths, strict=True):
        assert f > 0.0
        assert 20.0 <= b <= 400.0
        assert b < f / 2.0
    # Nothing may sit at or above Nyquist for the shipped configuration.
    assert profile.formants[-1] < CONFIG.sample_rate / 2.0


def test_profile_pitch_and_quality_targets():
    assert 110.0 <= PROFILES["masc"].f0 <= 120.0
    assert 210.0 <= PROFILES["fem"].f0 <= 220.0

    breathy = PROFILES["breathy_fem"]
    assert 0.72 <= breathy.oq <= 0.78
    assert 15.0 <= breathy.tl <= 20.0
    assert 45.0 <= breathy.ah <= 50.0

    creaky = PROFILES["creaky_masc"]
    assert 0.35 <= creaky.oq <= 0.40
    assert 2.0 <= creaky.jitter <= 3.0
    assert 85.0 <= creaky.f0 <= 95.0


def test_voice_quality_orderings():
    """The presets must be audibly ranked, not just numerically distinct."""
    masc, fem = PROFILES["masc"], PROFILES["fem"]
    breathy, creaky = PROFILES["breathy_fem"], PROFILES["creaky_masc"]
    assert creaky.oq < masc.oq < breathy.oq
    assert breathy.tl > fem.tl >= masc.tl
    assert breathy.ah > fem.ah > masc.ah
    assert creaky.jitter > masc.jitter
    assert breathy.bandwidths[0] > fem.bandwidths[0] > masc.bandwidths[0]
    assert creaky.f0 < masc.f0 < fem.f0


def test_fem_formants_scale_above_masc_profile():
    masc, fem = PROFILES["masc"], PROFILES["fem"]
    for m, f in zip(masc.formants, fem.formants, strict=True):
        # 15-18% shorter tract => formants scaled up by roughly that much.
        assert 1.12 < f / m < 1.22


def test_fifth_voice_is_androgynous_and_between():
    andro = PROFILES["androgynous"]
    masc, fem = PROFILES["masc"], PROFILES["fem"]
    assert masc.f0 < andro.f0 < fem.f0
    assert 145.0 <= andro.f0 <= 185.0
    for m, a, f in zip(masc.formants, andro.formants, fem.formants, strict=True):
        assert m < a < f


def test_tube_profile_reproduces_shipped_uniform_tube_frames():
    assert tube_profile(1000.0, 115.0, name="masc") == PROFILES["masc"]
    assert tube_profile(1170.0, 215.0, name="fem", base=PROFILES["fem"]) == PROFILES["fem"]


def test_tube_profile_formants_and_bandwidths_scale_monotonically():
    low = tube_profile(800.0, 120.0)
    high = tube_profile(1200.0, 120.0)
    assert low.formants == (400.0, 1200.0, 2000.0, 2800.0, 3600.0)
    assert high.formants == (600.0, 1800.0, 3000.0, 4200.0, 5400.0)
    assert all(a < b for a, b in zip(low.bandwidths, high.bandwidths, strict=True))


def test_tube_profile_copies_and_overrides_source_quality():
    base = PROFILES["breathy_fem"]
    profile = tube_profile(1100.0, 180.0, base=base, name="custom", oq=0.55, ah=4.0)
    assert profile.name == "custom"
    assert profile.oq == 0.55
    assert profile.ah == 4.0
    for field in ("tl", "flutter", "jitter", "shimmer", "av"):
        assert getattr(profile, field) == getattr(base, field)


@pytest.mark.parametrize("dispersion", [599.9, 1600.1, float("inf"), float("nan")])
def test_tube_profile_rejects_invalid_dispersion(dispersion: float):
    with pytest.raises(ValueError, match="dispersion_hz"):
        tube_profile(dispersion, 120.0)


def test_tube_profile_rejects_invalid_pitch_and_source_override():
    with pytest.raises(ValueError, match="f0"):
        tube_profile(1000.0, 0.0)
    with pytest.raises(TypeError, match="unknown source override"):
        tube_profile(1000.0, 120.0, formants=())


# --------------------------------------------------------------------------- #
# Vowel class resolution
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", ALL_PROFILES)
def test_declared_blend_agrees_with_formant_heuristic(name: str):
    profile = PROFILES[name]
    declared = PROFILE_VOWEL_BLEND[name]
    anonymous = VoiceProfile(
        name="unregistered",
        f0=profile.f0,
        formants=profile.formants,
        bandwidths=profile.bandwidths,
    )
    assert vowel_blend(profile) == pytest.approx(declared)
    assert vowel_blend(anonymous) == pytest.approx(declared, abs=0.05)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("masc", "masc"),
        ("creaky_masc", "masc"),
        ("fem", "fem"),
        ("breathy_fem", "fem"),
        ("androgynous", "fem"),
    ],
)
def test_vowel_class_is_discrete(name: str, expected: str):
    assert vowel_class(PROFILES[name]) == expected


@pytest.mark.parametrize("vowel", VOWEL_NAMES)
def test_vowel_formants_resolve_from_the_right_table(vowel: str):
    assert vowel_formants(PROFILES["masc"], vowel) == VOWELS["masc"][vowel]
    assert vowel_formants(PROFILES["creaky_masc"], vowel) == VOWELS["masc"][vowel]
    assert vowel_formants(PROFILES["fem"], vowel) == VOWELS["fem"][vowel]
    assert vowel_formants(PROFILES["breathy_fem"], vowel) == VOWELS["fem"][vowel]

    andro = vowel_formants(PROFILES["androgynous"], vowel)
    for m, a, f in zip(VOWELS["masc"][vowel], andro, VOWELS["fem"][vowel], strict=True):
        assert a == pytest.approx(0.5 * (m + f))


def test_unknown_vowel_raises():
    with pytest.raises(KeyError):
        vowel_formants(PROFILES["masc"], "zzz")
    with pytest.raises(KeyError):
        vowel_track(PROFILES["masc"], "zzz", 0.4)
    with pytest.raises(KeyError):
        glide_track(PROFILES["masc"], ["a", "zzz"], 0.4)
    with pytest.raises(KeyError):
        morph_track(PROFILES["masc"], PROFILES["fem"], "zzz", 0.4)


def test_invalid_arguments_raise():
    with pytest.raises(ValueError, match="duration must be positive and finite"):
        vowel_track(PROFILES["masc"], "a", 0.0)
    with pytest.raises(ValueError, match="glide_track needs at least one vowel"):
        glide_track(PROFILES["masc"], [], 0.5)
    with pytest.raises(ValueError, match=r"steady_fraction must be in \[0, 1\)"):
        glide_track(PROFILES["masc"], ["a"], 0.5, steady_fraction=1.0)
    with pytest.raises(ValueError, match="duration must be positive and finite"):
        morph_track(PROFILES["masc"], PROFILES["fem"], "a", -1.0)
    with pytest.raises(ValueError, match="breakpoints must be at least 2"):
        morph_track(PROFILES["masc"], PROFILES["fem"], "a", 0.5, breakpoints=1)


# --------------------------------------------------------------------------- #
# Track builders: shape and hygiene
# --------------------------------------------------------------------------- #


def assert_track_is_sane(track, duration: float) -> dict[str, np.ndarray]:
    """Every builder must produce a track that samples cleanly on the frame grid."""
    assert track.duration == pytest.approx(duration)
    times = CONFIG.frame_times(duration)
    params = sampled(track, duration)
    assert set(params) == set(PARAM_NAMES)
    for name, values in params.items():
        assert values.shape == times.shape, name
        assert np.all(np.isfinite(values)), name
    assert np.all(params["f0"] > 0.0)
    assert np.all((params["oq"] > 0.0) & (params["oq"] < 1.0))
    assert np.all(params["av"] >= 0.0)
    assert np.all(params["ah"] >= 0.0)
    for i in range(1, 5):
        assert np.all(params[f"f{i}"] < params[f"f{i + 1}"])
    for i in range(1, 6):
        assert np.all(params[f"b{i}"] > 0.0)
        assert np.all(params[f"f{i}"] < CONFIG.sample_rate / 2.0)
    return params


@pytest.mark.parametrize("name", ALL_PROFILES)
@pytest.mark.parametrize("vowel", VOWEL_NAMES)
def test_vowel_track_builds_and_samples(name: str, vowel: str):
    duration = 0.6
    params = assert_track_is_sane(vowel_track(PROFILES[name], vowel, duration), duration)
    expected = vowel_formants(PROFILES[name], vowel)
    mid = len(params["f1"]) // 2
    for index, key in enumerate(("f1", "f2", "f3")):
        assert params[key][mid] == pytest.approx(expected[index])
    # F4/F5 stay with the profile.
    assert params["f4"][mid] == pytest.approx(PROFILES[name].formants[3])
    assert params["f5"][mid] == pytest.approx(PROFILES[name].formants[4])


@pytest.mark.parametrize("duration", [0.05, 0.15, 1.0, 3.0])
def test_vowel_track_survives_short_and_long_durations(duration: float):
    assert_track_is_sane(vowel_track(PROFILES["fem"], "i", duration), duration)


@pytest.mark.parametrize("name", ALL_PROFILES)
def test_vowel_track_ramps_amplitude_from_and_to_silence(name: str):
    profile = PROFILES[name]
    duration = 0.8
    track = vowel_track(profile, "a", duration)
    av = track.get("av")
    edges = av.sample(np.array([0.0, duration]))
    assert edges[0] == pytest.approx(0.0)
    assert edges[1] == pytest.approx(0.0)
    assert av.sample(np.array([duration / 2.0]))[0] == pytest.approx(profile.av)

    params = sampled(track, duration)
    onset = params["av"][: int(0.04 / (CONFIG.hop / CONFIG.sample_rate))]
    assert np.all(np.diff(onset) >= -1e-9)
    assert onset[0] < profile.av


def test_vowel_track_ramps_aspiration_when_present():
    profile = PROFILES["breathy_fem"]
    track = vowel_track(profile, "a", 0.8)
    edges = track.get("ah").sample(np.array([0.0, 0.8]))
    assert edges[0] == pytest.approx(0.0)
    assert edges[1] == pytest.approx(0.0)
    assert track.get("ah").sample(np.array([0.4]))[0] == pytest.approx(profile.ah)


@pytest.mark.parametrize("name", ALL_PROFILES)
def test_vowel_track_declination_is_gentle_and_centred(name: str):
    profile = PROFILES[name]
    duration = 1.0
    params = sampled(vowel_track(profile, "a", duration), duration)
    f0 = params["f0"]
    assert f0[-1] < f0.max()
    assert f0.max() / f0.min() - 1.0 < 0.10
    assert float(np.mean(f0)) == pytest.approx(profile.f0, rel=0.01)


# --------------------------------------------------------------------------- #
# Glides
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", ALL_PROFILES)
@pytest.mark.parametrize("vowels", [("a",), ("a", "i"), ("i", "a", "u"), ("u", "o", "a", "e", "i")])
def test_glide_track_builds_and_hits_targets_mid_segment(name: str, vowels: tuple[str, ...]):
    profile = PROFILES[name]
    duration = 1.5
    track = glide_track(profile, vowels, duration)
    assert_track_is_sane(track, duration)

    seg = duration / len(vowels)
    for k, vowel in enumerate(vowels):
        centre = np.array([(k + 0.5) * seg])
        expected = vowel_formants(profile, vowel)
        for index, key in enumerate(("f1", "f2", "f3")):
            assert track.get(key).sample(centre)[0] == pytest.approx(expected[index])


def test_glide_track_single_vowel_matches_vowel_track_formants():
    profile = PROFILES["masc"]
    duration = 0.7
    glide = sampled(glide_track(profile, ["e"], duration), duration)
    vowel = sampled(vowel_track(profile, "e", duration), duration)
    for key in ("f1", "f2", "f3", "b1", "b2", "b3"):
        assert np.allclose(glide[key], vowel[key])


def test_glide_track_transitions_are_smooth():
    duration = 1.5
    params = sampled(glide_track(PROFILES["masc"], ["i", "a", "u"], duration), duration)
    for key in ("f1", "f2", "f3"):
        assert float(np.max(np.abs(np.diff(params[key])))) < 60.0


def test_glide_track_holds_a_steady_portion_at_each_target():
    duration = 1.2
    vowels = ["a", "i"]
    params = sampled(glide_track(PROFILES["fem"], vowels, duration), duration)
    seg = duration / len(vowels)
    frame_dt = CONFIG.hop / CONFIG.sample_rate
    steady_frames = int(DEFAULT_STEADY_FRACTION * seg / frame_dt)
    # Around each centre the formants should be flat over most of the steady window.
    for k in range(len(vowels)):
        centre = int(((k + 0.5) * seg) / frame_dt)
        half = steady_frames // 3
        window = params["f2"][centre - half : centre + half]
        assert float(np.ptp(window)) < 1e-6


def test_glide_track_intrinsic_pitch_favours_high_vowels():
    duration = 1.2
    track = glide_track(PROFILES["masc"], ["a", "i"], duration)
    f0 = track.get("f0")
    low_centre = f0.sample(np.array([0.25 * duration]))[0]
    high_centre = f0.sample(np.array([0.75 * duration]))[0]
    # /i/ rides sharp relative to /a/ even though declination pushes the other way.
    assert high_centre > low_centre
    assert high_centre / low_centre < 1.10


def test_glide_track_ramps_amplitude():
    duration = 1.0
    track = glide_track(PROFILES["fem"], ["a", "u", "i"], duration)
    edges = track.get("av").sample(np.array([0.0, duration]))
    assert edges[0] == pytest.approx(0.0)
    assert edges[1] == pytest.approx(0.0)


# --------------------------------------------------------------------------- #
# Morphs
# --------------------------------------------------------------------------- #

MORPH_PAIRS = [("masc", "fem"), ("fem", "masc"), ("masc", "androgynous"), ("creaky_masc", "fem")]


@pytest.mark.parametrize(("a_name", "b_name"), MORPH_PAIRS)
@pytest.mark.parametrize("vowel", VOWEL_NAMES)
def test_morph_track_builds_and_samples(a_name: str, b_name: str, vowel: str):
    duration = 2.0
    a, b = PROFILES[a_name], PROFILES[b_name]
    assert_track_is_sane(morph_track(a, b, vowel, duration), duration)


@pytest.mark.parametrize(("a_name", "b_name"), MORPH_PAIRS)
def test_morph_endpoints_match_the_two_profiles(a_name: str, b_name: str):
    duration = 2.0
    a, b = PROFILES[a_name], PROFILES[b_name]
    track = morph_track(a, b, "a", duration)
    edges = np.array([0.0, duration])

    assert track.get("f0").sample(edges) == pytest.approx([a.f0, b.f0])
    for index, key in enumerate(("f1", "f2", "f3")):
        expected = [vowel_formants(a, "a")[index], vowel_formants(b, "a")[index]]
        assert track.get(key).sample(edges) == pytest.approx(expected)
    for index, key in enumerate(("f4", "f5"), start=3):
        expected = [a.formants[index], b.formants[index]]
        assert track.get(key).sample(edges) == pytest.approx(expected)
    for key in ("oq", "tl", "flutter", "jitter", "shimmer"):
        expected = [getattr(a, key), getattr(b, key)]
        assert track.get(key).sample(edges) == pytest.approx(expected)


def test_morph_av_and_ah_still_ramp_but_reach_profile_levels():
    duration = 2.0
    a, b = PROFILES["masc"], PROFILES["breathy_fem"]
    track = morph_track(a, b, "a", duration)
    edges = np.array([0.0, duration])
    assert track.get("av").sample(edges) == pytest.approx([0.0, 0.0])
    assert track.get("ah").sample(edges) == pytest.approx([0.0, 0.0])
    inner = np.array([0.06, duration - 0.06])
    av = track.get("av").sample(inner)
    assert av[0] == pytest.approx(a.av, abs=1.0)
    assert av[1] == pytest.approx(b.av, abs=1.0)
    assert track.get("ah").sample(np.array([duration - 0.06]))[0] > 0.5 * b.ah


def test_morph_sweeps_monotonically_between_the_voices():
    duration = 2.0
    a, b = PROFILES["masc"], PROFILES["fem"]
    params = sampled(morph_track(a, b, "a", duration), duration)
    for key in ("f0", "f1", "f2", "f3", "f4", "f5", "oq", "tl"):
        diffs = np.diff(params[key])
        assert np.all(diffs >= -1e-9), key
    assert params["f0"][0] < params["f0"][-1]
    # Aspiration also rises masc -> fem, apart from the offset ramp back to silence.
    frame_dt = CONFIG.hop / CONFIG.sample_rate
    interior = params["ah"][int(0.05 / frame_dt) : -int(0.05 / frame_dt)]
    assert np.all(np.diff(interior) >= -1e-9)
    assert interior[0] < interior[-1]


def test_morph_midpoint_sits_between_the_two_voices():
    duration = 2.0
    a, b = PROFILES["masc"], PROFILES["fem"]
    track = morph_track(a, b, "i", duration)
    mid = np.array([duration / 2.0])
    f0 = track.get("f0").sample(mid)[0]
    assert a.f0 < f0 < b.f0
    for index, key in enumerate(("f1", "f2", "f3")):
        value = track.get(key).sample(mid)[0]
        assert vowel_formants(a, "i")[index] < value < vowel_formants(b, "i")[index]


def test_morph_pitch_interpolation_modes():
    duration = 2.0
    a, b = PROFILES["masc"], PROFILES["fem"]
    mid = np.array([duration / 2.0])
    log_mid = morph_track(a, b, "a", duration).get("f0").sample(mid)[0]
    lin_mid = morph_track(a, b, "a", duration, log_pitch=False).get("f0").sample(mid)[0]
    assert lin_mid == pytest.approx(0.5 * (a.f0 + b.f0), rel=0.02)
    # Constant-semitone-rate pitch travel sits below the arithmetic mean.
    assert log_mid < lin_mid
    assert log_mid == pytest.approx(np.sqrt(a.f0 * b.f0), rel=0.02)


def test_morph_breakpoint_count_barely_changes_the_path():
    duration = 2.0
    a, b = PROFILES["masc"], PROFILES["fem"]
    coarse = sampled(morph_track(a, b, "a", duration, breakpoints=5), duration)
    fine = sampled(morph_track(a, b, "a", duration, breakpoints=9), duration)
    for key in ("f0", "f1", "f2", "f3", "oq", "tl"):
        span = abs(getattr(b, key, 0.0) - getattr(a, key, 0.0)) or 1.0
        assert float(np.max(np.abs(coarse[key] - fine[key]))) < 0.05 * span


def test_morph_of_identical_profiles_is_a_steady_vowel():
    duration = 1.0
    a = PROFILES["fem"]
    params = sampled(morph_track(a, a, "u", duration), duration)
    for index, key in enumerate(("f1", "f2", "f3")):
        assert np.allclose(params[key], vowel_formants(a, "u")[index])
    assert np.allclose(params["f0"], a.f0)


def test_morph_accepts_lerped_profiles_via_the_formant_heuristic():
    """An unregistered profile still resolves a vowel class, so morphs chain."""
    duration = 1.0
    middle = VoiceProfile.lerp(PROFILES["masc"], PROFILES["fem"], 0.5)
    assert 0.0 < vowel_blend(middle) < 1.0
    assert_track_is_sane(morph_track(PROFILES["masc"], middle, "e", duration), duration)
    assert_track_is_sane(vowel_track(middle, "e", duration), duration)
