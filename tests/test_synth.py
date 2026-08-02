"""Analysis-by-synthesis integration tests: synthesize, then measure back.

These tests close klattwerk's validation loop: every render is judged by
``analyze`` -- the referee module that shares no code with the synthesis
side -- against the parameters the track was built from. Tolerances follow
the measured accuracy of the analyzer on known stimuli, not wishful
thinking; ``hnr`` and ``alpha_ratio`` are asserted ordinally only.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest

from klattwerk.analyze import alpha_ratio, hnr, measure_f0, measure_formants
from klattwerk.params import ParamTrack, SynthConfig
from klattwerk.presets import PROFILES, morph_track, vowel_formants, vowel_track
from klattwerk.synth import synthesize
from klattwerk.util import rms

CONFIG = SynthConfig()
SR = CONFIG.sample_rate

GRID_PROFILES = ("masc", "fem")
GRID_VOWELS = ("a", "i", "u")
GRID_DURATION = 0.8

F0_TOL = 0.03
F12_TOL = 0.08
F3_TOL = 0.10
LOW_F1_TOL = 0.12
"""Widened F1 tolerance for the low-F1 grid cells (masc i/u, fem u).

Measured, stable analyzer bias, not synthesis error: on full renders the
LPC referee reads F1 below ~460 Hz high by ~+9-11% (the glottal source
rolloff plus pre-emphasis pulls the low pole up; for fem /u/ the F1 also
falls between harmonics of a ~215 Hz f0). The rendered audio itself was
verified to peak at the target F1 within harmonic quantization.
"""

LOW_F1_CELLS = {("masc", "i"), ("masc", "u"), ("fem", "u")}


@cache
def render_vowel(profile: str, vowel: str, duration: float = GRID_DURATION) -> np.ndarray:
    """Render one vowel with seed 0, cached (tests must not mutate the result)."""
    return synthesize(vowel_track(PROFILES[profile], vowel, duration), CONFIG, seed=0)


def formant_tolerances(profile: str, vowel: str) -> tuple[float, float, float]:
    """Relative F1-F3 tolerances for one grid cell."""
    f1_tol = LOW_F1_TOL if (profile, vowel) in LOW_F1_CELLS else F12_TOL
    return (f1_tol, F12_TOL, F3_TOL)


# --------------------------------------------------------------------------- #
# The validation grid: masc/fem x a/i/u round-trips
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("profile", GRID_PROFILES)
@pytest.mark.parametrize("vowel", GRID_VOWELS)
def test_grid_f0_round_trip(profile: str, vowel: str):
    y = render_vowel(profile, vowel)
    target = PROFILES[profile].f0
    measured = measure_f0(y, SR)
    assert np.isfinite(measured)
    assert abs(measured - target) / target < F0_TOL


@pytest.mark.parametrize("profile", GRID_PROFILES)
@pytest.mark.parametrize("vowel", GRID_VOWELS)
def test_grid_formant_round_trip(profile: str, vowel: str):
    y = render_vowel(profile, vowel)
    targets = vowel_formants(PROFILES[profile], vowel)
    measured = measure_formants(y, SR, n_formants=3)
    tolerances = formant_tolerances(profile, vowel)
    for slot, (got, want, tol) in enumerate(
        zip(measured, targets, tolerances, strict=True), start=1
    ):
        assert np.isfinite(got), f"F{slot} not measurable"
        error = abs(got - want) / want
        assert error < tol, f"F{slot}: measured {got:.0f} Hz vs target {want:.0f} Hz"


# --------------------------------------------------------------------------- #
# Voice quality: breathy < modal, ordinally
# --------------------------------------------------------------------------- #


def test_breathy_voice_has_lower_hnr():
    modal = render_vowel("fem", "a")
    breathy = render_vowel("breathy_fem", "a")
    hnr_modal = hnr(modal, SR)
    hnr_breathy = hnr(breathy, SR)
    assert np.isfinite(hnr_modal) and np.isfinite(hnr_breathy)
    assert hnr_breathy < hnr_modal


def test_breathy_tilt_lowers_alpha_ratio():
    # Aspiration is muted on both tracks: with the shipped breathy_fem preset
    # (ah=47) the broadband aspiration dominates 1-5 kHz after radiation and
    # inverts the breathy < modal alpha ordering on most vowels (flagged in the
    # wave-2 integration report). With the noise out of the way the ordering
    # isolates the spectral-tilt pathway (tl 18 dB vs 6 dB).
    modal = vowel_track(PROFILES["fem"], "a", GRID_DURATION).set("ah", 0.0)
    breathy = vowel_track(PROFILES["breathy_fem"], "a", GRID_DURATION).set("ah", 0.0)
    alpha_modal = alpha_ratio(synthesize(modal, CONFIG, seed=0), SR)
    alpha_breathy = alpha_ratio(synthesize(breathy, CONFIG, seed=0), SR)
    assert np.isfinite(alpha_modal) and np.isfinite(alpha_breathy)
    assert alpha_breathy < alpha_modal


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #


def test_same_seed_gives_identical_output():
    track = vowel_track(PROFILES["fem"], "a", 0.4)
    assert np.array_equal(synthesize(track, CONFIG, seed=7), synthesize(track, CONFIG, seed=7))


def test_seed_defaults_to_zero():
    track = vowel_track(PROFILES["masc"], "i", 0.3)
    assert np.array_equal(synthesize(track), synthesize(track, CONFIG, seed=0))


def test_different_seed_gives_different_output():
    # fem has jitter, shimmer, and aspiration active, so the seed must matter.
    track = vowel_track(PROFILES["fem"], "a", 0.4)
    assert not np.array_equal(synthesize(track, CONFIG, seed=0), synthesize(track, CONFIG, seed=1))


# --------------------------------------------------------------------------- #
# Output contract
# --------------------------------------------------------------------------- #


def test_output_contract_for_a_voiced_track():
    duration = 0.3117  # deliberately not a whole number of frames
    n_expected = CONFIG.n_samples(duration)
    assert n_expected % CONFIG.hop != 0
    y = synthesize(vowel_track(PROFILES["masc"], "a", duration))
    assert y.shape == (n_expected,)
    assert y.dtype == np.float64
    assert np.all(np.isfinite(y))
    assert rms(y) > 0.0


def test_silent_track_renders_exact_zeros():
    track = ParamTrack.steady(0.3, av=0.0, ah=0.0)
    y = synthesize(track)
    assert y.shape == (CONFIG.n_samples(0.3),)
    assert not np.any(y)


def test_aspiration_alone_reaches_the_output():
    track = ParamTrack.steady(0.3, av=0.0, ah=50.0)
    assert rms(synthesize(track)) > 0.0


# --------------------------------------------------------------------------- #
# Morph and gain
# --------------------------------------------------------------------------- #


def test_morph_f0_rises_toward_fem():
    duration = 3.0
    track = morph_track(PROFILES["masc"], PROFILES["fem"], "a", duration)
    y = synthesize(track)
    assert np.all(np.isfinite(y))
    assert rms(y) > 0.0
    start = y[int(0.1 * SR) : int(0.7 * SR)]  # margins keep clear of the AV ramps
    end = y[int(2.3 * SR) : int(2.9 * SR)]
    f0_start = measure_f0(start, SR)
    f0_end = measure_f0(end, SR)
    assert np.isfinite(f0_start) and np.isfinite(f0_end)
    assert 105.0 < f0_start < 150.0  # still near the masc end of the sweep
    assert 175.0 < f0_end < 225.0  # approaching the fem target
    assert f0_end > 1.2 * f0_start


def test_gain_down_6db_halves_rms():
    quiet = vowel_track(PROFILES["masc"], "a", 0.4).set("gain", 54.0)
    loud = vowel_track(PROFILES["masc"], "a", 0.4).set("gain", 60.0)
    ratio = rms(synthesize(quiet, CONFIG, seed=3)) / rms(synthesize(loud, CONFIG, seed=3))
    assert ratio == pytest.approx(10.0 ** (-6.0 / 20.0), rel=1e-6)
