from __future__ import annotations

from dataclasses import replace

import pytest

from klattwerk.validate.profile import load_profile, profile_sha256


def test_profile_hash_is_stable_and_covers_analysis_settings() -> None:
    profile = load_profile("mvp-voice-safe-v1")
    assert profile_sha256(profile) == profile_sha256(load_profile(profile.profile_id))
    changed = replace(profile, analysis={**profile.analysis, "f0_max_hz": 499.0})
    assert profile_sha256(changed) != profile_sha256(profile)


def test_profile_builds_one_generic_target_blind_configuration() -> None:
    profile = load_profile("mvp-perturbation-safe-v1")
    analysis = profile.analysis_profile()
    assert analysis.profile_name == profile.profile_id
    assert analysis.f0_min_hz == 50.0
    assert analysis.f0_max_hz == 500.0


def test_unknown_profile_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown validation profile"):
        load_profile("condition-encoded-answer")
