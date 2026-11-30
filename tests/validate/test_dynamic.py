from __future__ import annotations

from pathlib import Path

import numpy as np

from klattwerk.model.render import render_voice
from klattwerk.spec import load_voice_spec
from klattwerk.spec.model import Trajectory
from klattwerk.validate import load_profile, run_case
from klattwerk.validate.dynamic import (
    blind_tracks_from_wav,
    click_ratio_at_knots,
    count_identity_swaps,
    latency_corrected_rmse,
)

DYNAMIC_FIXTURE = Path("fixtures/voices/v-a-to-v-u-trajectories-48k.yaml")


def test_latency_search_recovers_a_shifted_linear_track() -> None:
    target = Trajectory((0.0, 1.0), (100.0, 200.0))
    times = np.linspace(0.2, 0.8, 21)
    observed = target.evaluate(times - 0.05)
    result = latency_corrected_rmse(times, observed, target)
    assert result is not None
    assert abs(result.lag_s - 0.05) < 1e-9
    assert result.rmse < 1e-10


def test_identity_swap_detector_ignores_gaps_but_catches_reversal() -> None:
    tracks = np.array([[300.0, np.nan, 2200.0], [300.0, 2500.0, 2200.0]])
    assert count_identity_swaps(tracks) == 1


def test_dynamic_fixture_has_trackable_f0_and_no_reported_identity_swaps(
    tmp_path: Path,
) -> None:
    artifacts = run_case(
        DYNAMIC_FIXTURE,
        tmp_path / "dynamic",
        profile_id="mvp-dynamic-safe-v1",
    )
    profile = load_profile("mvp-dynamic-safe-v1")
    tracks = blind_tracks_from_wav(artifacts.output_dir / "render.wav", profile)
    spec = load_voice_spec(DYNAMIC_FIXTURE)
    f0_error = latency_corrected_rmse(tracks.f0_times_s, tracks.f0_hz, spec.source.f0_hz)
    assert f0_error is not None
    assert f0_error.rmse < 10.0
    assert abs(f0_error.lag_s) <= 0.20
    assert count_identity_swaps(tracks.formants_hz) == 0
    thresholds = (80.0, 80.0, 30.0, 30.0)
    for slot, threshold in enumerate(thresholds):
        error = latency_corrected_rmse(
            tracks.formant_times_s,
            tracks.formants_hz[:, slot],
            spec.tract.oral_formants[slot].frequency_hz,
        )
        assert error is not None
        assert error.rmse < threshold
    assert (
        latency_corrected_rmse(
            tracks.formant_times_s,
            tracks.formants_hz[:, 4],
            spec.tract.oral_formants[4].frequency_hz,
        )
        is None
    )


def test_dynamic_knots_do_not_create_click_outliers() -> None:
    spec = load_voice_spec(DYNAMIC_FIXTURE)
    rendered = render_voice(spec)
    knot_times = sorted(
        {
            time
            for formant in spec.tract.oral_formants
            for trajectory in (formant.frequency_hz, formant.bandwidth_hz)
            for time in trajectory.times_s[1:-1]
        }
    )
    ratio = click_ratio_at_knots(
        rendered.waveform,
        spec.render.sample_rate_hz,
        knot_times,
    )
    assert ratio < 8.0
