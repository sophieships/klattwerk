"""Gate 3 rate-equivalence suite: 44.1 kHz and 48 kHz agree at the metric level.

The two supported base rates are different discretizations of the same continuous-time
model, so the comparison is *metric-level*, never sample-level (the sample grids do not
even share instants). What must agree exactly, and what must agree approximately, are
different claims:

- **exactly (bit-level)**: the cycle schedule's target-cycle content. The phase integral,
  the §5.4 solver, and the perturbation resolution are defined in continuous time with no
  reference to any sample rate; only the trailing decimator guard (and with it the
  guard-cycle count) is rate-dependent. Identical target periods at both rates are the
  strongest available evidence that no period was ever rounded to a sample grid (§5.2);
- **approximately**: energy metrics of the rendered audio. The periodic stem is
  band-limited well below both Nyquist frequencies by the cascade and the source rolloff,
  so its steady-state RMS moves only by residual out-of-band energy; aspiration is white
  with per-sample unit variance, so its expected RMS is rate-independent by construction
  (§10.3-§10.4) while its realized RMS differs by finite-draw fluctuation between the
  different-length draws.

Thresholds print their achieved margin via ``_assert_within`` (visible with ``-s``).
"""

from __future__ import annotations

import math

from klattwerk.model import constants
from klattwerk.model.render import render_voice
from klattwerk.model.wav import level_metrics
from klattwerk.spec.model import (
    FlutterSpec,
    FormantSpec,
    JitterSpec,
    RenderSettings,
    ShimmerSpec,
    SourceSpec,
    TractSpec,
    Trajectory,
    VoiceSpec,
)


def _assert_within(name: str, measured: float, limit: float) -> None:
    """Assert ``measured <= limit`` and print the achieved margin for the reviewer."""
    headroom = math.inf if measured == 0.0 else limit / measured
    line = f"[margin] {name}: measured={measured:.6e} limit={limit:.3e} headroom={headroom:.3g}x"
    print(line)
    assert measured <= limit, line


#: Relative steady-state RMS disagreement of the periodic stem between the two rates.
#: The stem is band-limited far below both Nyquist frequencies (source rolloff, tilt,
#: cascade), so only residual out-of-band energy and decimator passband ripple remain; a
#: hidden normalization or a rate-dependent gain would be an O(1) disagreement.
PERIODIC_RMS_RELATIVE_LIMIT = 1e-3
#: Relative steady-state RMS disagreement of the full waveform. Deliberately looser: the
#: aspiration stem is white to Nyquist BY CONTRACT (§10.4 — flat, never shaped by the
#: decimator), so the cascade integrates it over a genuinely different bandwidth at each
#: rate, and the two different-length draws differ by finite-sample variance on top.
#: Measured ~0.8% with aspiration 24 dB below voicing; this bounds it without treating a
#: contractual rate dependence as a defect.
WAVEFORM_RMS_RELATIVE_LIMIT = 0.03

DURATION_S = 0.5
F0_HZ = 123.4


def _make_spec(sample_rate_hz: int, *, jitter_pct: float, shimmer_pct: float) -> VoiceSpec:
    """The same voice at a given base rate; everything else held fixed."""
    render = RenderSettings(
        sample_rate_hz=int(sample_rate_hz),
        duration_s=DURATION_S,
        source_oversample_factor=constants.OVERSAMPLE_DEFAULT,
        seed=17,
        output_gain_db=Trajectory.constant(0.0),
        headroom_policy="error",
    )
    source = SourceSpec(
        f0_hz=Trajectory.constant(F0_HZ),
        open_quotient=Trajectory.constant(0.6),
        tilt_db_at_3khz=Trajectory.constant(6.0),
        voicing_gain_db=Trajectory.constant(-6.0),
        aspiration_gain_db=Trajectory.constant(-30.0),
        jitter=JitterSpec(
            metric="local",
            target_pct=float(jitter_pct),
            distribution="uniform",
            max_period_deviation_pct=10.0,
        ),
        shimmer=ShimmerSpec(
            metric="local",
            target_pct=float(shimmer_pct),
            distribution="log_uniform",
            max_amplitude_deviation_pct=40.0,
        ),
        flutter=FlutterSpec(model="klatt_1990_three_sine", amount_pct=0.0),
    )
    tract = TractSpec(
        topology="cascade",
        oral_formants=tuple(
            FormantSpec(
                frequency_hz=Trajectory.constant(f_hz),
                bandwidth_hz=Trajectory.constant(b_hz),
            )
            for f_hz, b_hz in zip(
                (700.0, 1200.0, 2600.0, 3300.0, 4200.0),
                (80.0, 90.0, 150.0, 200.0, 250.0),
                strict=True,
            )
        ),
    )
    return VoiceSpec(
        schema_version=constants.SCHEMA_VERSION,
        model_version=constants.MODEL_VERSION,
        render=render,
        source=source,
        tract=tract,
        analysis_request=None,
    )


def test_cycle_schedule_is_rate_independent_bit_for_bit() -> None:
    """Target periods, multipliers, and OQ latches are identical at 44.1 and 48 kHz.

    The schedule lives in continuous time (§5.2, §5.4): only the rate-dependent
    trailing guard may differ. Runs with jitter and shimmer active so the perturbation
    resolution — including the §11.7 fixed point — is part of the claim.
    """
    at_44k1 = render_voice(_make_spec(44100, jitter_pct=1.0, shimmer_pct=3.0))
    at_48k = render_voice(_make_spec(48000, jitter_pct=1.0, shimmer_pct=3.0))

    schedule_a = at_44k1.source.schedule
    schedule_b = at_48k.source.schedule
    assert schedule_a.n_target_cycles == schedule_b.n_target_cycles
    assert schedule_a.region_s == schedule_b.region_s
    assert (
        schedule_a.target_periods_s().tobytes() == schedule_b.target_periods_s().tobytes()
    )
    assert (
        schedule_a.target_amplitudes().tobytes() == schedule_b.target_amplitudes().tobytes()
    )
    n_target = schedule_a.n_target_cycles
    for event_a, event_b in zip(
        schedule_a.events[:n_target], schedule_b.events[:n_target], strict=True
    ):
        assert event_a.start_time_s == event_b.start_time_s
        assert event_a.period_multiplier == event_b.period_multiplier
        assert event_a.open_quotient == event_b.open_quotient
        assert event_a.shimmer_gain == event_b.shimmer_gain

    assert at_44k1.source.jitter is not None and at_48k.source.jitter is not None
    assert at_44k1.source.jitter.achieved_pct == at_48k.source.jitter.achieved_pct
    assert at_44k1.source.shimmer is not None and at_48k.source.shimmer is not None
    assert at_44k1.source.shimmer.achieved_pct == at_48k.source.shimmer.achieved_pct


def test_rates_agree_at_the_metric_level() -> None:
    """Steady-state RMS of waveform and periodic stem agree across rates (§3.1)."""
    at_44k1 = render_voice(_make_spec(44100, jitter_pct=0.0, shimmer_pct=0.0))
    at_48k = render_voice(_make_spec(48000, jitter_pct=0.0, shimmer_pct=0.0))

    for name, series_a, series_b, limit in (
        ("waveform", at_44k1.waveform, at_48k.waveform, WAVEFORM_RMS_RELATIVE_LIMIT),
        (
            "periodic stem",
            at_44k1.source.periodic,
            at_48k.source.periodic,
            PERIODIC_RMS_RELATIVE_LIMIT,
        ),
    ):
        rms_a = level_metrics(series_a, 44100, DURATION_S).rms_steady_state
        rms_b = level_metrics(series_b, 48000, DURATION_S).rms_steady_state
        assert rms_a > 0.0 and rms_b > 0.0
        relative = abs(rms_a - rms_b) / max(rms_a, rms_b)
        _assert_within(f"44.1/48 kHz steady-state RMS ({name})", relative, limit)

    n_expected_44k1 = round(DURATION_S * 44100)
    n_expected_48k = round(DURATION_S * 48000)
    assert at_44k1.waveform.size == n_expected_44k1
    assert at_48k.waveform.size == n_expected_48k
