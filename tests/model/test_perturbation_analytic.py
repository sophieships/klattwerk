"""Gate 3 exactness suite: local jitter and shimmer at the event level (model-v1 §11, §12).

The claim under test is *event-level exactness*: the realized local metric of the finite
rendered sequence — not its expectation, not a seed average — equals the requested target
to 1e-6 percentage points, for every seed. The reference metrics used here are re-derived
directly from the Praat local definitions transcribed in model-v1 §11.1 and §12.1 and
never call production code; a disagreement is a finding, not something to tune around.

Covered requirements:

- realized local jitter equals targets {0, 0.2, 0.5, 1.0, 2.0} % to <= 1e-6 percentage
  points on the realized period sequence, for 20 seeds each (§11.6);
- realized local shimmer equals targets {0, 1, 3, 5, 10} % likewise, on the multiplier
  sequence itself — the strict source-domain target of §12.1 — for 20 seeds each;
- ``mean(q_k) = 1`` over target cycles to <= 1e-12, so shimmer provably leaves the
  requested mean voicing gain untouched (§12.3);
- the centered deviate sequence has zero mean to floating-point tolerance (§11.4, §12.2);
- no multiplier is clipped: realized extremes sit strictly inside the declared maximum
  deviation — resting exactly on the bound is the signature of clipping (§11.5, §12.4);
- both sides of the feasibility boundary: a target just beyond the reachable maximum is a
  structured refusal with the right ``ModelErrorCode`` and a useful context payload; a
  target just inside still resolves exactly (§11.5, §12.4, §17);
- fewer than two complete cycles with a nonzero target raises the insufficient-cycles
  code (§11.7, §12.5);
- the §11.7 cycle-count fixed point converges and the resolved count is stable under a
  small target change;
- cross-control stream independence (§10.2): toggling jitter/shimmer leaves the
  aspiration sample sequence bit-identical, toggling aspiration leaves the jitter and
  shimmer multiplier sequences bit-identical, and extending the duration leaves the
  aspiration prefix bit-identical. ``render_source`` belongs to a later integration gate,
  so aspiration samples are realized here exactly as §10.4 defines them: the
  ``aspiration`` stream prefix under the §10.3 unit-variance mapping;
- a zero target consumes no values from its stream, verified by comparing the generator
  state of every stream the resolvers opened against a freshly derived one.

Bit-identity is asserted via ``ndarray.tobytes()`` — literal byte equality, never a
floating-point tolerance.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from klattwerk.model import constants
from klattwerk.model import perturbation as perturbation_module
from klattwerk.model.errors import ModelError, ModelErrorCode
from klattwerk.model.perturbation import (
    JitterResolution,
    resolve_jitter,
    resolve_shimmer,
)
from klattwerk.model.rng import Xoshiro256StarStar, open_stream
from klattwerk.model.schedule import CycleSchedule, PhaseIntegral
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

# --- Gate 3 thresholds ---------------------------------------------------------------

#: Analytic release threshold: |achieved - target| in percentage points (src spec §12.9).
EXACTNESS_LIMIT_PCT = 1e-6
#: Measured local jitter at a zero target on a stationary baseline: solver noise only.
ZERO_TARGET_JITTER_LIMIT_PCT = 1e-6
#: |mean(q_k) - 1| over target cycles (model-v1 §12.3).
SHIMMER_MEAN_ONE_LIMIT = 1e-12
#: |mean(z_k - c)| of the exactly centered finite deviate sequence (§11.4, §12.2).
CENTERED_MEAN_LIMIT = 1e-15
#: Recorded ``achieved_pct`` versus this suite's independent metric on the same sequence.
METRIC_CONSISTENCY_LIMIT_PCT = 1e-12

# --- fixtures ---------------------------------------------------------------------------

#: 20 seeds per target: exactness is a per-seed claim, never an average over seeds.
SEEDS: tuple[int, ...] = tuple(range(20))
JITTER_TARGETS_PCT: tuple[float, ...] = (0.0, 0.2, 0.5, 1.0, 2.0)
SHIMMER_TARGETS_PCT: tuple[float, ...] = (0.0, 1.0, 3.0, 5.0, 10.0)

#: Constant stationary baselines (§11.9: strict jitter conformance is defined on
#: stationary profiles); frequencies land off every sample grid on purpose. Durations end
#: half a period past the last complete cycle so the complete-cycle count cannot flip
#: under the deviation-bounded jitter used here (|m_k - 1| stays far below half a cycle).
JITTER_F0_HZ = 127.3
JITTER_N_CYCLES = 40
JITTER_DURATION_S = (JITTER_N_CYCLES + 0.5) / JITTER_F0_HZ
SHIMMER_F0_HZ = 137.0
SHIMMER_N_CYCLES = 60
SHIMMER_DURATION_S = (SHIMMER_N_CYCLES + 0.5) / SHIMMER_F0_HZ

#: Deviation bounds chosen so every exactness target is comfortably feasible; the
#: feasibility boundary itself is probed by the dedicated boundary tests below.
JITTER_MAX_DEV_PCT = 10.0
SHIMMER_MAX_DEV_PCT = 40.0


# --- independent reference formulas (derived from model-v1 §11.1 / §12.1, [PRAAT]) -------


def _ref_local_jitter_pct(periods_s: np.ndarray) -> float:
    """Praat local jitter of a finite period sequence, in percent (model-v1 §11.1).

    ``J_local = 100 * mean_{k=1..N-1} |T_k - T_{k-1}| / mean_{k=0..N-1} T_k``: the
    numerator averages the ``N - 1`` absolute successive differences, the denominator
    averages all ``N`` periods, both over the same declared cycle set. Re-derived from
    the published definition; calls no production code.

    Parameters
    ----------
    periods_s
        Consecutive periods ``T_0 .. T_{N-1}`` in seconds, ``N >= 2``.

    Returns
    -------
    float
        Local jitter in percent of the mean period.
    """
    periods = np.asarray(periods_s, dtype=np.float64)
    assert periods.size >= 2, "the local jitter metric requires at least two periods"
    return 100.0 * float(np.mean(np.abs(np.diff(periods)))) / float(np.mean(periods))


def _ref_local_shimmer_pct(amplitudes: np.ndarray) -> float:
    """Praat local shimmer of a finite amplitude sequence, in percent (model-v1 §12.1).

    ``S_local = 100 * mean_{k=1..N-1} |A_k - A_{k-1}| / mean_{k=0..N-1} A_k``, evaluated
    on the multiplier sequence itself (``A_k = q_k``, the strict source-domain target).
    Re-derived from the published definition; calls no production code.

    Parameters
    ----------
    amplitudes
        Per-cycle amplitudes ``A_0 .. A_{N-1}``, ``N >= 2``.

    Returns
    -------
    float
        Local shimmer in percent of the mean amplitude.
    """
    values = np.asarray(amplitudes, dtype=np.float64)
    assert values.size >= 2, "the local shimmer metric requires at least two amplitudes"
    return 100.0 * float(np.mean(np.abs(np.diff(values)))) / float(np.mean(values))


def _ref_shimmer_gains(z_target: np.ndarray, scale: float) -> np.ndarray:
    """Mean-one shimmer multipliers at a scale, per the §12.3 construction.

    ``q_k = exp(s * z_k) / mean(exp(s * z))`` over the target cycles: center first (done
    by the caller), exponentiate, renormalize. Independent re-derivation for the
    feasibility-boundary computation; calls no production code.

    Parameters
    ----------
    z_target
        Centered target-cycle deviates.
    scale
        Log-domain scale ``s >= 0``.

    Returns
    -------
    numpy.ndarray
        Mean-one multipliers over the target cycles.
    """
    q_raw = np.exp(scale * z_target)
    return q_raw / float(np.mean(q_raw))


def _ref_largest_shimmer_scale(z_target: np.ndarray, deviation_bound: float) -> float:
    """Largest scale whose renormalized gains satisfy the §12.4 deviation constraint.

    ``max_k |q_k - 1|`` is increasing in the scale for the §12.3 construction, so the
    boundary is bracketed by doubling and bisected to relative width 1e-15 — an
    independent numerical solve of the constraint boundary, used only to place targets on
    both sides of feasibility.

    Parameters
    ----------
    z_target
        Centered target-cycle deviates, not all identical.
    deviation_bound
        ``max_amplitude_deviation_pct / 100``.

    Returns
    -------
    float
        The largest constraint-satisfying scale, on the feasible side of the boundary.
    """

    def deviation(scale: float) -> float:
        return float(np.max(np.abs(_ref_shimmer_gains(z_target, scale) - 1.0)))

    hi = 1.0
    while deviation(hi) <= deviation_bound:
        hi *= 2.0
    lo = 0.0
    for _ in range(200):
        if hi - lo <= 1e-15 * hi:
            break
        mid = 0.5 * (lo + hi)
        if deviation(mid) <= deviation_bound:
            lo = mid
        else:
            hi = mid
    return lo


# --- spec construction helpers ------------------------------------------------------------


def _tract() -> TractSpec:
    """A fixed five-formant cascade; the perturbation layer never reads it."""
    frequencies_hz = (500.0, 1500.0, 2500.0, 3500.0, 4500.0)
    bandwidths_hz = (60.0, 90.0, 120.0, 175.0, 250.0)
    return TractSpec(
        topology="cascade",
        oral_formants=tuple(
            FormantSpec(
                frequency_hz=Trajectory.constant(f_hz),
                bandwidth_hz=Trajectory.constant(b_hz),
            )
            for f_hz, b_hz in zip(frequencies_hz, bandwidths_hz, strict=True)
        ),
    )


def _make_spec(
    *,
    seed: int,
    duration_s: float,
    f0_hz: float,
    jitter_pct: float,
    shimmer_pct: float,
    jitter_dev_pct: float = JITTER_MAX_DEV_PCT,
    shimmer_dev_pct: float = SHIMMER_MAX_DEV_PCT,
    aspiration_gain_db: float = -24.0,
) -> VoiceSpec:
    """Build a resolved voice specification around the perturbation controls under test.

    Parameters
    ----------
    seed
        Root seed for the named PRNG streams.
    duration_s
        Logical render duration; right edge of the realization region (§11.2).
    f0_hz
        Constant baseline fundamental in Hz (flutter is off: §11.9 strict conformance).
    jitter_pct, shimmer_pct
        Requested local metrics in percent; 0 disables the control.
    jitter_dev_pct, shimmer_dev_pct
        Declared maximum deviations ``max_period_deviation_pct`` /
        ``max_amplitude_deviation_pct``.
    aspiration_gain_db
        Aspiration source gain; varied by the cross-control independence tests.

    Returns
    -------
    VoiceSpec
        A fully resolved specification.
    """
    render = RenderSettings(
        sample_rate_hz=constants.DEFAULT_SAMPLE_RATE_HZ,
        duration_s=float(duration_s),
        source_oversample_factor=constants.OVERSAMPLE_DEFAULT,
        seed=int(seed),
        output_gain_db=Trajectory.constant(0.0),
        headroom_policy="error",
    )
    source = SourceSpec(
        f0_hz=Trajectory.constant(f0_hz),
        open_quotient=Trajectory.constant(0.6),
        tilt_db_at_3khz=Trajectory.constant(0.0),
        voicing_gain_db=Trajectory.constant(-6.0),
        aspiration_gain_db=Trajectory.constant(aspiration_gain_db),
        jitter=JitterSpec(
            metric="local",
            target_pct=float(jitter_pct),
            distribution="uniform",
            max_period_deviation_pct=float(jitter_dev_pct),
        ),
        shimmer=ShimmerSpec(
            metric="local",
            target_pct=float(shimmer_pct),
            distribution="log_uniform",
            max_amplitude_deviation_pct=float(shimmer_dev_pct),
        ),
        flutter=FlutterSpec(model="klatt_1990_three_sine", amount_pct=0.0),
    )
    return VoiceSpec(
        schema_version=constants.SCHEMA_VERSION,
        model_version=constants.MODEL_VERSION,
        render=render,
        source=source,
        tract=_tract(),
        analysis_request=None,
    )


def _horizon_s(spec: VoiceSpec) -> float:
    """Scheduling horizon: the render interval plus the decimator trailing guard (§15.4)."""
    factor = spec.render.source_oversample_factor
    guard_s = constants.DECIMATOR_GROUP_DELAY_SAMPLES[factor] / (
        factor * spec.render.sample_rate_hz
    )
    return spec.render.duration_s + guard_s


def _resolve_jitter_for(spec: VoiceSpec) -> tuple[CycleSchedule, JitterResolution]:
    """Run the production jitter resolution for a spec (flutter is 0 in every fixture)."""
    phase = PhaseIntegral(spec.source.f0_hz, spec.source.flutter.amount_pct)
    return resolve_jitter(phase, spec, horizon_s=_horizon_s(spec))


def _assert_within(name: str, measured: float, limit: float) -> None:
    """Assert ``measured <= limit`` and print the achieved margin for the reviewer."""
    headroom = math.inf if measured == 0.0 else limit / measured
    line = f"[margin] {name}: measured={measured:.6e} limit={limit:.3e} headroom={headroom:.3g}x"
    print(line)
    assert measured <= limit, line


# --- exactness: jitter --------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("target_pct", JITTER_TARGETS_PCT)
def test_jitter_realized_metric_is_exact(target_pct: float, seed: int) -> None:
    """Realized local jitter equals the target to 1e-6 pp for every seed (§11.6).

    The metric is computed by this suite's own §11.1 transcription on the schedule's
    realized period sequence. Also verified per seed: the recorded resolution is honest
    (multipliers reconstruct bit-identically from the ``jitter`` stream prefix, the
    centering constant is the exact finite-sequence mean, the centered deviates have
    zero mean) and no multiplier was clipped (§11.4, §11.5).
    """
    spec = _make_spec(
        seed=seed,
        duration_s=JITTER_DURATION_S,
        f0_hz=JITTER_F0_HZ,
        jitter_pct=target_pct,
        shimmer_pct=0.0,
    )
    schedule, resolution = _resolve_jitter_for(spec)
    assert resolution.n_target_cycles == JITTER_N_CYCLES
    assert resolution.region_s == (0.0, JITTER_DURATION_S)
    assert np.all(resolution.multipliers > 0.0)

    measured_pct = _ref_local_jitter_pct(schedule.target_periods_s())

    if target_pct == 0.0:
        # §11.7 zero target: s = 0, every multiplier exactly 1, and the only realized
        # jitter is cycle-boundary solver noise on the stationary baseline.
        assert resolution.solved_scale == 0.0
        assert resolution.centering_constant == 0.0
        ones = np.ones(resolution.multipliers.size, dtype=np.float64)
        assert resolution.multipliers.tobytes() == ones.tobytes()
        print(f"[exact] jitter target=0.0 seed={seed} abs_err_pp={measured_pct:.3e}")
        _assert_within(
            f"zero-target realized jitter (seed={seed})",
            measured_pct,
            ZERO_TARGET_JITTER_LIMIT_PCT,
        )
        return

    error_pp = abs(measured_pct - target_pct)
    print(f"[exact] jitter target={target_pct} seed={seed} abs_err_pp={error_pp:.3e}")
    _assert_within(
        f"jitter |achieved - target| (target={target_pct}%, seed={seed})",
        error_pp,
        EXACTNESS_LIMIT_PCT,
    )
    # The recorded metric is the same number this suite measures on the same sequence.
    assert abs(resolution.achieved_pct - measured_pct) <= METRIC_CONSISTENCY_LIMIT_PCT

    # No clipping: extremes sit STRICTLY inside the declared bound (§11.5) — an extreme
    # resting exactly on the bound is the signature of a clipped multiplier.
    n_target = resolution.n_target_cycles
    target_multipliers = resolution.multipliers[:n_target]
    max_deviation = float(np.max(np.abs(target_multipliers - 1.0)))
    assert max_deviation < JITTER_MAX_DEV_PCT / 100.0

    # Honest record: the multipliers reconstruct bit-identically from the stream prefix,
    # the centering constant, and the solved scale (§11.3-§11.5).
    z_raw = open_stream(seed, "jitter").uniform_pm1(n_target)
    assert resolution.centering_constant == float(np.mean(z_raw))
    z_centered = z_raw - resolution.centering_constant
    assert abs(float(np.mean(z_centered))) <= CENTERED_MEAN_LIMIT
    rebuilt = 1.0 + resolution.solved_scale * z_centered
    assert target_multipliers.tobytes() == rebuilt.tobytes()


# --- exactness: shimmer ---------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("target_pct", SHIMMER_TARGETS_PCT)
def test_shimmer_realized_metric_is_exact(target_pct: float, seed: int) -> None:
    """Realized local shimmer equals the target to 1e-6 pp for every seed (§12.4).

    The metric is computed by this suite's own §12.1 transcription on the multiplier
    sequence itself — the strict source-domain target. Also verified per seed: exact
    mean-one over target cycles to 1e-12 (§12.3), zero-mean centered deviates (§12.2),
    strictly unclipped extremes (§12.4), and a bit-identical reconstruction of the gains
    from the ``shimmer`` stream prefix.
    """
    spec = _make_spec(
        seed=seed,
        duration_s=SHIMMER_DURATION_S,
        f0_hz=SHIMMER_F0_HZ,
        jitter_pct=0.0,
        shimmer_pct=target_pct,
    )
    schedule, _ = _resolve_jitter_for(spec)
    resolution = resolve_shimmer(schedule, spec)
    assert resolution.n_target_cycles == SHIMMER_N_CYCLES

    n_target = resolution.n_target_cycles
    n_scheduled = len(schedule.events)
    assert resolution.gains.shape == (n_scheduled,)
    gains_target = resolution.gains[:n_target]

    if target_pct == 0.0:
        # §12.4 zero target: s = 0, every gain exactly 1, metric exactly zero.
        assert resolution.solved_scale == 0.0
        assert resolution.centering_constant == 0.0
        assert resolution.normalization_factor == 1.0
        ones = np.ones(n_scheduled, dtype=np.float64)
        assert resolution.gains.tobytes() == ones.tobytes()
        measured_pct = _ref_local_shimmer_pct(gains_target)
        assert measured_pct == 0.0
        print(f"[exact] shimmer target=0.0 seed={seed} abs_err_pp={measured_pct:.3e}")
        return

    measured_pct = _ref_local_shimmer_pct(gains_target)
    error_pp = abs(measured_pct - target_pct)
    print(f"[exact] shimmer target={target_pct} seed={seed} abs_err_pp={error_pp:.3e}")
    _assert_within(
        f"shimmer |achieved - target| (target={target_pct}%, seed={seed})",
        error_pp,
        EXACTNESS_LIMIT_PCT,
    )
    assert abs(resolution.achieved_pct - measured_pct) <= METRIC_CONSISTENCY_LIMIT_PCT

    # Exact mean-one: shimmer provably does not move the requested mean voicing gain.
    mean_one_error = abs(float(np.mean(gains_target)) - 1.0)
    _assert_within(
        f"shimmer |mean(q) - 1| (target={target_pct}%, seed={seed})",
        mean_one_error,
        SHIMMER_MEAN_ONE_LIMIT,
    )

    # No clipping: extremes strictly inside the declared bound (§12.4).
    max_deviation = float(np.max(np.abs(gains_target - 1.0)))
    assert max_deviation < SHIMMER_MAX_DEV_PCT / 100.0

    # Honest record: gains reconstruct bit-identically from the stream prefix under the
    # normative §12.3 order — center, exponentiate, renormalize over target cycles.
    z_raw = open_stream(seed, "shimmer").uniform_pm1(n_scheduled)
    centering = float(np.mean(z_raw[:n_target]))
    assert resolution.centering_constant == centering
    z_centered = z_raw - centering
    assert abs(float(np.mean(z_centered[:n_target]))) <= CENTERED_MEAN_LIMIT
    q_raw = np.exp(resolution.solved_scale * z_centered)
    normalization = float(np.mean(q_raw[:n_target]))
    assert resolution.normalization_factor == normalization
    assert resolution.gains.tobytes() == (q_raw / normalization).tobytes()


# --- feasibility boundary, both sides ----------------------------------------------------


@pytest.mark.parametrize("seed", (3, 11, 27))
def test_jitter_feasibility_boundary_both_sides(seed: int) -> None:
    """Just-infeasible jitter refuses with code and context; just-inside resolves (§11.5).

    On a stationary baseline the realized metric is exactly linear in the scale
    (§11.6 analytic cross-check): ``J(s) = 100 * s * mean|z_k - z_{k-1}|``, so the
    reachable maximum ``J(s_max)`` with ``s_max = (dev/100)/max|z|`` is computable
    independently from the stream prefix. Targets are placed 5e-4 pp on either side.
    """
    f0_hz = 127.0
    n_cycles = 40
    duration_s = (n_cycles + 0.5) / f0_hz
    deviation_pct = 5.0

    z_raw = open_stream(seed, "jitter").uniform_pm1(n_cycles)
    z_centered = z_raw - float(np.mean(z_raw))
    s_max = (deviation_pct / 100.0) / float(np.max(np.abs(z_centered)))
    j_max_pct = 100.0 * s_max * float(np.mean(np.abs(np.diff(z_centered))))
    margin_pp = 5e-4

    spec_beyond = _make_spec(
        seed=seed,
        duration_s=duration_s,
        f0_hz=f0_hz,
        jitter_pct=j_max_pct + margin_pp,
        shimmer_pct=0.0,
        jitter_dev_pct=deviation_pct,
    )
    with pytest.raises(ModelError) as excinfo:
        _resolve_jitter_for(spec_beyond)
    error = excinfo.value
    assert error.code is ModelErrorCode.JITTER_TARGET_INFEASIBLE
    assert error.context["target_pct"] == j_max_pct + margin_pp
    assert error.context["max_period_deviation_pct"] == deviation_pct
    metric_lo_pct, metric_hi_pct = error.context["metric_bracket_pct"]
    assert metric_lo_pct < metric_hi_pct < j_max_pct + margin_pp
    assert abs(metric_hi_pct - j_max_pct) <= 1e-6

    spec_inside = _make_spec(
        seed=seed,
        duration_s=duration_s,
        f0_hz=f0_hz,
        jitter_pct=j_max_pct - margin_pp,
        shimmer_pct=0.0,
        jitter_dev_pct=deviation_pct,
    )
    schedule, resolution = _resolve_jitter_for(spec_inside)
    measured_pct = _ref_local_jitter_pct(schedule.target_periods_s())
    _assert_within(
        f"jitter boundary-inside |achieved - target| (seed={seed})",
        abs(measured_pct - (j_max_pct - margin_pp)),
        EXACTNESS_LIMIT_PCT,
    )
    # Near the bound, yet strictly inside it: reached by solving, not by clipping.
    max_deviation = float(
        np.max(np.abs(resolution.multipliers[: resolution.n_target_cycles] - 1.0))
    )
    assert max_deviation < deviation_pct / 100.0
    assert resolution.solved_scale < s_max


@pytest.mark.parametrize("seed", (5, 19, 31))
def test_shimmer_feasibility_boundary_both_sides(seed: int) -> None:
    """Just-infeasible shimmer refuses with code and context; just-inside resolves (§12.4).

    The reachable maximum is computed independently: the largest constraint-feasible
    scale is bisected from this suite's own §12.3 construction, and the §12.1 metric of
    the gains at that scale is the boundary. Targets are placed 1e-3 pp on either side.
    """
    f0_hz = 137.0
    n_cycles = 48
    duration_s = (n_cycles + 0.5) / f0_hz
    deviation_pct = 8.0

    z_raw = open_stream(seed, "shimmer").uniform_pm1(n_cycles)
    z_centered = z_raw - float(np.mean(z_raw))
    s_boundary = _ref_largest_shimmer_scale(z_centered, deviation_pct / 100.0)
    s_max_metric_pct = _ref_local_shimmer_pct(_ref_shimmer_gains(z_centered, s_boundary))
    margin_pp = 1e-3

    spec_beyond = _make_spec(
        seed=seed,
        duration_s=duration_s,
        f0_hz=f0_hz,
        jitter_pct=0.0,
        shimmer_pct=s_max_metric_pct + margin_pp,
        shimmer_dev_pct=deviation_pct,
    )
    schedule_beyond, _ = _resolve_jitter_for(spec_beyond)
    assert schedule_beyond.n_target_cycles == n_cycles
    with pytest.raises(ModelError) as excinfo:
        resolve_shimmer(schedule_beyond, spec_beyond)
    error = excinfo.value
    assert error.code is ModelErrorCode.SHIMMER_TARGET_INFEASIBLE
    assert error.context["target_pct"] == s_max_metric_pct + margin_pp
    assert error.context["max_amplitude_deviation_pct"] == deviation_pct
    metric_lo_pct, metric_hi_pct = error.context["metric_bracket_pct"]
    assert metric_lo_pct < metric_hi_pct < s_max_metric_pct + margin_pp
    assert abs(metric_hi_pct - s_max_metric_pct) <= 1e-6

    spec_inside = _make_spec(
        seed=seed,
        duration_s=duration_s,
        f0_hz=f0_hz,
        jitter_pct=0.0,
        shimmer_pct=s_max_metric_pct - margin_pp,
        shimmer_dev_pct=deviation_pct,
    )
    schedule_inside, _ = _resolve_jitter_for(spec_inside)
    resolution = resolve_shimmer(schedule_inside, spec_inside)
    gains_target = resolution.gains[: resolution.n_target_cycles]
    _assert_within(
        f"shimmer boundary-inside |achieved - target| (seed={seed})",
        abs(_ref_local_shimmer_pct(gains_target) - (s_max_metric_pct - margin_pp)),
        EXACTNESS_LIMIT_PCT,
    )
    # Near the bound, yet strictly inside it: reached by solving, not by clipping.
    assert float(np.max(np.abs(gains_target - 1.0))) < deviation_pct / 100.0


# --- insufficient cycles ----------------------------------------------------------------


def test_jitter_insufficient_cycles_is_a_structured_refusal() -> None:
    """A nonzero jitter target with N < 2 raises JITTER_INSUFFICIENT_CYCLES (§11.7)."""
    f0_hz = 100.0
    spec = _make_spec(
        seed=1,
        duration_s=1.8 / f0_hz,  # 1.8 cycles: exactly one complete cycle in the region
        f0_hz=f0_hz,
        jitter_pct=1.0,
        shimmer_pct=0.0,
    )
    with pytest.raises(ModelError) as excinfo:
        _resolve_jitter_for(spec)
    error = excinfo.value
    assert error.code is ModelErrorCode.JITTER_INSUFFICIENT_CYCLES
    assert error.context["n_target_cycles"] == 1
    assert error.context["min_required"] == constants.MIN_CYCLES_FOR_PERTURBATION


def test_shimmer_insufficient_cycles_is_a_structured_refusal() -> None:
    """A nonzero shimmer target with N < 2 raises SHIMMER_INSUFFICIENT_CYCLES (§12.5)."""
    f0_hz = 100.0
    spec = _make_spec(
        seed=1,
        duration_s=1.8 / f0_hz,
        f0_hz=f0_hz,
        jitter_pct=0.0,
        shimmer_pct=3.0,
    )
    schedule, _ = _resolve_jitter_for(spec)
    assert schedule.n_target_cycles == 1
    with pytest.raises(ModelError) as excinfo:
        resolve_shimmer(schedule, spec)
    error = excinfo.value
    assert error.code is ModelErrorCode.SHIMMER_INSUFFICIENT_CYCLES
    assert error.context["n_target_cycles"] == 1
    assert error.context["min_required"] == constants.MIN_CYCLES_FOR_PERTURBATION


# --- cycle-count fixed point ------------------------------------------------------------


def test_cycle_count_fixed_point_converges_and_is_stable_under_target_change() -> None:
    """The §11.7 fixed point converges, and N is stable under a small target change.

    The resolved complete-cycle count must equal the unperturbed count on this fixture
    (the duration ends half a period past cycle N-1) and must not move when the target
    changes by 0.001 pp — a count that shifts with the target is exactly the "cycle
    count that changes once jitter is applied" failure mode.
    """
    seed = 13
    resolutions: list[JitterResolution] = []
    for target_pct in (0.0, 1.0, 1.001):
        spec = _make_spec(
            seed=seed,
            duration_s=JITTER_DURATION_S,
            f0_hz=JITTER_F0_HZ,
            jitter_pct=target_pct,
            shimmer_pct=0.0,
        )
        _, resolution = _resolve_jitter_for(spec)
        resolutions.append(resolution)
    unperturbed, base, nudged = resolutions

    assert unperturbed.n_target_cycles == JITTER_N_CYCLES
    for resolution in (base, nudged):
        assert resolution.n_target_cycles == JITTER_N_CYCLES
        assert resolution.fixed_point_iterations >= 1
        assert (
            resolution.fixed_point_iterations
            <= constants.CYCLE_COUNT_FIXED_POINT_MAX_ITERATIONS
        )
    # The two nonzero targets genuinely solved different scales on the same stable count.
    assert base.solved_scale != nudged.solved_scale
    assert base.centering_constant == nudged.centering_constant


# --- stream discipline: zero targets consume nothing --------------------------------------


def test_zero_targets_consume_no_stream_values(monkeypatch: pytest.MonkeyPatch) -> None:
    """A zero target consumes no values from its stream (§11.7, §12.4).

    Every stream the resolvers open is captured, and its generator state after
    resolution is compared with a freshly derived stream state: equality proves that not
    a single value was consumed. The resolved sequences are exactly all-ones.
    """
    seed = 9
    spec = _make_spec(
        seed=seed,
        duration_s=SHIMMER_DURATION_S,
        f0_hz=SHIMMER_F0_HZ,
        jitter_pct=0.0,
        shimmer_pct=0.0,
    )
    captured: list[tuple[str, Xoshiro256StarStar]] = []

    def recording_open(user_seed: int, stream_name: str) -> Xoshiro256StarStar:
        generator = open_stream(user_seed, stream_name)
        captured.append((stream_name, generator))
        return generator

    monkeypatch.setattr(perturbation_module, "open_stream", recording_open)
    schedule, jitter_resolution = _resolve_jitter_for(spec)
    shimmer_resolution = resolve_shimmer(schedule, spec)

    for stream_name, generator in captured:
        assert generator.state == open_stream(seed, stream_name).state, stream_name
    assert all(name != "aspiration" for name, _ in captured)

    assert jitter_resolution.solved_scale == 0.0
    assert shimmer_resolution.solved_scale == 0.0
    ones = np.ones(len(schedule.events), dtype=np.float64)
    assert jitter_resolution.multipliers.tobytes() == ones.tobytes()
    assert shimmer_resolution.gains.tobytes() == ones.tobytes()


def test_nonzero_targets_draw_only_from_their_own_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nonzero targets consume their own named streams and nothing else (§10.2, §11.3).

    In particular the ``aspiration`` stream is never opened by perturbation resolution —
    the structural reason toggling jitter or shimmer cannot move an aspiration sample.
    """
    seed = 21
    spec = _make_spec(
        seed=seed,
        duration_s=JITTER_DURATION_S,
        f0_hz=JITTER_F0_HZ,
        jitter_pct=1.0,
        shimmer_pct=4.0,
    )
    captured: list[tuple[str, Xoshiro256StarStar]] = []

    def recording_open(user_seed: int, stream_name: str) -> Xoshiro256StarStar:
        generator = open_stream(user_seed, stream_name)
        captured.append((stream_name, generator))
        return generator

    monkeypatch.setattr(perturbation_module, "open_stream", recording_open)
    schedule, _ = _resolve_jitter_for(spec)
    resolve_shimmer(schedule, spec)

    assert {name for name, _ in captured} == {"jitter", "shimmer"}
    for stream_name, generator in captured:
        assert generator.state != open_stream(seed, stream_name).state, stream_name


# --- cross-control stream independence -----------------------------------------------------


def test_cross_control_toggles_leave_other_streams_bit_identical() -> None:
    """Toggling one stochastic control never moves another's samples (§10.2).

    With a fixed root seed: toggling shimmer or reconfiguring aspiration leaves the
    jitter multiplier sequence (and the realized period sequence) bit-identical;
    reconfiguring aspiration leaves the shimmer gain sequence bit-identical; and the
    aspiration sample sequence — the §10.4 stream prefix under the §10.3 mapping — is
    bit-identical before and after all perturbation resolution work.
    """
    seed = 42
    f0_hz = 131.0
    duration_s = 30.5 / f0_hz
    n_out = round(duration_s * constants.DEFAULT_SAMPLE_RATE_HZ)

    spec_full = _make_spec(
        seed=seed,
        duration_s=duration_s,
        f0_hz=f0_hz,
        jitter_pct=1.0,
        shimmer_pct=4.0,
        aspiration_gain_db=-18.0,
    )
    spec_shimmer_off = _make_spec(
        seed=seed,
        duration_s=duration_s,
        f0_hz=f0_hz,
        jitter_pct=1.0,
        shimmer_pct=0.0,
        aspiration_gain_db=-18.0,
    )
    spec_aspiration_toggled = _make_spec(
        seed=seed,
        duration_s=duration_s,
        f0_hz=f0_hz,
        jitter_pct=1.0,
        shimmer_pct=4.0,
        aspiration_gain_db=-120.0,
    )

    aspiration_before = open_stream(seed, "aspiration").unit_variance_noise(n_out)

    schedule_full, jitter_full = _resolve_jitter_for(spec_full)
    schedule_shimmer_off, jitter_shimmer_off = _resolve_jitter_for(spec_shimmer_off)
    schedule_asp, jitter_asp = _resolve_jitter_for(spec_aspiration_toggled)

    # Jitter is untouched by the shimmer toggle and by the aspiration reconfiguration.
    reference_multipliers = jitter_full.multipliers.tobytes()
    assert jitter_shimmer_off.multipliers.tobytes() == reference_multipliers
    assert jitter_asp.multipliers.tobytes() == reference_multipliers
    assert jitter_shimmer_off.solved_scale == jitter_full.solved_scale
    assert jitter_asp.solved_scale == jitter_full.solved_scale
    reference_periods = schedule_full.target_periods_s().tobytes()
    assert schedule_shimmer_off.target_periods_s().tobytes() == reference_periods
    assert schedule_asp.target_periods_s().tobytes() == reference_periods

    # Shimmer is untouched by the aspiration reconfiguration.
    shimmer_full = resolve_shimmer(schedule_full, spec_full)
    shimmer_asp = resolve_shimmer(schedule_asp, spec_aspiration_toggled)
    assert shimmer_asp.gains.tobytes() == shimmer_full.gains.tobytes()
    assert shimmer_asp.solved_scale == shimmer_full.solved_scale
    assert shimmer_asp.normalization_factor == shimmer_full.normalization_factor

    # The aspiration sample sequence is bit-identical after all of the above resolution
    # work, jitter and shimmer enabled, disabled, and reconfigured in between.
    aspiration_after = open_stream(seed, "aspiration").unit_variance_noise(n_out)
    assert aspiration_after.tobytes() == aspiration_before.tobytes()


def test_extending_duration_leaves_the_aspiration_prefix_bit_identical() -> None:
    """Extending duration_s never moves an already-rendered aspiration sample (§10.2).

    The §10.4 aspiration signal is a stream prefix, one value per output sample, so the
    shorter render's samples must be a bit-identical prefix of the longer render's —
    even though the jitter and shimmer sequences are render-global by design (§11.8) and
    genuinely change with the duration. Both promises are asserted; conflating them is
    the documented mistake.
    """
    seed = 5
    f0_hz = 113.0
    short_s = 20.5 / f0_hz
    long_s = 35.5 / f0_hz
    fs_hz = constants.DEFAULT_SAMPLE_RATE_HZ

    spec_short = _make_spec(
        seed=seed, duration_s=short_s, f0_hz=f0_hz, jitter_pct=1.0, shimmer_pct=3.0
    )
    spec_long = _make_spec(
        seed=seed, duration_s=long_s, f0_hz=f0_hz, jitter_pct=1.0, shimmer_pct=3.0
    )

    schedule_short, jitter_short = _resolve_jitter_for(spec_short)
    resolve_shimmer(schedule_short, spec_short)
    n_short = round(short_s * fs_hz)
    aspiration_short = open_stream(seed, "aspiration").unit_variance_noise(n_short)

    schedule_long, jitter_long = _resolve_jitter_for(spec_long)
    resolve_shimmer(schedule_long, spec_long)
    n_long = round(long_s * fs_hz)
    aspiration_long = open_stream(seed, "aspiration").unit_variance_noise(n_long)

    assert n_long > n_short
    assert aspiration_long[:n_short].tobytes() == aspiration_short.tobytes()

    # §11.8: jitter is render-global — the count (hence centering and scale) changes.
    assert jitter_long.n_target_cycles > jitter_short.n_target_cycles
    assert jitter_long.centering_constant != jitter_short.centering_constant
