"""Exact finite-sequence local jitter and shimmer resolution (model-v1 §11, §12).

The contract of this module is *event-level exactness*: the realized local metric of the
finite rendered sequence — not its expectation, not a seed average — must equal the
requested target to :data:`~klattwerk.model.constants.PERTURBATION_SOLVE_TOLERANCE_PCT`
percentage points, for every seed. The source specification's §12.9 failure-mode playbook
names the ways this goes wrong, and each one is closed structurally here:

- **Metric duplication.** :func:`local_jitter_pct` and :func:`local_shimmer_pct` are the
  Praat local definitions of §11.1 and §12.1, written once. The scale solvers bisect
  against these exact functions, and the ``achieved_pct`` recorded in each resolution is
  recomputed through them on the final sequence — a solver and a manifest that disagree
  would require two copies, and there is only one.
- **Centering the distribution instead of the sequence.** The deviates are centered on
  the exact finite target-cycle draw (``z <- z - mean(z)``, §11.4), never on the
  distribution's zero expectation: it is the drawn sequence that gets rendered, and a
  finite draw does not have zero sample mean.
- **Clipping.** Constraints bound the feasible *scale interval* (§11.5, §12.4); no
  individual multiplier is ever clipped, because clipping changes the sequence after the
  metric was solved for. An unreachable target is a structured refusal
  (``JITTER_TARGET_INFEASIBLE`` / ``SHIMMER_TARGET_INFEASIBLE``), never a silently
  reduced one.
- **A cycle count that moves under jitter.** The complete-cycle count ``N`` is resolved
  by the §11.7 fixed-point iteration: the schedule is rebuilt from the solved multipliers
  and ``N`` re-read from it until stable, with ``JITTER_CYCLE_COUNT_UNSTABLE`` on
  non-convergence rather than a guessed value.

Solver trials evaluate the metric **on the realized period sequence** produced by the §5
scheduler (§11.6) — the trial walk mirrors :func:`~klattwerk.model.schedule.build_schedule`
bit-for-bit (same running-sum accumulation, same bracket sequence), so the metric of the
final schedule equals the accepted trial's metric exactly, not merely to tolerance.

Stream discipline (§11.3, §12.2): deviates are read as a prefix of the ``jitter`` or
``shimmer`` named stream, indexed by absolute cycle number, with **no** ``sqrt(3)``
variance factor (that belongs to aspiration alone, §10.3). A trial with a different ``N``
re-reads from the stream start. A zero target consumes nothing (§11.7, §12.4).

Structured failures raised here (model-v1 §17): ``JITTER_TARGET_INFEASIBLE``,
``JITTER_CYCLE_COUNT_UNSTABLE``, ``JITTER_INSUFFICIENT_CYCLES``,
``SHIMMER_TARGET_INFEASIBLE``, ``SHIMMER_INSUFFICIENT_CYCLES``,
``SHIMMER_METRIC_NONMONOTONE``; ``NONPOSITIVE_PERIOD_MULTIPLIER`` and the scheduling
errors propagate from :mod:`klattwerk.model.schedule`.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from klattwerk.spec.model import VoiceSpec

from .constants import (
    CYCLE_COUNT_FIXED_POINT_MAX_ITERATIONS,
    MIN_CYCLES_FOR_PERTURBATION,
    PERTURBATION_SOLVE_MAX_ITERATIONS,
    PERTURBATION_SOLVE_TOLERANCE_PCT,
)
from .errors import ModelError, ModelErrorCode
from .rng import Xoshiro256StarStar, open_stream
from .schedule import CycleSchedule, PhaseIntegral, build_schedule, solve_cycle_start

__all__ = [
    "JitterResolution",
    "ShimmerResolution",
    "local_jitter_pct",
    "local_shimmer_pct",
    "resolve_jitter",
    "resolve_shimmer",
]

#: §11.6/§12.4 frozen secondary termination: the scale bisection stops when the bracket
#: width has fallen to this fraction of the initial search interval. This value is frozen
#: in model-v1 (it appears verbatim in both sections) but has no entry in ``constants.py``
#: yet; it is defined here, once, pending promotion by the coordinator.
_BRACKET_COLLAPSE_RELATIVE_WIDTH: float = 1e-15

#: Implementation guard, not a model constant: the shimmer constraint search never
#: evaluates ``exp(s * z)`` with an exponent beyond this, keeping every ``q_raw`` (and a
#: mean over up to ~3e4 target cycles, the 60 s x 500 Hz envelope corner) finite in
#: binary64. It is reachable only when ``max_amplitude_deviation_pct`` is so lax that the
#: deviation constraint never binds; the metric target (schema-capped at 20 %) is hit at
#: scales many orders of magnitude below it.
_EXP_SAFE_MAX_EXPONENT: float = 690.0

#: Iteration cap for the auxiliary bisection that locates the largest constraint-feasible
#: shimmer scale (§12.4: "itself found by bisection on the constraint"). Model-v1 freezes
#: no tolerance for this sub-solve, so it is run to the same relative bracket collapse as
#: the metric solve — effectively binary64 resolution — leaving no observable freedom; the
#: cap only bounds the degenerate ``deviation_bound = 0`` case, where the satisfying
#: bracket edge stays pinned at 0 and collapse is one-sided.
_CONSTRAINT_BISECTION_MAX_ITERATIONS: int = 200

#: Reserved stream names of model-v1 §10.2 consumed by this module. ``open_stream``
#: validates them against ``constants.RNG_STREAM_NAMES``.
_JITTER_STREAM_NAME: str = "jitter"
_SHIMMER_STREAM_NAME: str = "shimmer"


def local_jitter_pct(periods_s: np.ndarray) -> float:
    """Praat local jitter of a finite period sequence, in percent (model-v1 §11.1).

    For ``N`` consecutive periods ``T_0 ... T_{N-1}``::

        J_local = 100 * mean_{k=1..N-1} |T_k - T_{k-1}| / mean_{k=0..N-1} T_k

    The numerator averages ``N - 1`` absolute differences; the denominator averages all
    ``N`` periods; both averages are over the same declared cycle set. This function is
    the single metric implementation of the renderer: the jitter scale solver bisects
    against it and every reported ``achieved_pct`` is recomputed through it, so the
    solver cannot hit one metric while the manifest reports another.

    Parameters
    ----------
    periods_s
        The declared cycle set's periods in seconds, in cycle order. Must contain at
        least :data:`~klattwerk.model.constants.MIN_CYCLES_FOR_PERTURBATION` values —
        the metric does not exist below that [PRAAT-JITTER].

    Returns
    -------
    float
        Local jitter in percent of the mean period.

    Raises
    ------
    ModelError
        ``JITTER_INSUFFICIENT_CYCLES`` if fewer than two periods are supplied.
    """
    periods = np.asarray(periods_s, dtype=np.float64)
    if int(periods.size) < MIN_CYCLES_FOR_PERTURBATION:
        raise ModelError(
            ModelErrorCode.JITTER_INSUFFICIENT_CYCLES,
            "the local jitter metric requires at least two periods (model-v1 §11.1)",
            {"n_periods": int(periods.size), "min_required": MIN_CYCLES_FOR_PERTURBATION},
        )
    return 100.0 * float(np.mean(np.abs(np.diff(periods)))) / float(np.mean(periods))


def local_shimmer_pct(amplitudes: np.ndarray) -> float:
    """Praat local shimmer of a finite amplitude sequence, in percent (model-v1 §12.1).

    For ``N`` per-cycle amplitudes ``A_0 ... A_{N-1}``::

        S_local = 100 * mean_{k=1..N-1} |A_k - A_{k-1}| / mean_{k=0..N-1} A_k

    The strict source-domain target is defined on the multiplier sequence itself,
    ``A_k = q_k`` (§12.1); the metric is scale-free, so any constant factor cancels. As
    with :func:`local_jitter_pct`, this is the single implementation used by both the
    solver and the resolution record.

    Parameters
    ----------
    amplitudes
        Per-cycle amplitudes of the declared cycle set, in cycle order. Must contain at
        least :data:`~klattwerk.model.constants.MIN_CYCLES_FOR_PERTURBATION` values.

    Returns
    -------
    float
        Local shimmer in percent of the mean amplitude.

    Raises
    ------
    ModelError
        ``SHIMMER_INSUFFICIENT_CYCLES`` if fewer than two amplitudes are supplied.
    """
    values = np.asarray(amplitudes, dtype=np.float64)
    if int(values.size) < MIN_CYCLES_FOR_PERTURBATION:
        raise ModelError(
            ModelErrorCode.SHIMMER_INSUFFICIENT_CYCLES,
            "the local shimmer metric requires at least two amplitudes (model-v1 §12.1)",
            {"n_amplitudes": int(values.size), "min_required": MIN_CYCLES_FOR_PERTURBATION},
        )
    return 100.0 * float(np.mean(np.abs(np.diff(values)))) / float(np.mean(values))


@dataclass(frozen=True, slots=True)
class JitterResolution:
    """Resolved jitter targeting record (model-v1 §11.10).

    Everything a reader needs to *verify* the jitter claim rather than trust it: the
    achieved metric is recomputable from the schedule's target periods via
    :func:`local_jitter_pct`, and the multipliers are recomputable from the ``jitter``
    stream prefix, the centering constant, and the solved scale.

    Attributes
    ----------
    n_target_cycles
        The stable complete-cycle count ``N`` of the §11.7 fixed point.
    n_guard_cycles
        Trailing guard cycles scheduled beyond the realization region (§11.2).
    centering_constant
        ``c = mean(z_raw)`` over the ``N`` target-cycle deviates (§11.4). ``0.0`` for a
        zero target, where no deviate is drawn.
    solved_scale
        The bisected scale ``s >= 0`` with ``m_k = 1 + s * (z_raw_k - c)`` (§11.5,
        §11.6). ``0.0`` for a zero target.
    achieved_pct
        :func:`local_jitter_pct` of the returned schedule's target periods — the honest
        realized metric of the finite sequence. For a zero target this is the raw
        realized metric (nonzero under flutter or a moving baseline, which is a property
        of the metric, not a defect: §13), or exactly ``0.0`` when fewer than two target
        cycles exist and the metric is undefined.
    region_s
        Realization-region bounds ``(0.0, duration_s)`` (§11.2).
    multipliers
        Period multipliers indexed by absolute cycle number. For a nonzero target its
        length is exactly the number of values consumed from the ``jitter`` stream
        (``N`` target draws plus the guard draws proving horizon coverage); at most a
        couple of trailing entries may exceed the scheduled cycle count — drawn to prove
        coverage, latched by no cycle. For a zero target the stream is untouched and
        this is all-ones over the scheduled cycles.
    fixed_point_iterations
        Number of §11.7 draw/solve/rebuild passes executed (0 for a zero target).
        Additive extension to the frozen record, carried because §11.10 and §16.3
        require the manifest to report it and this record is its only conduit.
    """

    n_target_cycles: int
    n_guard_cycles: int
    centering_constant: float
    solved_scale: float
    achieved_pct: float
    region_s: tuple[float, float]
    multipliers: np.ndarray
    fixed_point_iterations: int = 0


@dataclass(frozen=True, slots=True)
class ShimmerResolution:
    """Resolved shimmer targeting record (model-v1 §12.6).

    Attributes
    ----------
    n_target_cycles
        Complete-cycle count ``N`` — the one the scheduler resolved *after* jitter was
        fixed (§12.5); shimmer runs no fixed point of its own.
    centering_constant
        ``c = mean(z_raw)`` over the ``N`` target-cycle deviates (§12.2). ``0.0`` for a
        zero target.
    normalization_factor
        ``Q = mean(exp(s * z_k))`` over target cycles at the solved scale (§12.3) — the
        divisor that makes ``mean(q_k) = 1`` exact, so shimmer leaves the requested mean
        voicing gain untouched. ``1.0`` for a zero target.
    solved_scale
        The bisected log-domain scale ``s >= 0`` (§12.4). ``0.0`` for a zero target.
    achieved_pct
        :func:`local_shimmer_pct` of ``gains[:n_target_cycles]`` — the realized strict
        source-domain metric of the finite multiplier sequence. Exactly ``0.0`` for a
        zero target.
    gains
        Amplitude multipliers ``q_k = exp(s * z_k) / Q`` indexed by absolute cycle
        number, one per scheduled cycle (targets then guards, §12.3). For a nonzero
        target its length is exactly the number of values consumed from the ``shimmer``
        stream; for a zero target the stream is untouched and this is all-ones.
    """

    n_target_cycles: int
    centering_constant: float
    normalization_factor: float
    solved_scale: float
    achieved_pct: float
    gains: np.ndarray


def _realized_target_periods(phase: PhaseIntegral, multipliers: np.ndarray) -> np.ndarray:
    """Continuous periods of the first ``len(multipliers)`` cycles under a trial scale.

    Walks the §5.2 cycle boundaries exactly as
    :func:`~klattwerk.model.schedule.build_schedule` does — the same ascending running
    sum ``Mc_k += float(m_k)``, the same ``bracket_lo`` sequence (each cycle's start),
    the same :func:`~klattwerk.model.schedule.solve_cycle_start` — so for identical
    multipliers the periods here are bit-identical to the ones the final schedule
    carries. That identity is what makes the recorded ``achieved_pct`` equal the
    accepted trial's metric exactly rather than to a rebuild's rounding.

    Parameters
    ----------
    phase
        Phase integral defining the cycle contract.
    multipliers
        Trial period multipliers ``m_0 ... m_{N-1}`` for the target cycles.

    Returns
    -------
    numpy.ndarray
        float64 periods ``T_0 ... T_{N-1}`` in seconds — the realized-period input to
        :func:`local_jitter_pct` (§11.6: the metric is evaluated on the realized
        sequence, never on a closed-form approximation).
    """
    n_cycles = int(multipliers.size)
    periods = np.empty(n_cycles, dtype=np.float64)
    start_s = 0.0
    accumulated_cycles = 0.0
    for k in range(n_cycles):
        accumulated_cycles += float(multipliers[k])
        end_s = solve_cycle_start(phase, accumulated_cycles, start_s)
        periods[k] = end_s - start_s
        start_s = end_s
    return periods


def _solve_jitter_scale(
    phase: PhaseIntegral,
    z_target: np.ndarray,
    target_pct: float,
    s_max: float,
    max_period_deviation_pct: float,
) -> tuple[float, float]:
    """Bisect the jitter scale on ``[0, s_max]`` against the realized metric (§11.6).

    Termination, frozen: the first evaluated scale whose realized metric is within
    :data:`~klattwerk.model.constants.PERTURBATION_SOLVE_TOLERANCE_PCT` percentage
    points of the target, or bracket width ``<= 1e-15 * s_max``, capped at
    :data:`~klattwerk.model.constants.PERTURBATION_SOLVE_MAX_ITERATIONS` iterations.

    Parameters
    ----------
    phase
        Phase integral for the realized-period trial walks.
    z_target
        Centered target-cycle deviates ``z_k`` (§11.4).
    target_pct
        Requested local jitter in percent; strictly positive here.
    s_max
        Feasible-scale upper bound ``(max_period_deviation_pct / 100) / max|z_k|``
        (§11.5) — the constraint is enforced by bounding this interval, never by
        clipping a multiplier.
    max_period_deviation_pct
        The declared bound, carried into the refusal context.

    Returns
    -------
    tuple[float, float]
        ``(scale, realized_metric_pct)`` at the accepted trial.

    Raises
    ------
    ModelError
        ``JITTER_TARGET_INFEASIBLE`` — with the scale and metric brackets in context —
        when the target does not lie between the realized metrics at ``s = 0`` and
        ``s = s_max``, or the iteration cap is exhausted.
    """

    def realized(scale: float) -> float:
        return local_jitter_pct(_realized_target_periods(phase, 1.0 + scale * z_target))

    metric_lo = realized(0.0)
    if abs(metric_lo - target_pct) <= PERTURBATION_SOLVE_TOLERANCE_PCT:
        return 0.0, metric_lo
    metric_hi = realized(s_max)
    if abs(metric_hi - target_pct) <= PERTURBATION_SOLVE_TOLERANCE_PCT:
        return s_max, metric_hi
    if not metric_lo < target_pct < metric_hi:
        raise ModelError(
            ModelErrorCode.JITTER_TARGET_INFEASIBLE,
            "jitter_local_pct target is unreachable within the feasible scale interval"
            " under max_period_deviation_pct (model-v1 §11.5); the realized metric at"
            " the interval edges brackets what this sequence can reach",
            {
                "target_pct": target_pct,
                "scale_bracket": [0.0, s_max],
                "metric_bracket_pct": [metric_lo, metric_hi],
                "max_period_deviation_pct": max_period_deviation_pct,
            },
        )
    lo = 0.0
    hi = s_max
    for _ in range(PERTURBATION_SOLVE_MAX_ITERATIONS):
        mid = 0.5 * (lo + hi)
        metric_mid = realized(mid)
        if abs(metric_mid - target_pct) <= PERTURBATION_SOLVE_TOLERANCE_PCT:
            return mid, metric_mid
        if metric_mid < target_pct:
            lo = mid
        else:
            hi = mid
        if hi - lo <= _BRACKET_COLLAPSE_RELATIVE_WIDTH * s_max:
            return mid, metric_mid
    raise ModelError(
        ModelErrorCode.JITTER_TARGET_INFEASIBLE,
        "jitter scale bisection exhausted the frozen iteration cap without meeting the"
        " §11.6 termination criterion",
        {
            "target_pct": target_pct,
            "scale_bracket": [lo, hi],
            "max_iterations": PERTURBATION_SOLVE_MAX_ITERATIONS,
            "tolerance_pct": PERTURBATION_SOLVE_TOLERANCE_PCT,
        },
    )


def _extend_with_guard_multipliers(
    stream: Xoshiro256StarStar,
    target_multipliers: np.ndarray,
    centering_constant: float,
    scale: float,
    phi_horizon_cycles: float,
) -> np.ndarray:
    """Append guard-cycle multipliers until the sequence provably covers the horizon.

    Guard deviates continue the same stream prefix (values ``N+1, N+2, ...`` for
    absolute cycles ``N, N+1, ...``, §11.3) and are centered with the *target-cycle*
    constant (§11.4: guard cycles use the same constant). Drawing stops once the running
    multiplier sum reaches ``Phi(horizon) + 1``, which guarantees
    :func:`~klattwerk.model.schedule.build_schedule` cannot exhaust the sequence; the
    sum is accumulated in the same ascending order the scheduler uses.

    Positivity over guard cycles is *not* pre-filtered here: a nonpositive guard
    multiplier is appended and drawing stops, so that if the schedule walk reaches it,
    ``build_schedule`` raises ``NONPOSITIVE_PERIOD_MULTIPLIER`` exactly as §11.5
    requires (positivity is absolute over all cycles, guards included), and if the walk
    ends earlier the value is simply never latched.

    Parameters
    ----------
    stream
        The ``jitter`` stream, already advanced past the ``N`` target draws.
    target_multipliers
        The solved target-cycle multipliers ``1 + s * z_k``.
    centering_constant
        The §11.4 centering constant of the target draw.
    scale
        The solved scale ``s``.
    phi_horizon_cycles
        ``Phi(horizon_s)`` — accumulated cycles at the scheduling horizon.

    Returns
    -------
    numpy.ndarray
        float64 multipliers indexed by absolute cycle number, targets first. Length is
        exactly the number of stream values consumed.
    """
    values = [float(m) for m in target_multipliers]
    total = 0.0
    for m in values:
        total += m
    while total < phi_horizon_cycles + 1.0:
        z_guard = float(stream.uniform_pm1(1)[0]) - centering_constant
        m_guard = 1.0 + scale * z_guard
        values.append(m_guard)
        if m_guard <= 0.0:
            break
        total += m_guard
    return np.asarray(values, dtype=np.float64)


def resolve_jitter(
    phase: PhaseIntegral, spec: VoiceSpec, *, horizon_s: float
) -> tuple[CycleSchedule, JitterResolution]:
    """Resolve exact finite-sequence local jitter and the stable cycle count (§11).

    For a nonzero target, runs the §11.7 fixed-point iteration: estimate ``N`` from the
    unperturbed schedule; draw the ``N``-value prefix of the ``jitter`` stream (uniform
    on ``[-1, 1)``, **no** ``sqrt(3)`` factor, §11.3); center the exact finite sequence
    (§11.4); bisect the scale on ``[0, s_max]`` against the realized metric (§11.5,
    §11.6); rebuild the schedule to the horizon with guard extension; re-read ``N`` —
    repeated until ``N`` is stable. Each pass re-reads the stream from its start.

    For a zero target: ``s = 0``, every ``m_k = 1``, the stream is not consumed, no
    fixed-point iteration runs, and ``N`` is read off the unperturbed schedule (§11.7).

    The returned schedule carries unit ``shimmer_gain`` on every event: shimmer is
    resolved afterwards from this schedule's cycle count (§12.5) and its gains attached
    by the caller — amplitude does not move cycle boundaries.

    Parameters
    ----------
    phase
        Phase integral built from the baseline ``F0`` trajectory and flutter amount.
    spec
        Validated voice specification; reads the jitter control, the seed, the logical
        ``duration_s`` (right edge of the realization region, §11.2), and the
        open-quotient trajectory latched per cycle.
    horizon_s
        Scheduling horizon, ``>= duration_s``: the render interval plus the decimator's
        trailing guard (§15.4).

    Returns
    -------
    tuple[CycleSchedule, JitterResolution]
        The resolved schedule and the §11.10 targeting record. The record's
        ``achieved_pct`` is :func:`local_jitter_pct` of the schedule's target periods —
        within :data:`~klattwerk.model.constants.PERTURBATION_SOLVE_TOLERANCE_PCT`
        percentage points of the target for a nonzero target.

    Raises
    ------
    ModelError
        ``JITTER_INSUFFICIENT_CYCLES`` for a nonzero target with fewer than
        :data:`~klattwerk.model.constants.MIN_CYCLES_FOR_PERTURBATION` complete cycles;
        ``JITTER_TARGET_INFEASIBLE`` when the target cannot be reached within
        ``[0, s_max]`` (including the degenerate all-identical-deviates draw);
        ``JITTER_CYCLE_COUNT_UNSTABLE`` when ``N`` does not stabilize within
        :data:`~klattwerk.model.constants.CYCLE_COUNT_FIXED_POINT_MAX_ITERATIONS`
        passes (including a two-cycle oscillation — never resolved by picking a value);
        ``NONPOSITIVE_PERIOD_MULTIPLIER`` and scheduler errors propagate from
        :mod:`klattwerk.model.schedule`.
    """
    jitter = spec.source.jitter
    duration_s = float(spec.render.duration_s)
    open_quotient = spec.source.open_quotient
    target_pct = float(jitter.target_pct)

    if target_pct == 0.0:
        schedule = build_schedule(
            phase,
            duration_s=duration_s,
            horizon_s=horizon_s,
            period_multipliers=None,
            open_quotient=open_quotient,
            shimmer_gains=None,
        )
        n_target = schedule.n_target_cycles
        achieved_pct = (
            local_jitter_pct(schedule.target_periods_s())
            if n_target >= MIN_CYCLES_FOR_PERTURBATION
            else 0.0
        )
        resolution = JitterResolution(
            n_target_cycles=n_target,
            n_guard_cycles=schedule.n_guard_cycles,
            centering_constant=0.0,
            solved_scale=0.0,
            achieved_pct=achieved_pct,
            region_s=schedule.region_s,
            multipliers=np.ones(len(schedule.events), dtype=np.float64),
            fixed_point_iterations=0,
        )
        return schedule, resolution

    max_deviation = float(jitter.max_period_deviation_pct) / 100.0
    unperturbed = build_schedule(
        phase,
        duration_s=duration_s,
        horizon_s=horizon_s,
        period_multipliers=None,
        open_quotient=open_quotient,
        shimmer_gains=None,
    )
    phi_horizon_cycles = float(phase.accumulated_cycles(horizon_s))

    n_current = unperturbed.n_target_cycles
    history = [n_current]
    for iteration in range(1, CYCLE_COUNT_FIXED_POINT_MAX_ITERATIONS + 1):
        if n_current < MIN_CYCLES_FOR_PERTURBATION:
            raise ModelError(
                ModelErrorCode.JITTER_INSUFFICIENT_CYCLES,
                "a nonzero jitter_local_pct target requires at least two complete"
                " cycles in the realization region (model-v1 §11.7)",
                {
                    "target_pct": target_pct,
                    "n_target_cycles": n_current,
                    "min_required": MIN_CYCLES_FOR_PERTURBATION,
                    "duration_s": duration_s,
                },
            )
        stream = open_stream(spec.render.seed, _JITTER_STREAM_NAME)
        z_raw = stream.uniform_pm1(n_current)
        centering_constant = float(np.mean(z_raw))
        z_target = z_raw - centering_constant
        max_abs_z = float(np.max(np.abs(z_target)))
        if max_abs_z == 0.0:
            raise ModelError(
                ModelErrorCode.JITTER_TARGET_INFEASIBLE,
                "every centered jitter deviate is identical, so no scale produces any"
                " perturbation and a nonzero target is unreachable (model-v1 §11.5)",
                {"target_pct": target_pct, "n_target_cycles": n_current},
            )
        s_max = max_deviation / max_abs_z
        scale, _ = _solve_jitter_scale(
            phase, z_target, target_pct, s_max, float(jitter.max_period_deviation_pct)
        )
        multipliers = _extend_with_guard_multipliers(
            stream, 1.0 + scale * z_target, centering_constant, scale, phi_horizon_cycles
        )
        schedule = build_schedule(
            phase,
            duration_s=duration_s,
            horizon_s=horizon_s,
            period_multipliers=multipliers,
            open_quotient=open_quotient,
            shimmer_gains=None,
        )
        n_next = schedule.n_target_cycles
        if n_next == n_current:
            resolution = JitterResolution(
                n_target_cycles=n_next,
                n_guard_cycles=schedule.n_guard_cycles,
                centering_constant=centering_constant,
                solved_scale=scale,
                achieved_pct=local_jitter_pct(schedule.target_periods_s()),
                region_s=schedule.region_s,
                multipliers=multipliers,
                fixed_point_iterations=iteration,
            )
            return schedule, resolution
        history.append(n_next)
        n_current = n_next
    raise ModelError(
        ModelErrorCode.JITTER_CYCLE_COUNT_UNSTABLE,
        "the complete-cycle count did not reach a fixed point within the frozen"
        " iteration cap (model-v1 §11.7); an oscillation must not be resolved by"
        " picking one of the values",
        {
            "target_pct": target_pct,
            "cycle_count_history": history,
            "max_iterations": CYCLE_COUNT_FIXED_POINT_MAX_ITERATIONS,
        },
    )


def _normalized_gains(z: np.ndarray, n_target: int, scale: float) -> tuple[np.ndarray, float]:
    """Mean-one shimmer multipliers at a trial scale (model-v1 §12.3).

    The §12.3 order of operations is normative — center first (done by the caller),
    exponentiate, then renormalize — and renormalization to exact mean one over the
    target cycles happens at **every** trial scale, inside the solve loop, so the mean
    voicing gain cannot move with the shimmer target.

    Parameters
    ----------
    z
        Centered deviates for the cycles of interest; the first ``n_target`` entries
        are the target cycles.
    n_target
        Number of target cycles; the normalization mean is taken over these only.
    scale
        Trial log-domain scale ``s >= 0``.

    Returns
    -------
    tuple[numpy.ndarray, float]
        ``(gains, Q)`` with ``gains = exp(scale * z) / Q`` and
        ``Q = mean(exp(scale * z_k))`` over the target cycles. ``mean(gains[:n_target])``
        is 1 to floating-point exactness; positivity is automatic.
    """
    q_raw = np.exp(scale * z)
    normalization = float(np.mean(q_raw[:n_target]))
    return q_raw / normalization, normalization


def _largest_scale_within_deviation(z_target: np.ndarray, deviation_bound: float) -> float:
    """Largest scale whose renormalized gains satisfy the deviation constraint (§12.4).

    ``max_k |q_k - 1|`` over target cycles is increasing in the scale for this
    construction (§12.4), so the boundary is located by doubling until violated, then
    bisecting to relative bracket collapse. The returned value is always on the
    satisfying side of the boundary; the constraint is enforced by bounding the metric
    solver's interval with it — never by clipping a multiplier after solving.

    Parameters
    ----------
    z_target
        Centered target-cycle deviates; at least one nonzero (caller guarantees).
    deviation_bound
        ``max_amplitude_deviation_pct / 100``.

    Returns
    -------
    float
        The largest constraint-feasible scale resolvable in binary64, capped at the
        exp-overflow guard when the constraint never binds within representable range.
    """
    max_abs_z = float(np.max(np.abs(z_target)))
    overflow_cap = _EXP_SAFE_MAX_EXPONENT / max_abs_z

    def deviation(scale: float) -> float:
        gains, _ = _normalized_gains(z_target, int(z_target.size), scale)
        return float(np.max(np.abs(gains - 1.0)))

    if deviation(overflow_cap) <= deviation_bound:
        return overflow_cap
    lo = 0.0
    hi = min(1.0, overflow_cap)
    while deviation(hi) <= deviation_bound:
        lo = hi
        hi = min(2.0 * hi, overflow_cap)
    for _ in range(_CONSTRAINT_BISECTION_MAX_ITERATIONS):
        if hi - lo <= _BRACKET_COLLAPSE_RELATIVE_WIDTH * hi:
            break
        mid = 0.5 * (lo + hi)
        if deviation(mid) <= deviation_bound:
            lo = mid
        else:
            hi = mid
    return lo


def _verify_shimmer_monotonicity(evaluations: list[tuple[float, float]]) -> None:
    """Require the realized metric to be nondecreasing across evaluated scales (§12.4).

    A decrease means the monotone-bisection bracket assumption is wrong — the root would
    be unreliable rather than the target merely hard — so it is a structured refusal,
    never a silently accepted root.

    Parameters
    ----------
    evaluations
        Every ``(scale, realized_metric_pct)`` pair the metric bisection evaluated.

    Raises
    ------
    ModelError
        ``SHIMMER_METRIC_NONMONOTONE`` with the offending pair in context.
    """
    ordered = sorted(evaluations, key=lambda pair: pair[0])
    for (scale_a, metric_a), (scale_b, metric_b) in pairwise(ordered):
        if metric_b < metric_a:
            raise ModelError(
                ModelErrorCode.SHIMMER_METRIC_NONMONOTONE,
                "the realized shimmer metric decreased between two evaluated scales,"
                " violating the monotone-bisection bracket assumption (model-v1 §12.4)",
                {
                    "scale_a": scale_a,
                    "metric_a_pct": metric_a,
                    "scale_b": scale_b,
                    "metric_b_pct": metric_b,
                },
            )


def _solve_shimmer_scale(
    z_target: np.ndarray,
    target_pct: float,
    s_hi: float,
    max_amplitude_deviation_pct: float,
) -> tuple[float, float]:
    """Bisect the shimmer scale on ``[0, s_hi]`` against the realized metric (§12.4).

    Same frozen termination as the jitter solve (§11.6 via §12.4): first evaluated
    scale within :data:`~klattwerk.model.constants.PERTURBATION_SOLVE_TOLERANCE_PCT`
    percentage points, or bracket width ``<= 1e-15 * s_hi``, capped at
    :data:`~klattwerk.model.constants.PERTURBATION_SOLVE_MAX_ITERATIONS` iterations.
    Every evaluation renormalizes to exact mean one before measuring, and monotonicity
    across all evaluated scales is verified before any root is accepted.

    Parameters
    ----------
    z_target
        Centered target-cycle deviates.
    target_pct
        Requested local shimmer in percent; strictly positive here.
    s_hi
        Largest constraint-feasible scale from :func:`_largest_scale_within_deviation`.
    max_amplitude_deviation_pct
        The declared bound, carried into the refusal context.

    Returns
    -------
    tuple[float, float]
        ``(scale, realized_metric_pct)`` at the accepted trial.

    Raises
    ------
    ModelError
        ``SHIMMER_TARGET_INFEASIBLE`` — with the scale and metric brackets in context —
        when the target cannot be bracketed without violating the deviation constraint,
        or the iteration cap is exhausted; ``SHIMMER_METRIC_NONMONOTONE`` from the
        monotonicity verification.
    """
    evaluations: list[tuple[float, float]] = []

    def realized(scale: float) -> float:
        gains, _ = _normalized_gains(z_target, int(z_target.size), scale)
        value = local_shimmer_pct(gains)
        evaluations.append((scale, value))
        return value

    def accept(scale: float, value: float) -> tuple[float, float]:
        _verify_shimmer_monotonicity(evaluations)
        return scale, value

    metric_lo = realized(0.0)
    if abs(metric_lo - target_pct) <= PERTURBATION_SOLVE_TOLERANCE_PCT:
        return accept(0.0, metric_lo)
    metric_hi = realized(s_hi)
    if abs(metric_hi - target_pct) <= PERTURBATION_SOLVE_TOLERANCE_PCT:
        return accept(s_hi, metric_hi)
    if not metric_lo < target_pct < metric_hi:
        raise ModelError(
            ModelErrorCode.SHIMMER_TARGET_INFEASIBLE,
            "shimmer_local_pct target is unreachable without violating"
            " max_amplitude_deviation_pct (model-v1 §12.4); the realized metric at the"
            " feasible interval edges brackets what this sequence can reach",
            {
                "target_pct": target_pct,
                "scale_bracket": [0.0, s_hi],
                "metric_bracket_pct": [metric_lo, metric_hi],
                "max_amplitude_deviation_pct": max_amplitude_deviation_pct,
            },
        )
    lo = 0.0
    hi = s_hi
    for _ in range(PERTURBATION_SOLVE_MAX_ITERATIONS):
        mid = 0.5 * (lo + hi)
        metric_mid = realized(mid)
        if abs(metric_mid - target_pct) <= PERTURBATION_SOLVE_TOLERANCE_PCT:
            return accept(mid, metric_mid)
        if metric_mid < target_pct:
            lo = mid
        else:
            hi = mid
        if hi - lo <= _BRACKET_COLLAPSE_RELATIVE_WIDTH * s_hi:
            return accept(mid, metric_mid)
    raise ModelError(
        ModelErrorCode.SHIMMER_TARGET_INFEASIBLE,
        "shimmer scale bisection exhausted the frozen iteration cap without meeting"
        " the §12.4 termination criterion",
        {
            "target_pct": target_pct,
            "scale_bracket": [lo, hi],
            "max_iterations": PERTURBATION_SOLVE_MAX_ITERATIONS,
            "tolerance_pct": PERTURBATION_SOLVE_TOLERANCE_PCT,
        },
    )


def resolve_shimmer(schedule: CycleSchedule, spec: VoiceSpec) -> ShimmerResolution:
    """Resolve exact finite-sequence local shimmer on a fixed schedule (model-v1 §12).

    Uses the complete-cycle count the scheduler resolved **after** jitter was fixed
    (§12.5): jitter determines how many cycles exist, and amplitude moves no boundary,
    so shimmer runs no fixed-point iteration. Deviates are the ``shimmer`` stream prefix
    — one value per scheduled cycle, targets then guards, no ``sqrt(3)`` factor (§12.2)
    — centered on the exact finite target-cycle sequence, exponentiated, and
    renormalized to exact mean one at every trial scale (§12.3).

    The caller attaches the returned ``gains`` to the schedule's events; the schedule
    from :func:`resolve_jitter` carries unit gains until then.

    Parameters
    ----------
    schedule
        The jitter-resolved cycle schedule; supplies the target-cycle count and the
        total scheduled-cycle count (targets plus guards).
    spec
        Validated voice specification; reads the shimmer control and the seed.

    Returns
    -------
    ShimmerResolution
        The §12.6 targeting record. ``achieved_pct`` is :func:`local_shimmer_pct` of
        the target-cycle gains — within
        :data:`~klattwerk.model.constants.PERTURBATION_SOLVE_TOLERANCE_PCT` percentage
        points of a nonzero target — and ``mean(gains[:N]) = 1`` to floating-point
        exactness. For a zero target ``s = 0``, every gain is 1, and the stream is not
        consumed (§12.4).

    Raises
    ------
    ModelError
        ``SHIMMER_INSUFFICIENT_CYCLES`` for a nonzero target with fewer than
        :data:`~klattwerk.model.constants.MIN_CYCLES_FOR_PERTURBATION` complete cycles;
        ``SHIMMER_TARGET_INFEASIBLE`` when the target cannot be bracketed under
        ``max_amplitude_deviation_pct`` (including the degenerate all-identical draw);
        ``SHIMMER_METRIC_NONMONOTONE`` if the realized metric is not nondecreasing
        across the bisection's evaluated scales.
    """
    shimmer = spec.source.shimmer
    target_pct = float(shimmer.target_pct)
    n_target = schedule.n_target_cycles
    n_scheduled = len(schedule.events)

    if target_pct == 0.0:
        gains = np.ones(n_scheduled, dtype=np.float64)
        achieved_pct = (
            local_shimmer_pct(gains[:n_target])
            if n_target >= MIN_CYCLES_FOR_PERTURBATION
            else 0.0
        )
        return ShimmerResolution(
            n_target_cycles=n_target,
            centering_constant=0.0,
            normalization_factor=1.0,
            solved_scale=0.0,
            achieved_pct=achieved_pct,
            gains=gains,
        )

    if n_target < MIN_CYCLES_FOR_PERTURBATION:
        raise ModelError(
            ModelErrorCode.SHIMMER_INSUFFICIENT_CYCLES,
            "a nonzero shimmer_local_pct target requires at least two complete cycles"
            " in the realization region (model-v1 §12.5)",
            {
                "target_pct": target_pct,
                "n_target_cycles": n_target,
                "min_required": MIN_CYCLES_FOR_PERTURBATION,
            },
        )

    stream = open_stream(spec.render.seed, _SHIMMER_STREAM_NAME)
    z_raw = stream.uniform_pm1(n_scheduled)
    centering_constant = float(np.mean(z_raw[:n_target]))
    z = z_raw - centering_constant
    z_target = z[:n_target]
    max_abs_z = float(np.max(np.abs(z_target)))
    if max_abs_z == 0.0:
        raise ModelError(
            ModelErrorCode.SHIMMER_TARGET_INFEASIBLE,
            "every centered shimmer deviate is identical, so no scale produces any"
            " perturbation and a nonzero target is unreachable (model-v1 §12.4)",
            {"target_pct": target_pct, "n_target_cycles": n_target},
        )
    deviation_bound = float(shimmer.max_amplitude_deviation_pct) / 100.0
    s_hi = _largest_scale_within_deviation(z_target, deviation_bound)
    scale, _ = _solve_shimmer_scale(
        z_target, target_pct, s_hi, float(shimmer.max_amplitude_deviation_pct)
    )
    gains, normalization_factor = _normalized_gains(z, n_target, scale)
    return ShimmerResolution(
        n_target_cycles=n_target,
        centering_constant=centering_constant,
        normalization_factor=normalization_factor,
        solved_scale=scale,
        achieved_pct=local_shimmer_pct(gains[:n_target]),
        gains=gains,
    )
