"""Continuous-phase cycle scheduling and per-cycle latching (model-v1 §5, §6, §11.2).

The scheduler owns the project's tightest error budget: cycle event times are the input
to the local jitter metric, so solver error at a zero jitter target would masquerade as
measured jitter. Three constructs live here:

- :class:`PhaseIntegral` — the instantaneous-frequency field
  ``f_inst(t) = f_base(t) * (1 + k_f * S(t))`` of §5.1 and its absolute phase
  ``Phi(t) = integral_0^t f_inst``, evaluated from the CLOSED-FORM antiderivative of
  §5.3. The closed form is mandatory: numerical quadrature would make event times depend
  on an undocumented step size and is nonconforming. Segment contributions are
  accumulated across the baseline-``F0`` knots in ascending time order — §5.3 fixes the
  accumulation order because a different order is a different (nonconforming) rounding.
- :func:`solve_cycle_start` — inversion of ``Phi`` by a bracketed,
  guaranteed-convergent Newton-with-bisection-fallback method (§5.4) under the frozen
  relative criterion ``|Phi(t) - target| <= CYCLE_SOLVE_RELATIVE_TOLERANCE *
  max(1, target)``, with the adjacent-representable-values escape hatch and the
  200-iteration cap.
- :func:`build_schedule` — walks the cycle boundaries over ``[0, horizon_s]``, latches
  the §6 per-cycle quantities at each cycle-start instant, and classifies target versus
  guard cycles per §11.2.

Everything in this module is deterministic; no PRNG stream is consumed anywhere here.
Stochastic multiplier sequences arrive fully resolved from the perturbation layer (§6:
"the multiplier sequences are resolved before the schedule is walked, not during it").

Structured failures raised here (model-v1 §17): ``CYCLE_SOLVE_NONCONVERGENT``,
``NONPOSITIVE_INSTANTANEOUS_FREQUENCY``, ``NONPOSITIVE_PERIOD_MULTIPLIER``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import numpy as np

from klattwerk.spec.model import Trajectory

from .constants import (
    CYCLE_SOLVE_MAX_ITERATIONS,
    CYCLE_SOLVE_RELATIVE_TOLERANCE,
    FLUTTER_AMOUNT_SCALE,
    FLUTTER_COMPONENT_HZ,
    FLUTTER_F0_SCALE,
)
from .errors import ModelError, ModelErrorCode
from .flutter import flutter_delta_hz

__all__ = [
    "CycleEvent",
    "CycleSchedule",
    "PhaseIntegral",
    "build_schedule",
    "solve_cycle_start",
]

#: Cap on bracket-expansion doublings in :func:`solve_cycle_start` before the upper
#: bracket search itself is declared nonconvergent. 64 doublings widen any positive
#: initial bracket by 2**64, so hitting this cap means ``Phi`` failed to reach the target
#: over an astronomically long window — only possible if ``f_inst`` collapsed toward zero.
_BRACKET_EXPANSION_MAX_DOUBLINGS: int = 64


@dataclass(frozen=True, slots=True)
class CycleEvent:
    """One glottal cycle of a resolved schedule, with its §6 latched quantities.

    Attributes
    ----------
    index
        Absolute cycle number ``k``. Cycle 0 starts at ``t = 0`` with phase 0 (§5.2).
    start_time_s
        Cycle start ``t_k`` in floating-point seconds (never samples, §5.4): the unique
        time satisfying ``Phi(t_k) = Mc_k`` with ``Mc_k = sum_{j<k} m_j``, to the frozen
        §5.4 tolerance.
    end_time_s
        Cycle end ``t_{k+1}``, likewise; equals the next event's ``start_time_s``.
    period_s
        The intended continuous period ``end_time_s - start_time_s``, recorded before
        any samples are generated (§11.6). This is the realized-period input to the
        local jitter metric; no period is ever rounded to an integer number of samples
        at any rate (§5.2).
    period_multiplier
        The latched jitter period multiplier ``m_k`` (§6, §11.5): the cycle ends when
        the phase integral has advanced by exactly ``m_k`` cycles past ``Mc_k``.
    open_quotient
        ``OQ_k = open_quotient(t_k)``: the interpolated trajectory value sampled at the
        cycle-start instant and held for the whole cycle (§6), so a mid-cycle trajectory
        change cannot redefine whether the glottis is already open or closed.
    shimmer_gain
        The latched shimmer amplitude multiplier ``q_k`` (§6, §12.5): multiplies the
        entire normalized flow pulse of this cycle.
    is_guard
        True when the cycle is guard material (§11.2): it overlaps the trailing
        decimator guard or is a partial final cycle — precisely,
        ``end_time_s > region_s[1]`` (the cycle does not complete inside the realization
        region). Guard cycles render normally but are excluded from perturbation
        centering and from every perturbation metric.
    """

    index: int
    start_time_s: float
    end_time_s: float
    period_s: float
    period_multiplier: float
    open_quotient: float
    shimmer_gain: float
    is_guard: bool


@dataclass(frozen=True, slots=True)
class CycleSchedule:
    """The full resolved cycle schedule over ``[0, horizon_s]``.

    Events are ordered by ascending ``index`` and are temporally contiguous: event
    ``k``'s ``end_time_s`` is event ``k + 1``'s ``start_time_s``. Because cycle ends are
    strictly increasing, all target cycles precede all guard cycles, so
    ``events[:n_target_cycles]`` are exactly the target cycles (§11.2).

    Attributes
    ----------
    events
        Every scheduled cycle, target cycles first, then guard cycles.
    region_s
        The perturbation realization region ``(0.0, duration_s)`` (§11.2) — the logical
        render interval, using the specified ``duration_s`` exactly, never
        ``N_out / fs`` (§3.2).
    n_target_cycles
        ``N = max { n : t_n <= duration_s }``: the number of complete cycles, i.e.
        cycles with ``end_time_s <= duration_s``. Cycles ``0 … N-1`` are the target
        cycles the perturbation metrics are defined on.
    n_guard_cycles
        Number of trailing guard cycles (``len(events) - n_target_cycles``).
    """

    events: tuple[CycleEvent, ...]
    region_s: tuple[float, float]
    n_target_cycles: int
    n_guard_cycles: int

    def target_periods_s(self) -> np.ndarray:
        """Intended continuous periods of the target cycles, in order.

        Returns
        -------
        numpy.ndarray
            float64 array of ``period_s`` for events ``0 … n_target_cycles - 1``: the
            exact period sequence the local jitter metric of §11.1 is evaluated on.
            Empty when no cycle completes inside the realization region.
        """
        return np.asarray(
            [event.period_s for event in self.events[: self.n_target_cycles]],
            dtype=np.float64,
        )

    def target_amplitudes(self) -> np.ndarray:
        """Latched shimmer amplitude multipliers of the target cycles, in order.

        Returns
        -------
        numpy.ndarray
            float64 array of ``shimmer_gain`` for events ``0 … n_target_cycles - 1``:
            the sequence ``A_k = q_k`` that the strict source-domain shimmer metric of
            §12.1 is defined on. Empty when no cycle completes inside the region.
        """
        return np.asarray(
            [event.shimmer_gain for event in self.events[: self.n_target_cycles]],
            dtype=np.float64,
        )


class PhaseIntegral:
    """Absolute glottal phase ``Phi(t)`` of the §5.1 instantaneous-frequency field.

    Combines the baseline ``F0`` trajectory with deterministic flutter into

    ``f_inst(t) = f_base(t) + delta_f0(t) = f_base(t) * (1 + k_f * S(t))``,
    ``k_f = flutter_amount_pct / 5000``,

    and integrates it to accumulated cycles ``Phi(t) = integral_0^t f_inst(tau) dtau``
    using the closed-form antiderivative of §5.3 — never quadrature.

    Segmentation and accumulation order
    -----------------------------------
    The integration domain ``[0, inf)`` is split at the baseline-``F0`` knot times that
    lie strictly inside it, so each segment carries a single linear baseline
    ``f_base(tau) = p + q * (tau - t0)`` under the §4.1 boundary semantics (first value
    held before the first knot, last value held after the last knot — the final open
    segment therefore always has slope ``q = 0``). On a segment, with
    ``sigma = t - t0``, ``omega_i = 2 * pi * f_i`` for ``f_i in (12.7, 7.1, 4.7)`` Hz::

        Phi(t) - Phi(t0) = p*sigma + q*sigma^2/2
                           + k_f * sum_i [ -(p + q*sigma) * cos(omega_i * t) / omega_i
                                           + q * sin(omega_i * t) / omega_i^2
                                           + p * cos(omega_i * t0) / omega_i
                                           - q * sin(omega_i * t0) / omega_i^2 ]

    with the inner sum accumulated in the frozen component order (12.7, 7.1, 4.7).
    ``Phi`` over the whole render is the running sum of these contributions in ascending
    time order (§5.3: a different accumulation order is a different, nonconforming
    rounding). The constructor precomputes the running sums at segment boundaries by
    exactly that ascending-order accumulation; a query then adds the partial
    contribution of the segment containing ``t``, which is bit-identical to walking all
    segments from 0 for every query. ``flutter_amount_pct = 0`` reduces every
    contribution to ``p*sigma + q*sigma^2/2`` exactly (the flutter sum is skipped; its
    value would be an exact zero).

    Positivity
    ----------
    ``f_inst(t) > 0`` is asserted at every instant at which ``f_inst`` itself is
    evaluated: at construction (the segment-boundary instants) and at every
    :meth:`instantaneous_hz` call. A nonpositive value raises
    :class:`~klattwerk.model.errors.ModelError` with code
    ``NONPOSITIVE_INSTANTANEOUS_FREQUENCY`` — deep flutter on a low baseline can
    genuinely reach zero (§5.1).

    Parameters
    ----------
    f0
        Baseline fundamental-frequency trajectory in Hz (model-v1 §4.1 semantics).
    flutter_amount_pct
        Flutter amount ``FL`` in percent (§13). ``0`` disables flutter exactly.

    Raises
    ------
    ModelError
        ``NONPOSITIVE_INSTANTANEOUS_FREQUENCY`` if ``f_inst`` is nonpositive at any
        segment-boundary instant.
    """

    def __init__(self, f0: Trajectory, flutter_amount_pct: float) -> None:
        self._f0 = f0
        self._flutter_amount_pct = float(flutter_amount_pct)
        self._k_f = self._flutter_amount_pct / (FLUTTER_AMOUNT_SCALE * FLUTTER_F0_SCALE)
        self._omega_rad_s = tuple(2.0 * math.pi * f_hz for f_hz in FLUTTER_COMPONENT_HZ)

        knot_times = np.asarray(f0.times_s, dtype=np.float64)
        knot_values = np.asarray(f0.values, dtype=np.float64)

        # Segment boundaries: t = 0 plus every knot strictly inside (0, inf). Each
        # resulting segment lies within one knot interval (or a held region), so the
        # baseline is a single linear piece on it.
        starts = np.asarray([0.0] + [float(t) for t in knot_times if t > 0.0], dtype=np.float64)
        n_segments = int(starts.size)

        values = np.asarray(f0.evaluate(starts), dtype=np.float64)
        slopes = np.zeros(n_segments, dtype=np.float64)
        for j in range(n_segments - 1):
            midpoint_s = 0.5 * (starts[j] + starts[j + 1])
            i = int(np.searchsorted(knot_times, midpoint_s, side="right")) - 1
            if 0 <= i < knot_times.size - 1:
                slopes[j] = (knot_values[i + 1] - knot_values[i]) / (
                    knot_times[i + 1] - knot_times[i]
                )
            # else: held region (§4.1 rules 3-4) — slope stays exactly 0.
        # The final open segment starts at max(0, last positive knot), which is at or
        # after the last knot for all t >= 0, so its value is held and its slope is 0.

        self._seg_start_s = starts
        self._seg_value_hz = values
        self._seg_slope_hz_per_s = slopes
        # cos/sin of omega_i * t0_j, fixed per segment; identical values to what the
        # query-time formula would recompute, cached only to avoid redundant trig.
        self._cos_at_start = tuple(np.cos(w * starts) for w in self._omega_rad_s)
        self._sin_at_start = tuple(np.sin(w * starts) for w in self._omega_rad_s)

        # Running sums of segment contributions, accumulated in ascending time order
        # (§5.3). prefix[j] = Phi(seg_start[j]).
        prefix = np.zeros(n_segments, dtype=np.float64)
        for j in range(n_segments - 1):
            prefix[j + 1] = prefix[j] + float(self._segment_phi(j, starts[j + 1]))
        self._prefix_cycles = prefix

        # §5.1: assert positivity at every evaluated instant; the boundaries are
        # evaluated now, the rest lazily wherever f_inst is actually evaluated.
        self.instantaneous_hz(starts)

    def _segment_phi(
        self, seg_index: int | np.ndarray, t: float | np.ndarray
    ) -> float | np.ndarray:
        """Closed-form ``Phi(t) - Phi(t0_j)`` for instants inside segment ``j``.

        Evaluates the §5.3 antiderivative exactly as written in the class docstring,
        using the absolute instant ``t`` as the sine/cosine argument (the spec's
        ``tau0 + sigma`` is by definition the evaluation instant). Vectorized: both
        arguments may be same-shape arrays.
        """
        t0 = self._seg_start_s[seg_index]
        p = self._seg_value_hz[seg_index]
        q = self._seg_slope_hz_per_s[seg_index]
        sigma = t - t0
        phi = p * sigma + q * (sigma * sigma) / 2.0
        if self._k_f != 0.0:
            acc: float | np.ndarray = 0.0
            for i, omega in enumerate(self._omega_rad_s):
                angle = omega * t
                acc = acc + (
                    -(p + q * sigma) * np.cos(angle) / omega
                    + q * np.sin(angle) / (omega * omega)
                    + p * self._cos_at_start[i][seg_index] / omega
                    - q * self._sin_at_start[i][seg_index] / (omega * omega)
                )
            phi = phi + self._k_f * acc
        return cast("float | np.ndarray", phi)

    def _f_inst_lower_bound_hz(self, start_s: float, end_s: float) -> float:
        """Analytic lower bound on ``f_inst`` over ``[start_s, end_s]``.

        The baseline is piecewise linear, so its minimum over a closed interval is
        attained at an endpoint or an interior knot; the flutter multiplier is bounded
        below by ``1 - 3 * k_f`` since ``|S| <= 3`` and ``k_f >= 0``. The result may be
        nonpositive for extreme flutter amounts; callers must treat that as "no usable
        bound", not as a frequency assertion.
        """
        interior = [t for t in self._f0.times_s if start_s < t < end_s]
        candidates = np.asarray([start_s, *interior, end_s], dtype=np.float64)
        f_base_min = float(np.min(self._f0.evaluate(candidates)))
        return f_base_min * (1.0 - 3.0 * self._k_f)

    def instantaneous_hz(self, t: float | np.ndarray) -> float | np.ndarray:
        """The §5.1 instantaneous-frequency field ``f_inst`` at the given instants.

        Computed as ``f_base(t) + flutter_delta_hz(t, f_base(t), FL)``, i.e. the
        baseline trajectory plus the deterministic three-sine flutter deviation of §13
        evaluated on the baseline (never on a jittered value). Every value is asserted
        positive, as §5.1 requires at each evaluated instant.

        Parameters
        ----------
        t
            Evaluation instants in seconds from render start; scalar or array.

        Returns
        -------
        float or numpy.ndarray
            ``f_inst`` in Hz; a Python float for scalar (or 0-d) input, else a float64
            array of the input's shape.

        Raises
        ------
        ModelError
            ``NONPOSITIVE_INSTANTANEOUS_FREQUENCY`` if any evaluated value is <= 0.
        """
        x = np.asarray(t, dtype=np.float64)
        f_base = self._f0.evaluate(x)
        f_inst = np.asarray(f_base + flutter_delta_hz(x, f_base, self._flutter_amount_pct))
        flat = np.ravel(f_inst)
        bad = np.where(flat <= 0.0)[0]
        if bad.size:
            i = int(bad[0])
            raise ModelError(
                ModelErrorCode.NONPOSITIVE_INSTANTANEOUS_FREQUENCY,
                "instantaneous frequency f_inst(t) is nonpositive; deep flutter on a low"
                " baseline can reach zero (model-v1 §5.1)",
                {
                    "time_s": float(np.ravel(np.broadcast_to(x, f_inst.shape))[i]),
                    "f_inst_hz": float(flat[i]),
                    "flutter_amount_pct": self._flutter_amount_pct,
                },
            )
        if x.ndim == 0:
            return float(f_inst)
        return f_inst

    def accumulated_cycles(self, t: float | np.ndarray) -> float | np.ndarray:
        """Absolute phase ``Phi(t) = integral_0^t f_inst(tau) dtau``, in cycles.

        Evaluated from the closed-form antiderivative of §5.3: the precomputed
        ascending-order running sum up to the segment containing ``t``, plus that
        segment's partial contribution. Strictly increasing in ``t`` wherever
        ``f_inst > 0``, with ``Phi(0) = 0`` exactly.

        The scalar and array paths execute the same arithmetic on the same code path,
        so a scalar query is bit-identical to the corresponding element of an array
        query — the root solver and the vectorized source sampler therefore see one
        consistent ``Phi``.

        Parameters
        ----------
        t
            Instants in seconds from render start; scalar or array. Defined for
            ``t >= 0`` (render time); negative inputs extrapolate the first segment and
            are outside the model's contract.

        Returns
        -------
        float or numpy.ndarray
            Accumulated cycles; a Python float for scalar (or 0-d) input, else a
            float64 array of the input's shape.
        """
        x = np.asarray(t, dtype=np.float64)
        j = np.searchsorted(self._seg_start_s, x, side="right") - 1
        j = np.maximum(j, 0)
        phi = self._prefix_cycles[j] + self._segment_phi(j, x)
        if x.ndim == 0:
            return float(phi)
        return np.asarray(phi)


def solve_cycle_start(phase: PhaseIntegral, target_cycles: float, bracket_lo: float) -> float:
    """Invert the phase integral: find ``t`` with ``Phi(t) = target_cycles`` (§5.4).

    A bracketed, guaranteed-convergent Newton-with-bisection-fallback solve. The initial
    bracket is ``[bracket_lo, bracket_lo + delta / f_lo]`` with
    ``delta = target_cycles - Phi(bracket_lo)`` and ``f_lo`` an analytic lower bound on
    ``f_inst`` over that window (piecewise-linear baseline minimum times the
    ``1 - 3*k_f`` flutter bound), doubled in width until it brackets the target. Newton
    steps use the exact derivative ``Phi'(t) = f_inst(t)``; any step leaving the current
    bracket is replaced by its midpoint, and the bracket is updated every iteration, so
    convergence is guaranteed. The choice of starting bracket is a heuristic and cannot
    affect the returned time, which is fixed by the frozen termination criterion below.

    Termination — the first of (§5.4, frozen):

    - ``|Phi(t) - target_cycles| <= CYCLE_SOLVE_RELATIVE_TOLERANCE * max(1,
      target_cycles)`` — the tolerance is relative to accumulated cycles, because at the
      envelope corner ``Phi``'s own binary64 evaluation error already exceeds any
      absolute 1e-12 criterion (§5.4 rationale); the first evaluated ``t`` meeting it is
      returned;
    - the bracket has narrowed to adjacent representable binary64 values — the endpoint
      with the smaller absolute phase residual is returned (a bracket cannot be
      subdivided below one ulp of ``t``);
    - :data:`~klattwerk.model.constants.CYCLE_SOLVE_MAX_ITERATIONS` Newton/bisection
      iterations (one ``Phi`` evaluation each) without either — raises
      ``CYCLE_SOLVE_NONCONVERGENT``.

    Note one consequence of the frozen relative criterion: if ``Phi(bracket_lo)`` is
    already within tolerance of the target (a vanishingly small period multiplier),
    ``bracket_lo`` itself is returned.

    Parameters
    ----------
    phase
        The phase integral to invert.
    target_cycles
        Accumulated-cycle target ``Mc_k = sum_{j<k} m_j``.
    bracket_lo
        Lower bracket edge, normally the previous cycle start ``t_{k-1}``.
        ``Phi(bracket_lo)`` must not exceed ``target_cycles`` beyond the tolerance.

    Returns
    -------
    float
        The cycle-start time ``t_k = Phi^{-1}(target_cycles)`` in seconds.

    Raises
    ------
    ModelError
        ``CYCLE_SOLVE_NONCONVERGENT`` if the iteration cap (or the bracket-expansion
        cap) is exceeded, or if ``bracket_lo`` already lies beyond the target phase;
        ``NONPOSITIVE_INSTANTANEOUS_FREQUENCY`` propagated from any ``f_inst``
        evaluation.
    """
    tolerance_cycles = CYCLE_SOLVE_RELATIVE_TOLERANCE * max(1.0, target_cycles)
    lo = float(bracket_lo)
    g_lo = float(phase.accumulated_cycles(lo)) - target_cycles
    if abs(g_lo) <= tolerance_cycles:
        return lo
    if g_lo > 0.0:
        raise ModelError(
            ModelErrorCode.CYCLE_SOLVE_NONCONVERGENT,
            "bracket_lo already lies beyond the target phase; the §5.4 bracket only"
            " expands forward, so this indicates a caller bug (nonmonotone targets)",
            {
                "bracket_lo_s": lo,
                "target_cycles": target_cycles,
                "phase_at_bracket_lo": g_lo + target_cycles,
            },
        )

    remaining_cycles = -g_lo
    f_at_lo = float(phase.instantaneous_hz(lo))
    nominal_width_s = remaining_cycles / f_at_lo
    f_lo_hz = phase._f_inst_lower_bound_hz(lo, lo + 2.0 * nominal_width_s)
    width_s = remaining_cycles / f_lo_hz if f_lo_hz > 0.0 else 2.0 * nominal_width_s

    doublings = 0
    while True:
        hi = lo + width_s
        g_hi = float(phase.accumulated_cycles(hi)) - target_cycles
        if abs(g_hi) <= tolerance_cycles:
            return hi
        if g_hi > 0.0:
            break
        doublings += 1
        if doublings > _BRACKET_EXPANSION_MAX_DOUBLINGS:
            raise ModelError(
                ModelErrorCode.CYCLE_SOLVE_NONCONVERGENT,
                "could not bracket the cycle boundary: Phi never reached the target"
                " despite doubling the search window 64 times",
                {
                    "bracket_lo_s": lo,
                    "target_cycles": target_cycles,
                    "final_width_s": width_s,
                },
            )
        width_s *= 2.0

    a, g_a = lo, g_lo
    b, g_b = hi, g_hi
    x = a + (b - a) * (g_a / (g_a - g_b))
    if not a < x < b:
        x = a + 0.5 * (b - a)
    for _ in range(CYCLE_SOLVE_MAX_ITERATIONS):
        g_x = float(phase.accumulated_cycles(x)) - target_cycles
        if abs(g_x) <= tolerance_cycles:
            return x
        if g_x < 0.0:
            a, g_a = x, g_x
        else:
            b, g_b = x, g_x
        if math.nextafter(a, math.inf) >= b:
            return a if abs(g_a) <= abs(g_b) else b
        slope_hz = float(phase.instantaneous_hz(x))
        x_next = x - g_x / slope_hz
        if not a < x_next < b:
            x_next = a + 0.5 * (b - a)
        x = x_next
    raise ModelError(
        ModelErrorCode.CYCLE_SOLVE_NONCONVERGENT,
        "cycle-boundary root solve exceeded the frozen iteration cap without meeting"
        " the §5.4 convergence criterion",
        {
            "target_cycles": target_cycles,
            "bracket_lo_s": lo,
            "max_iterations": CYCLE_SOLVE_MAX_ITERATIONS,
            "tolerance_cycles": tolerance_cycles,
        },
    )


def _latched_value(values: np.ndarray | None, index: int, name: str) -> float:
    """Per-cycle value from a resolved sequence, or exactly 1.0 when the control is off.

    Sequences are indexed by absolute cycle number. Exhausting a provided sequence
    before the horizon is covered is a caller-contract violation (the multiplier
    sequences must be resolved before the schedule is walked, §6) and raises a
    structured error rather than silently substituting 1.0 — a silent fallback would be
    an invisible nonconformance in the guard cycles.
    """
    if values is None:
        return 1.0
    if index >= values.size:
        raise ModelError(
            ModelErrorCode.CYCLE_SOLVE_NONCONVERGENT,
            f"{name} exhausted before the schedule horizon was covered; provide one"
            " value per cycle that can start in [0, horizon_s) — a sequence whose"
            " period multipliers sum to at least Phi(horizon_s) + 1 always suffices",
            {
                "reason": f"{name}_exhausted",
                "cycle_index": index,
                "values_provided": int(values.size),
            },
        )
    return float(values[index])


def build_schedule(
    phase: PhaseIntegral,
    *,
    duration_s: float,
    horizon_s: float,
    period_multipliers: np.ndarray | None,
    open_quotient: Trajectory,
    shimmer_gains: np.ndarray | None,
) -> CycleSchedule:
    """Walk cycle boundaries over ``[0, horizon_s]`` into a :class:`CycleSchedule`.

    Cycle 0 starts at ``t = 0`` exactly (§5.2). Each cycle ``k`` ends at
    ``t_{k+1} = Phi^{-1}(Mc_{k+1})`` via :func:`solve_cycle_start`, where
    ``Mc_{k+1} = sum_{j<=k} m_j`` is accumulated as an ascending running sum. The walk
    stops with the first cycle whose end reaches ``horizon_s``, so the schedule covers
    every instant of ``[0, horizon_s]`` — the horizon extends past ``duration_s`` by the
    decimator's trailing guard (§15.4: ``G`` oversampled samples beyond the last output
    instant).

    Per-cycle latching (§6): ``OQ_k`` is the open-quotient trajectory evaluated at the
    cycle-start instant ``t_k`` and held for the whole cycle — a mid-cycle trajectory
    change must not be able to redefine whether the glottis is already open. ``m_k`` and
    ``q_k`` are read from the resolved sequences by absolute cycle index; the sequences
    are resolved before the walk, never during it (the data dependency runs the other
    way: ``t_k`` depends on ``m_{k-1}``).

    Target/guard classification (§11.2): cycle ``k`` is *complete* — a target cycle —
    iff ``t_{k+1} <= duration_s``; anything overlapping the trailing guard, or a partial
    final cycle, is a guard cycle. Guard cycles carry their latched values and render
    normally but are excluded from every perturbation metric and from perturbation
    centering.

    Parameters
    ----------
    phase
        Phase integral defining the cycle contract of §5.2.
    duration_s
        Logical render duration; right edge of the realization region ``[0,
        duration_s]`` (§11.2). Must be positive.
    horizon_s
        Scheduling horizon; must satisfy ``horizon_s >= duration_s``. Cycles are
        scheduled until one ends at or beyond it.
    period_multipliers
        Resolved jitter multipliers ``m_k`` indexed by absolute cycle number, or
        ``None`` for the unperturbed schedule (every ``m_k = 1`` exactly). When
        provided, the sequence must cover every scheduled cycle: it is exhausted only if
        ``sum(m) < Phi(horizon_s)`` (up to the boundary case), and a sum of at least
        ``Phi(horizon_s) + 1`` always suffices. Every consumed multiplier must be
        positive (§11.5, over ALL cycles, guards included).
    open_quotient
        Open-quotient trajectory, latched per cycle at ``t_k``.
    shimmer_gains
        Resolved shimmer multipliers ``q_k`` indexed by absolute cycle number, or
        ``None`` for unit gains. Same coverage contract as ``period_multipliers``;
        positivity is automatic in the §12.3 construction and is not re-checked here.

    Returns
    -------
    CycleSchedule
        The resolved schedule with ``region_s = (0.0, duration_s)``.

    Raises
    ------
    ModelError
        ``NONPOSITIVE_PERIOD_MULTIPLIER`` if any consumed ``m_k <= 0`` (or is NaN);
        ``CYCLE_SOLVE_NONCONVERGENT`` from :func:`solve_cycle_start`, or — with
        ``context["reason"] = "<name>_exhausted"`` — if a provided sequence is shorter
        than the scheduled cycle count; ``NONPOSITIVE_INSTANTANEOUS_FREQUENCY``
        propagated from ``f_inst`` evaluations.
    """
    multipliers = (
        None if period_multipliers is None else np.asarray(period_multipliers, dtype=np.float64)
    )
    gains = None if shimmer_gains is None else np.asarray(shimmer_gains, dtype=np.float64)

    events: list[CycleEvent] = []
    start_s = 0.0
    accumulated_cycles_target = 0.0
    index = 0
    while True:
        multiplier = _latched_value(multipliers, index, "period_multipliers")
        if not multiplier > 0.0:
            raise ModelError(
                ModelErrorCode.NONPOSITIVE_PERIOD_MULTIPLIER,
                "period multiplier must be positive for every cycle, guards included"
                " (model-v1 §11.5); a nonpositive multiplier makes the cycle undefined",
                {"cycle_index": index, "period_multiplier": multiplier},
            )
        gain = _latched_value(gains, index, "shimmer_gains")
        latched_open_quotient = float(open_quotient.evaluate(start_s))
        accumulated_cycles_target += multiplier
        end_s = solve_cycle_start(phase, accumulated_cycles_target, start_s)
        events.append(
            CycleEvent(
                index=index,
                start_time_s=start_s,
                end_time_s=end_s,
                period_s=end_s - start_s,
                period_multiplier=multiplier,
                open_quotient=latched_open_quotient,
                shimmer_gain=gain,
                is_guard=end_s > duration_s,
            )
        )
        if end_s >= horizon_s:
            break
        start_s = end_s
        index += 1

    n_target = sum(1 for event in events if not event.is_guard)
    return CycleSchedule(
        events=tuple(events),
        region_s=(0.0, float(duration_s)),
        n_target_cycles=n_target,
        n_guard_cycles=len(events) - n_target,
    )
