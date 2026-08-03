"""Gate 2 timing suite: the cycle scheduler against independent analytic references.

Covers the model-v1 §5/§6/§11.2/§13 event-level requirements for
``klattwerk.model.schedule`` and ``klattwerk.model.flutter``:

- constant-``F0`` event times against the analytic schedule ``t_k = k / f`` across the
  supported sample rates and oversampling factors, with durations that deliberately end
  mid-cycle. Event times are compared as FLOATING seconds, never as rounded sample
  indices — integer-sample period quantization is precisely the defect §5.2 forbids;
- the linear-glide schedule against the closed-form inversion of the phase integral, and
  that closed form against a fine-grid Simpson quadrature with a stated convergence
  check;
- no integer-sample staircase: on a slow ``F0`` ramp the realized periods vary smoothly
  (strictly monotone, smooth second differences) and the measured local jitter at a zero
  jitter target stays below 1e-6 percent;
- flutter: the published formula reproduced, spectral lines at 4.7/7.1/12.7 Hz recovered
  from a long schedule's period sequence, linear scaling in amount and baseline, and
  bit-identical flutter-only schedules with no stochastic dependency anywhere in the
  scheduling path;
- per-cycle open-quotient latching at the cycle-start instant (§6);
- guard-cycle classification and count consistency with the horizon (§11.2, §15.4).

Every reference quantity comes from ``tests/independent/source_reference.py``, which is
derived from the published equations and never imports production code (enforced by
``tests/test_boundaries.py``). Threshold assertions print the achieved margin via
``_assert_within`` (visible with ``-s``); the same numbers appear on failure.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from klattwerk.model import constants
from klattwerk.model import flutter as flutter_module
from klattwerk.model import schedule as schedule_module
from klattwerk.model.flutter import flutter_delta_hz
from klattwerk.model.schedule import CycleSchedule, PhaseIntegral, build_schedule
from klattwerk.spec.model import Trajectory


def _load_reference() -> ModuleType:
    """Load the independent reference module by path, bypassing ``sys.path`` layout."""
    path = Path(__file__).resolve().parents[1] / "independent" / "source_reference.py"
    spec = importlib.util.spec_from_file_location("klattwerk_tests_source_reference", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ref = _load_reference()

SAMPLE_RATES: tuple[int, ...] = constants.SUPPORTED_SAMPLE_RATES_HZ
OVERSAMPLE_FACTORS: tuple[int, ...] = constants.SUPPORTED_OVERSAMPLE_FACTORS

# --- Gate 2 thresholds -------------------------------------------------------------------

#: Analytic event-time threshold (model-v1 §5.4): max(1e-10 s, 1e-8 * period).
EVENT_TIME_FLOOR_S = 1e-10
EVENT_TIME_REL = 1e-8
#: Measured local jitter at a zero jitter target (source spec §12.9 / Gate 2).
ZERO_JITTER_LIMIT_PCT = 1e-6
#: Flutter formula reproduction, RMS residual against the published form.
FLUTTER_RMS_LIMIT_HZ = 1e-10
#: Closed-form / production phase integral versus the fine-grid quadrature, in cycles.
PHASE_CROSSCHECK_TOL_CYCLES = 1e-9
#: Constant-F0 fixture frequencies (Hz); 199.7 lands deliberately off every sample grid.
CONSTANT_F0_HZ: tuple[float, ...] = (50.0, 70.0, 100.0, 120.0, 199.7, 250.0, 500.0)
#: Ratio bound for the slow-ramp smoothness check: analytically |ddT| / |dT| = 3 r T^2
#: (~2.8e-4 for the fixture below), so 5e-3 has ~18x headroom while a single
#: oversampled-sample staircase jump would exceed it by orders of magnitude.
RAMP_SECOND_DIFF_LIMIT = 5e-3


# --- helpers -----------------------------------------------------------------------------


def _assert_within(name: str, measured: float, limit: float) -> None:
    """Assert ``measured <= limit`` and print the achieved margin for the reviewer."""
    headroom = math.inf if measured == 0.0 else limit / measured
    line = f"[margin] {name}: measured={measured:.6e} limit={limit:.3e} headroom={headroom:.3g}x"
    print(line)
    assert measured <= limit, line


def _event_threshold_s(period_s: float) -> float:
    """The frozen analytic event-time threshold ``max(1e-10 s, 1e-8 * period)``."""
    return max(EVENT_TIME_FLOOR_S, EVENT_TIME_REL * period_s)


def _horizon_s(duration_s: float, sample_rate_hz: int, oversample_factor: int) -> float:
    """Scheduling horizon per model-v1 §15.4: last generated oversampled instant.

    The oversampled source is generated for ``k = 0 .. (N_out - 1) * M + G``, so the
    horizon is ``(N_out - 1) / fs + G / (M * fs)`` with ``N_out = round(duration * fs)``
    (round half to even, §3.2).
    """
    n_out = round(duration_s * sample_rate_hz)
    group_delay = constants.DECIMATOR_GROUP_DELAY_SAMPLES[oversample_factor]
    return (n_out - 1) / sample_rate_hz + group_delay / (oversample_factor * sample_rate_hz)


def _build(
    phase: PhaseIntegral,
    duration_s: float,
    horizon_s: float,
    *,
    multipliers: np.ndarray | None = None,
    gains: np.ndarray | None = None,
    open_quotient: Trajectory | None = None,
) -> CycleSchedule:
    """Build a schedule with default open quotient and optional resolved sequences."""
    return build_schedule(
        phase,
        duration_s=duration_s,
        horizon_s=horizon_s,
        period_multipliers=multipliers,
        open_quotient=open_quotient if open_quotient is not None else Trajectory.constant(0.6),
        shimmer_gains=gains,
    )


def _assert_contiguous(schedule: CycleSchedule) -> None:
    """Structural invariants: contiguity, exact periods, ascending indices."""
    for i, event in enumerate(schedule.events):
        assert event.index == i
        assert event.period_s == event.end_time_s - event.start_time_s
        if i > 0:
            assert event.start_time_s == schedule.events[i - 1].end_time_s
    assert schedule.events[0].start_time_s == 0.0


def _line_amplitudes(
    times_s: np.ndarray, values: np.ndarray, freqs_hz: np.ndarray
) -> np.ndarray:
    """Sine-amplitude estimate at each frequency by complex projection.

    ``A(nu) = (2 / N) |sum_k x_k exp(-2 pi i nu t_k)|`` recovers the amplitude of a
    sinusoidal component from (near-uniform) samples; the input must be detrended.
    """
    kernel = np.exp(-2j * np.pi * np.outer(freqs_hz, times_s))
    return np.asarray(2.0 * np.abs(kernel @ values) / values.size)


# --- constant F0 against t_k = k / f -------------------------------------------------------


@pytest.mark.parametrize("sample_rate_hz", SAMPLE_RATES)
@pytest.mark.parametrize("oversample_factor", OVERSAMPLE_FACTORS)
@pytest.mark.parametrize("f0_hz", CONSTANT_F0_HZ)
def test_constant_f0_event_times_match_k_over_f(
    f0_hz: float, oversample_factor: int, sample_rate_hz: int
) -> None:
    """Every event time equals k/f to max(1e-10 s, 1e-8 * period); counts match §11.2.

    The duration deliberately ends mid-cycle (40.37 nominal cycles), so a partial final
    cycle exists and the target count must be exactly 40. Floating event times are
    compared; no quantity here is ever rounded to a sample index.
    """
    n_target_expected = 40
    duration_s = (n_target_expected + 0.37) / f0_hz
    horizon_s = _horizon_s(duration_s, sample_rate_hz, oversample_factor)
    phase = PhaseIntegral(Trajectory.constant(f0_hz), 0.0)
    schedule = _build(phase, duration_s, horizon_s)
    _assert_contiguous(schedule)

    period_s = 1.0 / f0_hz
    n_events = len(schedule.events)
    expected_starts = ref.constant_f0_event_times_s(f0_hz, n_events + 1)
    starts = np.asarray([event.start_time_s for event in schedule.events])
    final_end = schedule.events[-1].end_time_s
    worst_err_s = max(
        float(np.max(np.abs(starts - expected_starts[:n_events]))),
        abs(final_end - expected_starts[n_events]),
    )
    label = f"constant F0 event time (f0={f0_hz}, fs={sample_rate_hz}, M={oversample_factor})"
    _assert_within(label, worst_err_s, _event_threshold_s(period_s))

    worst_period_err_s = float(
        np.max(np.abs(np.asarray([e.period_s for e in schedule.events]) - period_s))
    )
    _assert_within(f"{label} period", worst_period_err_s, _event_threshold_s(period_s))

    assert schedule.n_target_cycles == n_target_expected
    assert schedule.n_guard_cycles == n_events - n_target_expected >= 1
    for event in schedule.events:
        assert event.is_guard == (event.end_time_s > duration_s)
    assert final_end >= horizon_s
    assert schedule.events[-2].end_time_s < horizon_s
    assert schedule.region_s == (0.0, duration_s)


def test_constant_f0_multiplier_schedule_matches_running_sum() -> None:
    """With resolved multipliers, ``t_k = Mc_k / f`` where ``Mc_k`` is the running sum.

    This is the §5.2 cycle contract at the event level with nontrivial ``m_k``, checked
    against the independent cumulative-sum inversion; latched ``m_k``/``q_k`` must pass
    through by absolute cycle index (§6).
    """
    f0_hz, sample_rate_hz, oversample_factor = 150.0, 48000, 8
    pattern = np.array([1.0, 1.13, 0.87, 1.05, 0.95, 1.2, 0.8, 1.02, 0.98, 1.0])
    multipliers = np.tile(pattern, 6)
    gains = np.linspace(0.9, 1.1, multipliers.size)
    duration_s = 0.24
    horizon_s = _horizon_s(duration_s, sample_rate_hz, oversample_factor)
    phase = PhaseIntegral(Trajectory.constant(f0_hz), 0.0)
    schedule = _build(phase, duration_s, horizon_s, multipliers=multipliers, gains=gains)
    _assert_contiguous(schedule)

    accumulated = np.cumsum(multipliers)
    worst_ratio = 0.0
    for event in schedule.events:
        expected_end_s = accumulated[event.index] / f0_hz
        threshold_s = _event_threshold_s(multipliers[event.index] / f0_hz)
        worst_ratio = max(worst_ratio, abs(event.end_time_s - expected_end_s) / threshold_s)
        assert event.period_multiplier == multipliers[event.index]
        assert event.shimmer_gain == gains[event.index]
        assert event.open_quotient == 0.6
    _assert_within("multiplier schedule end-time error / threshold", worst_ratio, 1.0)


# --- linear glide: schedule vs closed form vs quadrature ----------------------------------

GLIDE_F_START_HZ = 90.0
GLIDE_F_END_HZ = 210.0
GLIDE_KNOT_END_S = 3.0
GLIDE_SLOPE_HZ_PER_S = (GLIDE_F_END_HZ - GLIDE_F_START_HZ) / GLIDE_KNOT_END_S
GLIDE_TRAJECTORY = Trajectory(
    times_s=(0.0, GLIDE_KNOT_END_S), values=(GLIDE_F_START_HZ, GLIDE_F_END_HZ)
)


def _glide_schedule() -> CycleSchedule:
    """1.4 s schedule on the linear glide; the whole horizon sits in one segment."""
    duration_s = 1.4
    horizon_s = _horizon_s(duration_s, 48000, 8)
    assert horizon_s < GLIDE_KNOT_END_S
    phase = PhaseIntegral(GLIDE_TRAJECTORY, 0.0)
    return _build(phase, duration_s, horizon_s)


def test_linear_glide_event_times_match_closed_form() -> None:
    """Every glide event matches the closed-form inversion within the §5.4 threshold."""
    schedule = _glide_schedule()
    _assert_contiguous(schedule)
    n_events = len(schedule.events)
    expected = ref.linear_glide_event_time_s(
        GLIDE_F_START_HZ, GLIDE_SLOPE_HZ_PER_S, np.arange(n_events + 1)
    )
    local_period_s = np.diff(expected)
    worst_ratio = 0.0
    for event in schedule.events:
        threshold_s = _event_threshold_s(float(local_period_s[event.index]))
        err_s = abs(event.start_time_s - expected[event.index])
        end_err_s = abs(event.end_time_s - expected[event.index + 1])
        worst_ratio = max(worst_ratio, err_s / threshold_s, end_err_s / threshold_s)
    _assert_within("linear glide event-time error / threshold", worst_ratio, 1.0)


def test_linear_glide_closed_form_matches_fine_grid_quadrature() -> None:
    """The closed-form inversion is verified against the convergent Simpson integral."""
    worst_cycles = 0.0
    for k in (1, 7, 40, 97, 160):
        t_k = float(ref.linear_glide_event_time_s(GLIDE_F_START_HZ, GLIDE_SLOPE_HZ_PER_S, k))
        phi = ref.numerical_phase_cycles(
            t_k,
            (0.0, GLIDE_KNOT_END_S),
            (GLIDE_F_START_HZ, GLIDE_F_END_HZ),
            0.0,
            abs_tol_cycles=1e-12,
        )
        worst_cycles = max(worst_cycles, abs(phi - k))
    _assert_within(
        "closed form vs quadrature |Phi(t_k) - k|", worst_cycles, PHASE_CROSSCHECK_TOL_CYCLES
    )


FLUTTER_GLIDE_KNOTS_S = (0.0, 2.0)
FLUTTER_GLIDE_VALUES_HZ = (140.0, 180.0)
FLUTTER_GLIDE_AMOUNT_PCT = 40.0


def test_phase_integral_with_flutter_matches_fine_grid_quadrature() -> None:
    """Production closed-form Phi with flutter agrees with the independent quadrature."""
    trajectory = Trajectory(times_s=FLUTTER_GLIDE_KNOTS_S, values=FLUTTER_GLIDE_VALUES_HZ)
    phase = PhaseIntegral(trajectory, FLUTTER_GLIDE_AMOUNT_PCT)
    worst_cycles = 0.0
    for t in (0.313, 0.777, 1.234, 1.789):
        got = float(phase.accumulated_cycles(t))
        want = ref.numerical_phase_cycles(
            t,
            FLUTTER_GLIDE_KNOTS_S,
            FLUTTER_GLIDE_VALUES_HZ,
            FLUTTER_GLIDE_AMOUNT_PCT,
            abs_tol_cycles=1e-12,
        )
        worst_cycles = max(worst_cycles, abs(got - want))
    _assert_within(
        "closed-form Phi (flutter) vs quadrature", worst_cycles, PHASE_CROSSCHECK_TOL_CYCLES
    )


def test_flutter_glide_schedule_boundaries_match_quadrature() -> None:
    """Scheduled boundaries under flutter satisfy Phi(t_k) = k against the quadrature."""
    trajectory = Trajectory(times_s=FLUTTER_GLIDE_KNOTS_S, values=FLUTTER_GLIDE_VALUES_HZ)
    phase = PhaseIntegral(trajectory, FLUTTER_GLIDE_AMOUNT_PCT)
    duration_s = 1.2
    schedule = _build(phase, duration_s, _horizon_s(duration_s, 48000, 8))
    _assert_contiguous(schedule)
    worst_ratio = 0.0
    for event in schedule.events[6::7]:
        k = event.index + 1  # the event END is boundary k
        phi = ref.numerical_phase_cycles(
            event.end_time_s,
            FLUTTER_GLIDE_KNOTS_S,
            FLUTTER_GLIDE_VALUES_HZ,
            FLUTTER_GLIDE_AMOUNT_PCT,
        )
        tolerance = PHASE_CROSSCHECK_TOL_CYCLES * max(1.0, float(k))
        worst_ratio = max(worst_ratio, abs(phi - k) / tolerance)
    _assert_within("flutter schedule |Phi(t_k) - k| / tolerance", worst_ratio, 1.0)


# --- no integer-sample staircase ------------------------------------------------------------


def test_zero_jitter_target_measures_below_threshold() -> None:
    """At a zero jitter target and constant F0 the measured local jitter is < 1e-6 %.

    199.7 Hz places the true period at a non-integer number of samples at every
    supported rate, so any hidden sample quantization would either shift every event
    (caught by the k/f test) or alternate period lengths — which this metric catches.
    """
    f0_hz, duration_s = 199.7, 0.75
    phase = PhaseIntegral(Trajectory.constant(f0_hz), 0.0)
    schedule = _build(phase, duration_s, _horizon_s(duration_s, 48000, 8))
    periods = schedule.target_periods_s()
    assert periods.size == math.floor(f0_hz * duration_s)
    _assert_within(
        "measured local jitter at zero target (constant F0)",
        ref.local_jitter_pct(periods),
        ZERO_JITTER_LIMIT_PCT,
    )


def test_slow_ramp_has_no_integer_sample_staircase() -> None:
    """On a slow ramp the realized periods vary smoothly — no repeated-then-jumped steps.

    The per-cycle period decrement (~0.9 us) is far below one oversampled sample
    (~2.6 us at 8x48 kHz), so integer-sample quantization would produce runs of equal
    periods broken by full-sample jumps: strict monotonicity and the second-difference
    bound both fail in that world, and the detrended local jitter would sit near 0.03 %
    instead of below 1e-6 %.
    """
    f_start_hz, f_end_hz, knot_end_s = 100.0, 103.7, 4.0
    slope = (f_end_hz - f_start_hz) / knot_end_s
    trajectory = Trajectory(times_s=(0.0, knot_end_s), values=(f_start_hz, f_end_hz))
    duration_s = 2.0
    phase = PhaseIntegral(trajectory, 0.0)
    schedule = _build(phase, duration_s, _horizon_s(duration_s, 48000, 8))
    periods = schedule.target_periods_s()
    assert periods.size >= 200

    diffs = np.diff(periods)
    assert np.all(diffs < 0.0), "rising F0 must yield strictly decreasing periods (no repeats)"
    second_diffs = np.abs(np.diff(diffs))
    _assert_within(
        "slow ramp max |ddT| / median |dT|",
        float(np.max(second_diffs)) / float(np.median(np.abs(diffs))),
        RAMP_SECOND_DIFF_LIMIT,
    )

    expected_times = ref.linear_glide_event_time_s(
        f_start_hz, slope, np.arange(periods.size + 1)
    )
    detrended = periods - np.diff(expected_times)
    residual_jitter_pct = (
        100.0 * float(np.mean(np.abs(np.diff(detrended)))) / float(np.mean(periods))
    )
    _assert_within(
        "detrended local jitter at zero target (slow ramp)",
        residual_jitter_pct,
        ZERO_JITTER_LIMIT_PCT,
    )


# --- flutter ---------------------------------------------------------------------------------


def test_flutter_formula_reproduced_to_published_form() -> None:
    """flutter_delta_hz matches the published KK90 form to RMS <= 1e-10 Hz."""
    times_s = np.linspace(0.0, 2.5, 100_001)
    baselines = (
        np.full_like(times_s, 130.0),
        np.linspace(90.0, 240.0, times_s.size),
    )
    worst_rms_hz = 0.0
    for f0_hz in baselines:
        for amount_pct in (17.3, 63.7, 100.0):
            got = flutter_delta_hz(times_s, f0_hz, amount_pct)
            want = ref.flutter_delta_hz_published(times_s, f0_hz, amount_pct)
            worst_rms_hz = max(worst_rms_hz, float(np.sqrt(np.mean((got - want) ** 2))))
    _assert_within("flutter formula RMS residual [Hz]", worst_rms_hz, FLUTTER_RMS_LIMIT_HZ)

    zero = flutter_delta_hz(times_s, baselines[0], 0.0)
    assert np.all(np.asarray(zero) == 0.0), "zero flutter amount must be exact zeros"


def test_flutter_scales_linearly_in_amount_and_baseline() -> None:
    """Linear scaling: exact under power-of-two ratios, ~1 ulp otherwise."""
    times_s = np.linspace(0.0, 1.7, 20_011)
    base = np.asarray(flutter_delta_hz(times_s, 120.0, 21.7))
    doubled_amount = np.asarray(flutter_delta_hz(times_s, 120.0, 2.0 * 21.7))
    doubled_baseline = np.asarray(flutter_delta_hz(times_s, 240.0, 21.7))
    assert np.array_equal(doubled_amount, 2.0 * base), "FL doubling must scale exactly"
    assert np.array_equal(doubled_baseline, 2.0 * base), "F0 doubling must scale exactly"

    amount_1 = np.asarray(flutter_delta_hz(times_s, 130.0, 10.0))
    amount_3 = np.asarray(flutter_delta_hz(times_s, 130.0, 30.0))
    scale = float(np.max(np.abs(amount_3)))
    _assert_within(
        "flutter 3x-amount deviation from linearity (fraction of peak)",
        float(np.max(np.abs(amount_3 - 3.0 * amount_1))) / scale,
        1e-14,
    )
    f0_1 = np.asarray(flutter_delta_hz(times_s, 130.0, 21.7))
    f0_3 = np.asarray(flutter_delta_hz(times_s, 390.0, 21.7))
    scale = float(np.max(np.abs(f0_3)))
    _assert_within(
        "flutter 3x-baseline deviation from linearity (fraction of peak)",
        float(np.max(np.abs(f0_3 - 3.0 * f0_1))) / scale,
        1e-14,
    )


def test_flutter_modulation_lines_recovered_from_period_sequence() -> None:
    """A long flutter-only schedule shows lines at 4.7, 7.1, 12.7 Hz and nothing else.

    Because each cycle satisfies ``integral f_inst = 1`` exactly, ``1/T_k`` is exactly
    the cycle-average of ``f_inst``, so each flutter line appears in the period sequence
    at amplitude ``f0 * (FL/5000) * sinc(f_line / f0)`` (the one-cycle averaging window).
    """
    f0_hz, amount_pct, duration_s = 120.0, 100.0, 12.0
    phase = PhaseIntegral(Trajectory.constant(f0_hz), amount_pct)
    schedule = _build(phase, duration_s, _horizon_s(duration_s, 48000, 8))
    events = schedule.events[: schedule.n_target_cycles]
    periods = np.asarray([e.period_s for e in events])
    midpoints_s = np.asarray([e.start_time_s for e in events]) + 0.5 * periods
    frequency_hz = 1.0 / periods
    detrended = frequency_hz - float(np.mean(frequency_hz))

    line_amplitude_hz = f0_hz * amount_pct / 5000.0
    worst_freq_err_hz = 0.0
    worst_amp_rel_err = 0.0
    for line_hz in (4.7, 7.1, 12.7):
        grid = np.arange(line_hz - 0.4, line_hz + 0.4001, 0.01)
        amplitudes = _line_amplitudes(midpoints_s, detrended, grid)
        peak_index = int(np.argmax(amplitudes))
        expected = line_amplitude_hz * float(np.sinc(line_hz / f0_hz))
        worst_freq_err_hz = max(worst_freq_err_hz, abs(float(grid[peak_index]) - line_hz))
        worst_amp_rel_err = max(
            worst_amp_rel_err, abs(float(amplitudes[peak_index]) - expected) / expected
        )
    _assert_within("flutter line frequency error [Hz]", worst_freq_err_hz, 0.05)
    _assert_within("flutter line amplitude relative error", worst_amp_rel_err, 0.05)

    off_line = float(
        _line_amplitudes(midpoints_s, detrended, np.asarray([9.7]))[0]
    )
    _assert_within(
        "off-line (9.7 Hz) amplitude / weakest expected line",
        off_line / (line_amplitude_hz * float(np.sinc(12.7 / f0_hz))),
        0.1,
    )


def test_flutter_only_schedule_is_bit_identical_and_seed_free() -> None:
    """Flutter-only scheduling is deterministic: repeatable and structurally seed-free.

    The scheduling API takes no seed, so seed independence is asserted structurally:
    two independent builds are bit-identical, and neither ``flutter.py`` nor
    ``schedule.py`` imports any stochastic machinery (the named-stream PRNG, stdlib
    ``random``/``secrets``, or ``numpy.random``) — model-v1 §13: a flutter-only render
    is bit-identical across seeds because nothing here can observe a seed.
    """

    def build_once() -> CycleSchedule:
        phase = PhaseIntegral(Trajectory.constant(220.0), 25.0)
        return _build(phase, 0.6, _horizon_s(0.6, 44100, 16))

    first, second = build_once(), build_once()
    assert first.events == second.events
    assert first.n_target_cycles == second.n_target_cycles

    forbidden_top_level = {"random", "secrets"}
    for module in (flutter_module, schedule_module):
        source_path = Path(module.__file__ or "")
        source = source_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(source_path))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                prefix = "." * node.level
                if node.module:
                    imported.add(prefix + node.module)
                else:
                    imported.update(prefix + alias.name for alias in node.names)
        stochastic = {
            name
            for name in imported
            if name.split(".")[-1] == "rng" or name.split(".")[0] in forbidden_top_level
        }
        assert not stochastic, f"{source_path.name} imports stochastic machinery: {stochastic}"
        assert "np.random" not in source and "default_rng" not in source


# --- per-cycle latching ----------------------------------------------------------------------


def test_open_quotient_latches_at_cycle_start() -> None:
    """An OQ knot just after a cycle start affects the NEXT cycle, not that cycle (§6).

    At 100 Hz the cycle starts sit at 0.00, 0.01, 0.02, ... s. A step placed over
    (0.0101, 0.0102) — just after the cycle-1 start — must leave cycle 1 at the old
    value and move cycle 2 to the new one; a step ending at 0.0199 — just before the
    cycle-2 start — must already affect cycle 2.
    """
    f0_hz, duration_s = 100.0, 0.05
    horizon_s = _horizon_s(duration_s, 48000, 4)
    phase = PhaseIntegral(Trajectory.constant(f0_hz), 0.0)

    after_start = Trajectory(times_s=(0.0, 0.0101, 0.0102), values=(0.5, 0.5, 0.8))
    schedule = _build(phase, duration_s, horizon_s, open_quotient=after_start)
    assert schedule.events[0].open_quotient == 0.5
    assert schedule.events[1].open_quotient == 0.5, "knot after t_1 must not affect cycle 1"
    assert schedule.events[2].open_quotient == 0.8, "knot before t_2 must affect cycle 2"
    assert all(event.open_quotient == 0.8 for event in schedule.events[3:])

    before_start = Trajectory(times_s=(0.0, 0.0197, 0.0199), values=(0.5, 0.5, 0.7))
    schedule = _build(phase, duration_s, horizon_s, open_quotient=before_start)
    assert schedule.events[1].open_quotient == 0.5
    assert schedule.events[2].open_quotient == 0.7, "knot just before t_2 must affect cycle 2"


# --- guard cycles ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("f0_hz", "duration_s"),
    [(100.0, 0.2035), (500.0, 0.0818)],
    ids=["one-guard", "two-guards"],
)
def test_partial_final_cycle_is_guard_and_counts_match_horizon(
    f0_hz: float, duration_s: float
) -> None:
    """A partial final cycle is guard material; counts are fixed by the horizon (§11.2).

    ``N = max{n : t_n <= duration}`` target cycles, and the walk continues to the first
    boundary at or past the §15.4 horizon, so the total count is ``ceil(f * horizon)``
    at constant ``F0``. The cycle containing ``duration_s`` must be classified guard.
    """
    sample_rate_hz, oversample_factor = 48000, 8
    horizon_s = _horizon_s(duration_s, sample_rate_hz, oversample_factor)
    phase = PhaseIntegral(Trajectory.constant(f0_hz), 0.0)
    schedule = _build(phase, duration_s, horizon_s)
    _assert_contiguous(schedule)

    n_target_expected = math.floor(f0_hz * duration_s + 1e-9)
    n_total_expected = math.ceil(f0_hz * horizon_s - 1e-9)
    assert schedule.n_target_cycles == n_target_expected
    assert len(schedule.events) == n_total_expected
    assert schedule.n_guard_cycles == n_total_expected - n_target_expected >= 1
    assert schedule.region_s == (0.0, duration_s)
    assert schedule.target_periods_s().size == n_target_expected
    assert schedule.target_amplitudes().size == n_target_expected

    straddling = [
        event
        for event in schedule.events
        if event.start_time_s < duration_s < event.end_time_s
    ]
    assert len(straddling) == 1, "exactly one partial final cycle must contain duration_s"
    assert straddling[0].is_guard, "the partial final cycle must be excluded from the target set"
    for event in schedule.events:
        assert event.is_guard == (event.end_time_s > duration_s)
    assert schedule.events[-1].end_time_s >= horizon_s
    assert schedule.events[-2].end_time_s < horizon_s
