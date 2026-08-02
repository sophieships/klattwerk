"""Frozen numerical constants of the ``cascade-klatt-v1`` model.

Every magic number in the normative signal path lives here and nowhere else. A change
to any value in this module changes what the renderer sounds like and therefore requires
a new ``model_version``, not a patch release. See ``specs/model-v1.md`` for the semantics
each constant carries and ``specs/adr/`` for the decisions that fixed them.

This module is coordinator-owned: subsystem agents read it and must not edit it.
"""

from __future__ import annotations

from typing import Final

# --- identity -------------------------------------------------------------------------

#: Audible/DSP semantics version. Any intentional change to the sound requires a new value.
MODEL_VERSION: Final[str] = "cascade-klatt-v1"

#: Serialization contract version, independent of :data:`MODEL_VERSION`.
SCHEMA_VERSION: Final[str] = "klattwerk.voice/v1"

# --- rates and oversampling -----------------------------------------------------------

SUPPORTED_SAMPLE_RATES_HZ: Final[tuple[int, int]] = (44100, 48000)
DEFAULT_SAMPLE_RATE_HZ: Final[int] = 48000

#: Release-valid source oversampling factor.
OVERSAMPLE_DEFAULT: Final[int] = 8
#: Fast iteration only. Renders at this factor are not valid for release conformance.
OVERSAMPLE_DEVELOPMENT: Final[int] = 4
#: Convergence reference the default factor is measured against.
OVERSAMPLE_REFERENCE: Final[int] = 16
SUPPORTED_OVERSAMPLE_FACTORS: Final[tuple[int, int, int]] = (4, 8, 16)

# --- decimator ------------------------------------------------------------------------

#: Passband edge as a fraction of the final sample rate.
DECIMATOR_PASSBAND_EDGE: Final[float] = 0.45
#: Stopband edge as a fraction of the final sample rate.
DECIMATOR_STOPBAND_EDGE: Final[float] = 0.50
#: Cutoff, midway between the band edges, as a fraction of the final sample rate.
DECIMATOR_CUTOFF_EDGE: Final[float] = 0.475

#: Requirements the realized response must meet (model-v1 §15.2).
DECIMATOR_STOPBAND_ATTENUATION_DB: Final[float] = 100.0
DECIMATOR_PASSBAND_RIPPLE_DB: Final[float] = 0.01

#: Design attenuation, deliberately above the requirement: the Kaiser order estimate is
#: approximate, and designing at exactly 100 dB measures 99.90 dB at M=4, i.e. it fails.
DECIMATOR_DESIGN_ATTENUATION_DB: Final[float] = 105.0
#: Kaiser shape parameter, 0.1102 * (A_design - 8.7).
DECIMATOR_KAISER_BETA: Final[float] = 10.61226

#: Tap count and integer group delay per oversampling factor, fixed by the design above.
DECIMATOR_TAP_COUNT: Final[dict[int, int]] = {4: 543, 8: 1083, 16: 2165}
DECIMATOR_GROUP_DELAY_SAMPLES: Final[dict[int, int]] = {4: 271, 8: 541, 16: 1082}

# --- source ---------------------------------------------------------------------------

#: Frequency at which the radiation first-difference has exactly unity magnitude.
#: A project convention, not a historical compatibility claim.
RADIATION_NORMALIZATION_HZ: Final[float] = 1000.0

#: Frequency at which ``tilt_db_at_3khz`` specifies the source-tilt attenuation.
TILT_REFERENCE_HZ: Final[float] = 3000.0

#: Peak-normalizing factor of u(x) = K (x^2 - x^3) on the open phase; K = 27/4 places
#: the unit peak at :data:`GLOTTAL_PULSE_PEAK_PHASE`.
GLOTTAL_PULSE_NORMALIZATION: Final[float] = 27.0 / 4.0
#: Normalized open-phase position of the flow-pulse peak.
GLOTTAL_PULSE_PEAK_PHASE: Final[float] = 2.0 / 3.0

#: Klatt three-sine flutter component frequencies, in Hz.
FLUTTER_COMPONENT_HZ: Final[tuple[float, float, float]] = (12.7, 7.1, 4.7)
#: Divisor applied to ``flutter_amount_pct`` in the published formula.
FLUTTER_AMOUNT_SCALE: Final[float] = 50.0
#: Divisor applied to the baseline F0 in the published formula.
FLUTTER_F0_SCALE: Final[float] = 100.0

# --- tract ----------------------------------------------------------------------------

N_ORAL_FORMANTS: Final[int] = 5

#: Block length in samples for the time-varying fast path (ADR-006). Coefficients are
#: evaluated at the block MIDPOINT, not its leading edge: holding a parameter at its
#: block-start value delays every trajectory by half a block, and that systematic lag —
#: not the staircase itself — dominates the fast path's error against the per-sample
#: reference. Midpoint evaluation is unbiased. The per-sample scalar reference remains in
#: the repository and is the correctness baseline. See ADR-006 for the measurements that
#: fixed both this value and the evaluation point.
TIME_VARYING_BLOCK_LEN: Final[int] = 8

# --- stochastic streams ---------------------------------------------------------------

#: Domain-separation string hashed into every named PRNG stream state.
RNG_DOMAIN_SEPARATOR: Final[str] = "klattwerk-rng-stream-v1"

#: Stream names the model requires. A new stochastic control requires a NEW name here,
#: never the reuse of an existing stream, so that enabling one control cannot perturb
#: another.
RNG_REQUIRED_STREAM_NAMES: Final[tuple[str, str, str]] = ("aspiration", "jitter", "shimmer")

#: Diagnostic stream used only by broadband probe signals. It never appears in a voice
#: render, so it cannot disturb the reproducibility of one.
RNG_PROBE_STREAM_NAME: Final[str] = "probe"

#: Every reserved stream name.
RNG_STREAM_NAMES: Final[tuple[str, ...]] = (*RNG_REQUIRED_STREAM_NAMES, RNG_PROBE_STREAM_NAME)

#: Scale mapping a uniform variable on [-1, 1) to unit theoretical variance.
UNIT_VARIANCE_UNIFORM_SCALE: Final[float] = 1.7320508075688772  # sqrt(3)

# --- perturbation solving -------------------------------------------------------------

#: Absolute convergence tolerance, in percentage points, for the finite-sequence
#: jitter and shimmer scale solve.
PERTURBATION_SOLVE_TOLERANCE_PCT: Final[float] = 1e-9
#: Maximum bisection iterations before the target is declared unreachable.
PERTURBATION_SOLVE_MAX_ITERATIONS: Final[int] = 200
#: Maximum fixed-point iterations for stabilizing the complete-cycle count N.
CYCLE_COUNT_FIXED_POINT_MAX_ITERATIONS: Final[int] = 16
#: Fewest complete cycles in the realization region for a nonzero perturbation target.
MIN_CYCLES_FOR_PERTURBATION: Final[int] = 2

# --- cycle-boundary solving -----------------------------------------------------------

#: Convergence criterion for locating a cycle boundary in the accumulated phase:
#: |phi(t_k) - Mc_k| <= CYCLE_SOLVE_RELATIVE_TOLERANCE * max(1, Mc_k), in cycles.
#: The bound is relative to accumulated cycles rather than absolute because at the
#: envelope corner (60 s at 500 Hz) the phase integral's own binary64 evaluation error is
#: already about 3e-12 cycles, so an absolute 1e-12 criterion would be unreachable and
#: would turn a healthy solve into a spurious nonconvergence error. See model-v1 §5.4.
CYCLE_SOLVE_RELATIVE_TOLERANCE: Final[float] = 1e-13
CYCLE_SOLVE_MAX_ITERATIONS: Final[int] = 200

# --- reporting ------------------------------------------------------------------------

#: Default steady-state analysis region: [d, duration - d] with d as below. Edge material
#: carries filter startup and the decimator's pre-ring and is excluded from steady-state
#: level reporting, never from the render itself.
STEADY_STATE_MARGIN_S: Final[float] = 0.2
STEADY_STATE_MARGIN_FRACTION: Final[float] = 0.2
