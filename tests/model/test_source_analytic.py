"""Gate 2 source-chain suite: pulse, radiation, tilt, and the source-only renderer.

Covers the model-v1 §7/§8/§9/§10.4/§15.4 requirements for ``klattwerk.model.pulse`` and
``klattwerk.model.source`` against independently derived references — the strict renderer
targets of the charter §3.8 contract matrix, verified without any acoustic analyzer:

- the normalized pulse equals the published unit-peak form ``(27/4)(x^2 - x^3)``, its peak
  is exactly 1 at ``phase = (2/3) OQ`` across the accepted quotient envelope, and its
  support is exactly the open interval ``(0, OQ)`` of cycle phase — the strict
  source-domain open-quotient target (§7.2);
- the radiation normalization makes ``|R|`` exactly 1 at 1 kHz at every supported
  oversampled rate, measured via a complex transfer evaluation that shares no algebra with
  the implementation's ``2 sin`` identity (§8.1);
- the tilt closed form realizes the requested 3 kHz attenuation to the 1e-6 dB analytic
  requirement over ``T in [0, 40]`` dB and all supported rates, and agrees with the
  §8.2-sanctioned independent bisection cross-check; the ``T = 0`` bypass is exact (§8.2);
- the rendered periodic stem equals an independent reconstruction of the full frozen tap
  order — pulse, radiation applied exactly once, voicing gain, tilt — built from published
  formulas and explicit sample recursions. Equality to a once-differentiated reference is
  the §8.1 single-application audit: a second differentiation would be an O(1) mismatch;
- the source-domain open quotient is recovered from the rendered stem itself by undoing
  the radiation integral, cycle by cycle (charter §3.8: exact source-domain target);
- ``voicing_gain_db`` and ``aspiration_gain_db`` are exact digital gains: the aspiration
  stem is bit-identical to the named stream's §10.3 mapping times its dB gain, and a
  +20 dB voicing change scales the periodic stem by exactly 10 to rounding (§9);
- chain-level stream independence (§10.2): the aspiration stem is bit-identical across
  oversample factors, jitter/shimmer toggles, and duration extension (prefix), and the
  periodic stem is bit-identical across seeds when every stochastic control is off;
- ``N_out = round(duration_s * fs)`` exactly, renders are bit-deterministic, a nonfinite
  sample is a structured refusal, and ``keep_oversampled`` changes no returned sample.

Every reference quantity comes from ``tests/independent/source_reference.py``, which never
imports production code (enforced by ``tests/test_boundaries.py``). Threshold assertions
print the achieved margin via ``_assert_within`` (visible with ``-s``).
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from klattwerk.model import constants
from klattwerk.model.errors import ModelError, ModelErrorCode
from klattwerk.model.pulse import (
    apply_radiation,
    apply_tilt,
    normalized_pulse,
    radiation_gain,
    tilt_pole,
)
from klattwerk.model.resample import decimate, design_decimator
from klattwerk.model.rng import open_stream
from klattwerk.model.source import SourceResult, render_source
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


def _load_reference() -> ModuleType:
    """Load the independent reference module by path, bypassing ``sys.path`` layout."""
    path = Path(__file__).resolve().parents[1] / "independent" / "source_reference.py"
    spec = importlib.util.spec_from_file_location("klattwerk_tests_source_reference", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


reference = _load_reference()


def _assert_within(name: str, measured: float, limit: float) -> None:
    """Assert ``measured <= limit`` and print the achieved margin for the reviewer."""
    headroom = math.inf if measured == 0.0 else limit / measured
    line = f"[margin] {name}: measured={measured:.6e} limit={limit:.3e} headroom={headroom:.3g}x"
    print(line)
    assert measured <= limit, line


# --- Gate 2 thresholds ---------------------------------------------------------------

#: |g_r * |1 - e^{-j w1}| - 1| at the 1 kHz reference (§8.1 quotes <= 1.1e-16 measured).
RADIATION_NORMALIZATION_LIMIT = 5e-16
#: |realized attenuation - T| at 3 kHz, the §8.2 analytic requirement.
TILT_ATTENUATION_LIMIT_DB = 1e-6
#: |closed-form pole - bisection pole|; both are exact to rounding of the same condition.
TILT_POLE_AGREEMENT_LIMIT = 1e-10
#: lfilter (FMA-contracted on arm64, D-040) versus the explicit reference recursion, on a
#: unit-scale input; the one-pole error is bounded, not accumulating.
TILT_RECURSION_LIMIT = 1e-12
#: Chain reconstruction, max |rendered - reference| / max |reference| at the oversampled
#: rate. Dominated by the §5.4 solver tolerance at cycle boundaries, ~1e-9; a second
#: radiation application or a wrong tap order is an O(1) mismatch.
CHAIN_RELATIVE_LIMIT = 1e-8
#: Source-domain OQ recovery, in units of oversampled samples per period (worst-case
#: boundary-sample count for an interval measurement plus cumsum noise).
OQ_RECOVERY_LIMIT_SAMPLES = 3.0
#: Relative error of the +20 dB voicing-gain scaling against an exact factor of 10.
GAIN_LINEARITY_LIMIT = 1e-12

#: All six supported oversampled rates (§15.1).
ALL_FS_OS: tuple[float, ...] = tuple(
    float(rate * factor)
    for rate in constants.SUPPORTED_SAMPLE_RATES_HZ
    for factor in constants.SUPPORTED_OVERSAMPLE_FACTORS
)

#: Tilt grid spanning the schema envelope, small values included (§8.2 cancellation zone).
TILT_GRID_DB: tuple[float, ...] = (1e-3, 0.1, 1.0, 3.0, 6.0, 10.0, 20.0, 40.0)

# --- chain fixture: off-grid F0, small render, development oversampling -------------------

CHAIN_F0_HZ = 123.4
CHAIN_DURATION_S = 0.0601
CHAIN_SAMPLE_RATE_HZ = 44100
CHAIN_FACTOR = 4
CHAIN_VOICING_GAIN_DB = -6.0
CHAIN_ASPIRATION_GAIN_DB = -24.0


def _tract() -> TractSpec:
    """A fixed five-formant cascade; the source layer never reads it."""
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
    seed: int = 0,
    duration_s: float = CHAIN_DURATION_S,
    sample_rate_hz: int = CHAIN_SAMPLE_RATE_HZ,
    factor: int = CHAIN_FACTOR,
    f0_hz: float = CHAIN_F0_HZ,
    open_quotient: float = 0.6,
    tilt_db: float = 0.0,
    voicing_gain_db: float = CHAIN_VOICING_GAIN_DB,
    aspiration_gain_db: Trajectory | float = CHAIN_ASPIRATION_GAIN_DB,
    jitter_pct: float = 0.0,
    shimmer_pct: float = 0.0,
) -> VoiceSpec:
    """Build a resolved voice specification around the source controls under test.

    Flutter is off in every fixture: the chain reference reconstructs phase as
    ``f0 * t``, exact only for a constant unfluttered baseline (the fluttered schedule
    has its own Gate 2 suite).

    Parameters
    ----------
    seed
        Root seed for the named PRNG streams.
    duration_s, sample_rate_hz, factor
        Render geometry: logical duration, base rate, source oversampling factor.
    f0_hz, open_quotient, tilt_db, voicing_gain_db, aspiration_gain_db
        Constant source controls (``aspiration_gain_db`` may be a full trajectory).
    jitter_pct, shimmer_pct
        Perturbation targets in percent; 0 disables the control.

    Returns
    -------
    VoiceSpec
        A fully resolved specification.
    """
    aspiration = (
        aspiration_gain_db
        if isinstance(aspiration_gain_db, Trajectory)
        else Trajectory.constant(float(aspiration_gain_db))
    )
    render = RenderSettings(
        sample_rate_hz=int(sample_rate_hz),
        duration_s=float(duration_s),
        source_oversample_factor=int(factor),
        seed=int(seed),
        output_gain_db=Trajectory.constant(0.0),
        headroom_policy="error",
    )
    source = SourceSpec(
        f0_hz=Trajectory.constant(f0_hz),
        open_quotient=Trajectory.constant(open_quotient),
        tilt_db_at_3khz=Trajectory.constant(tilt_db),
        voicing_gain_db=Trajectory.constant(voicing_gain_db),
        aspiration_gain_db=aspiration,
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
    return VoiceSpec(
        schema_version=constants.SCHEMA_VERSION,
        model_version=constants.MODEL_VERSION,
        render=render,
        source=source,
        tract=_tract(),
        analysis_request=None,
    )


def _reference_chain(spec: VoiceSpec, factor: int) -> np.ndarray:
    """Independent reconstruction of the oversampled periodic stem (§2.2 tap order).

    Built for a constant, unperturbed, unfluttered spec only: absolute phase is
    ``f0 * t`` exactly, so the cycle phase is its fractional part and no production
    scheduling code is needed. The tap order — pulse, (unit shimmer), radiation exactly
    once, voicing gain, tilt — is applied via the reference kernels; the tilt pole comes
    from the reference bisection, never from the production closed form.
    """
    fs = spec.render.sample_rate_hz
    fs_os = float(fs * factor)
    n_out = round(spec.render.duration_s * fs)
    guard = constants.DECIMATOR_GROUP_DELAY_SAMPLES[factor]
    n_os = (n_out - 1) * factor + guard + 1

    t_os = np.arange(n_os, dtype=np.float64) / fs_os
    f0 = float(spec.source.f0_hz.values[0])
    phase_abs = f0 * t_os
    phase = phase_abs - np.floor(phase_abs)
    pulse = reference.normalized_flow_pulse(phase, float(spec.source.open_quotient.values[0]))

    g_r = 1.0 / reference.first_difference_magnitude(
        constants.RADIATION_NORMALIZATION_HZ, fs_os
    )
    radiated = reference.first_difference(pulse, g_r)
    voiced = radiated * 10.0 ** (float(spec.source.voicing_gain_db.values[0]) / 20.0)

    tilt_db = float(spec.source.tilt_db_at_3khz.values[0])
    pole = reference.solve_tilt_pole_bisection(tilt_db, constants.TILT_REFERENCE_HZ, fs_os)
    return np.asarray(reference.one_pole_lowpass(voiced, pole))


# --- §7.2: normalized pulse ----------------------------------------------------------------

OQ_GRID: tuple[float, ...] = (0.2, 0.35, 0.5, 0.6, 0.75, 0.9)


@pytest.mark.parametrize("oq", OQ_GRID)
def test_pulse_matches_published_form(oq: float) -> None:
    """The kernel equals the re-derived ``(27/4)(x^2 - x^3)`` bit for bit (§7.2)."""
    phase = np.linspace(-0.25, 1.25, 4001)
    produced = normalized_pulse(phase, oq)
    expected = reference.normalized_flow_pulse(phase, oq)
    assert np.array_equal(produced, expected)
    assert float(np.min(produced)) >= 0.0
    assert float(np.max(produced)) <= 1.0


@pytest.mark.parametrize("oq", OQ_GRID)
def test_pulse_unit_peak_is_exact(oq: float) -> None:
    """The peak at ``phase = (2/3) OQ`` is exactly 1.0, not approximately (§7.2)."""
    peak_phase = constants.GLOTTAL_PULSE_PEAK_PHASE * oq
    value = normalized_pulse(np.array([peak_phase]), oq)
    assert value[0] == 1.0


@pytest.mark.parametrize("oq", (0.2, 0.6, 0.9))
def test_pulse_support_is_exactly_the_open_interval(oq: float) -> None:
    """``u > 0`` iff ``phase in (0, OQ)`` — the strict source-domain OQ target (§7.2)."""
    inside = np.array([oq * 1e-9, oq * 0.25, oq * (1.0 - 1e-9)])
    assert bool(np.all(normalized_pulse(inside, oq) > 0.0))
    closed = np.array([0.0, -0.25, oq, 0.5 * (oq + 1.0), 0.999999, 1.0, np.nan, np.inf])
    assert bool(np.all(normalized_pulse(closed, oq) == 0.0))


def test_pulse_rejects_out_of_domain_quotients() -> None:
    """Quotients outside ``(0, 1]`` are caller bugs, not model refusals (§7.2)."""
    phase = np.array([0.25])
    for bad in (0.0, -0.3, 1.0 + 1e-9, math.nan, math.inf):
        with pytest.raises(TypeError):
            normalized_pulse(phase, bad)


# --- §8.1: radiation -----------------------------------------------------------------------

def test_radiation_gain_normalizes_1khz_at_every_supported_rate() -> None:
    """``g_r`` makes ``|R|`` exactly 1 at 1 kHz, to floating-point error (§8.1)."""
    worst = 0.0
    for fs_os in ALL_FS_OS:
        magnitude = radiation_gain(fs_os) * reference.first_difference_magnitude(
            constants.RADIATION_NORMALIZATION_HZ, fs_os
        )
        worst = max(worst, abs(magnitude - 1.0))
    _assert_within("radiation 1 kHz normalization residual", worst, RADIATION_NORMALIZATION_LIMIT)


def test_radiation_matches_reference_difference_bit_for_bit() -> None:
    """The §8.1 difference equation, including the zero initial state, exactly."""
    rng = np.random.default_rng(1234)
    x = rng.normal(size=2048)
    fs_os = ALL_FS_OS[0]
    y, final_state = apply_radiation(x, fs_os)
    expected = reference.first_difference(x, radiation_gain(fs_os))
    assert np.array_equal(y, expected)
    assert final_state == x[-1]


def test_radiation_chunking_is_bit_identical() -> None:
    """Chunked application with carried state reproduces the single call (§8.1)."""
    rng = np.random.default_rng(99)
    x = rng.normal(size=1000)
    fs_os = ALL_FS_OS[-1]
    single, _ = apply_radiation(x, fs_os)
    pieces = []
    state = 0.0
    for chunk in np.split(x, [1, 7, 400, 401, 999]):
        y, state = apply_radiation(chunk, fs_os, zi=state)
        pieces.append(y)
    assert np.array_equal(np.concatenate(pieces), single)
    empty, state_after = apply_radiation(np.array([]), fs_os, zi=state)
    assert empty.size == 0 and state_after == state


def test_radiation_rejects_unsupported_rate() -> None:
    """A rate that cannot carry the 1 kHz reference is a structured refusal (§8.1)."""
    with pytest.raises(ModelError) as excinfo:
        radiation_gain(1500.0)
    assert excinfo.value.code is ModelErrorCode.UNSUPPORTED_SAMPLE_RATE


# --- §8.2: spectral tilt -------------------------------------------------------------------

def test_tilt_attenuation_meets_the_analytic_requirement() -> None:
    """Realized 3 kHz attenuation equals ``T`` to 1e-6 dB over the envelope (§8.2)."""
    worst = 0.0
    for fs_os in ALL_FS_OS:
        for tilt_db in TILT_GRID_DB:
            pole = tilt_pole(tilt_db, fs_os)
            assert 0.0 < pole < 1.0
            realized = reference.one_pole_attenuation_db(
                pole, constants.TILT_REFERENCE_HZ, fs_os
            )
            worst = max(worst, abs(realized - tilt_db))
    _assert_within("tilt 3 kHz attenuation residual [dB]", worst, TILT_ATTENUATION_LIMIT_DB)


def test_tilt_pole_agrees_with_independent_bisection() -> None:
    """The closed form matches the §8.2-sanctioned bisection cross-check (§8.2)."""
    worst = 0.0
    for fs_os in ALL_FS_OS:
        for tilt_db in TILT_GRID_DB:
            closed = tilt_pole(tilt_db, fs_os)
            bisected = reference.solve_tilt_pole_bisection(
                tilt_db, constants.TILT_REFERENCE_HZ, fs_os
            )
            worst = max(worst, abs(closed - bisected))
    _assert_within("tilt pole closed-form vs bisection", worst, TILT_POLE_AGREEMENT_LIMIT)


def test_tilt_zero_is_the_exact_bypass() -> None:
    """``T = 0`` gives pole exactly 0.0 and an identity filter (§8.2)."""
    for fs_os in ALL_FS_OS:
        assert tilt_pole(0.0, fs_os) == 0.0
    x = np.random.default_rng(7).normal(size=256)
    y, final_state = apply_tilt(x, 0.0)
    assert np.array_equal(y, x)
    assert y is not x
    assert final_state == y[-1]


def test_tilt_apply_matches_reference_recursion() -> None:
    """The lfilter realization tracks the explicit §8.2 recursion (D-040 FMA bound)."""
    rng = np.random.default_rng(20260802)
    x = rng.normal(size=4096)
    fs_os = ALL_FS_OS[0]
    worst = 0.0
    for tilt_db in (0.5, 6.0, 40.0):
        pole = tilt_pole(tilt_db, fs_os)
        y, _ = apply_tilt(x, pole)
        expected = reference.one_pole_lowpass(x, pole)
        worst = max(worst, float(np.max(np.abs(y - expected))))
    _assert_within("tilt lfilter vs reference recursion", worst, TILT_RECURSION_LIMIT)


def test_tilt_chunking_is_bit_identical() -> None:
    """Chunked application with carried state reproduces the single call (§8.2)."""
    rng = np.random.default_rng(11)
    x = rng.normal(size=1000)
    pole = tilt_pole(12.0, ALL_FS_OS[2])
    single, _ = apply_tilt(x, pole)
    pieces = []
    state = 0.0
    for chunk in np.split(x, [3, 64, 65, 500]):
        y, state = apply_tilt(chunk, pole, zi=state)
        pieces.append(y)
    assert np.array_equal(np.concatenate(pieces), single)


def test_tilt_rejects_out_of_domain_inputs() -> None:
    """Free-hand poles and negative tilts are caller bugs (§8.2)."""
    with pytest.raises(TypeError):
        tilt_pole(-1.0, ALL_FS_OS[0])
    for bad_pole in (1.0, -0.1, math.nan):
        with pytest.raises(TypeError):
            apply_tilt(np.zeros(4), bad_pole)
    with pytest.raises(ModelError) as excinfo:
        tilt_pole(6.0, 4000.0)
    assert excinfo.value.code is ModelErrorCode.UNSUPPORTED_SAMPLE_RATE


# --- render_source: geometry, determinism, chain conformance -------------------------------

def test_render_length_is_the_rounded_duration() -> None:
    """``N_out = round(duration_s * fs)``, half to even, both stems (§3.2, §15.4)."""
    for fs in constants.SUPPORTED_SAMPLE_RATES_HZ:
        spec = _make_spec(duration_s=CHAIN_DURATION_S, sample_rate_hz=fs)
        result = render_source(spec)
        n_out = round(CHAIN_DURATION_S * fs)
        assert result.periodic.shape == (n_out,)
        assert result.aspiration.shape == (n_out,)


def test_render_is_bit_deterministic_and_periodic_seed_free() -> None:
    """Same spec, same bits; with stochastic controls off the seed moves nothing but
    aspiration (§10.2)."""
    first = render_source(_make_spec(seed=3))
    again = render_source(_make_spec(seed=3))
    assert first.periodic.tobytes() == again.periodic.tobytes()
    assert first.aspiration.tobytes() == again.aspiration.tobytes()

    other_seed = render_source(_make_spec(seed=4))
    assert first.periodic.tobytes() == other_seed.periodic.tobytes()
    assert first.aspiration.tobytes() != other_seed.aspiration.tobytes()


@pytest.mark.parametrize("tilt_db", (0.0, 6.0))
def test_periodic_stem_matches_the_independent_chain(tilt_db: float) -> None:
    """The oversampled stem equals the reference tap order — pulse, radiation exactly
    once, voicing gain, tilt (§2.2, §8.1 single-application audit)."""
    spec = _make_spec(tilt_db=tilt_db)
    result = render_source(spec, keep_oversampled=True)
    assert result.oversampled_periodic is not None
    expected = _reference_chain(spec, CHAIN_FACTOR)
    assert result.oversampled_periodic.shape == expected.shape
    scale = float(np.max(np.abs(expected)))
    assert scale > 0.0
    relative = float(np.max(np.abs(result.oversampled_periodic - expected))) / scale
    _assert_within(f"chain reconstruction (tilt={tilt_db} dB)", relative, CHAIN_RELATIVE_LIMIT)

    # Internal consistency: the returned base-rate stem is exactly the §15 decimation of
    # the returned oversampled stem — no hidden processing between the two.
    design = design_decimator(CHAIN_FACTOR)
    assert np.array_equal(decimate(result.oversampled_periodic, design), result.periodic)


@pytest.mark.parametrize("oq", (0.3, 0.6, 0.9))
def test_source_domain_open_quotient_recovered_from_the_stem(oq: float) -> None:
    """Undoing the radiation integral recovers an open fraction of exactly OQ per cycle
    (charter §3.8 strict source-domain target)."""
    spec = _make_spec(open_quotient=oq, tilt_db=0.0)
    result = render_source(spec, keep_oversampled=True)
    assert result.oversampled_periodic is not None
    fs_os = float(CHAIN_SAMPLE_RATE_HZ * CHAIN_FACTOR)
    gain = radiation_gain(fs_os) * 10.0 ** (CHAIN_VOICING_GAIN_DB / 20.0)
    flow = np.cumsum(result.oversampled_periodic) / gain

    t_os = np.arange(flow.size, dtype=np.float64) / fs_os
    worst_samples = 0.0
    period_samples = fs_os / CHAIN_F0_HZ
    for event in result.schedule.events[: result.schedule.n_target_cycles]:
        in_cycle = (t_os >= event.start_time_s) & (t_os < event.end_time_s)
        n_cycle = int(np.count_nonzero(in_cycle))
        n_open = int(np.count_nonzero(np.abs(flow[in_cycle]) > 1e-9))
        worst_samples = max(worst_samples, abs(n_open - oq * n_cycle))
    _assert_within(
        f"source-domain OQ recovery (OQ={oq}) [samples/period={period_samples:.0f}]",
        worst_samples,
        OQ_RECOVERY_LIMIT_SAMPLES,
    )


def test_voicing_gain_is_an_exact_digital_gain() -> None:
    """+20 dB of ``voicing_gain_db`` scales the periodic stem by exactly 10 (§9)."""
    base = render_source(_make_spec(voicing_gain_db=-6.0))
    louder = render_source(_make_spec(voicing_gain_db=14.0))
    scale = float(np.max(np.abs(louder.periodic)))
    assert scale > 0.0
    relative = float(np.max(np.abs(base.periodic * 10.0 - louder.periodic))) / scale
    _assert_within("voicing gain +20 dB linearity", relative, GAIN_LINEARITY_LIMIT)


# --- render_source: aspiration contract and stream independence ----------------------------

def test_aspiration_is_exactly_stream_times_gain() -> None:
    """The stem is the ``aspiration`` stream's §10.3 mapping times its dB gain — no
    variance correction, no shaping (§10.4)."""
    seed = 17
    spec = _make_spec(seed=seed)
    result = render_source(spec)
    n_out = result.aspiration.size
    noise = open_stream(seed, "aspiration").unit_variance_noise(n_out)
    expected = noise * 10.0 ** (CHAIN_ASPIRATION_GAIN_DB / 20.0)
    assert np.array_equal(result.aspiration, expected)


def test_aspiration_gain_trajectory_is_interpolated_in_db() -> None:
    """A time-varying gain is interpolated in dB, then converted per sample (§4.2, §9)."""
    trajectory = Trajectory(times_s=(0.0, 0.04), values=(-40.0, -10.0))
    spec = _make_spec(seed=5, aspiration_gain_db=trajectory)
    result = render_source(spec)
    n_out = result.aspiration.size
    t = np.arange(n_out, dtype=np.float64) / CHAIN_SAMPLE_RATE_HZ
    noise = open_stream(5, "aspiration").unit_variance_noise(n_out)
    expected = noise * 10.0 ** (np.interp(t, trajectory.times_s, trajectory.values) / 20.0)
    assert np.array_equal(result.aspiration, expected)


def test_aspiration_is_independent_of_every_other_control() -> None:
    """Bit-identical aspiration across oversample factors and jitter/shimmer toggles;
    duration extension leaves the prefix bit-identical (§10.2, §10.4)."""
    baseline = render_source(_make_spec(seed=8))
    for factor in (8, 16):
        assert (
            render_source(_make_spec(seed=8), oversample_factor=factor).aspiration.tobytes()
            == baseline.aspiration.tobytes()
        )
    perturbed = render_source(_make_spec(seed=8, jitter_pct=1.0, shimmer_pct=3.0))
    assert perturbed.aspiration.tobytes() == baseline.aspiration.tobytes()

    longer = render_source(_make_spec(seed=8, duration_s=2.0 * CHAIN_DURATION_S))
    n_out = baseline.aspiration.size
    assert longer.aspiration[:n_out].tobytes() == baseline.aspiration.tobytes()

    quiet = render_source(_make_spec(seed=8, aspiration_gain_db=-80.0))
    assert quiet.periodic.tobytes() == baseline.periodic.tobytes()


# --- render_source: refusals and diagnostics -----------------------------------------------

def test_nonfinite_sample_is_a_structured_refusal() -> None:
    """An overflowing gain yields ``NONFINITE_SAMPLE``, never a partial render (§14.4)."""
    with np.errstate(over="ignore", invalid="ignore"), pytest.raises(ModelError) as excinfo:
        render_source(_make_spec(voicing_gain_db=6400.0))
    assert excinfo.value.code is ModelErrorCode.NONFINITE_SAMPLE
    assert "stem" in excinfo.value.context


def test_unsupported_oversample_factor_is_a_structured_refusal() -> None:
    """A factor outside the frozen set is refused with the §17 code (§15.1)."""
    with pytest.raises(ModelError) as excinfo:
        render_source(_make_spec(), oversample_factor=5)
    assert excinfo.value.code is ModelErrorCode.UNSUPPORTED_OVERSAMPLE_FACTOR


def test_keep_oversampled_is_purely_diagnostic() -> None:
    """The flag changes no returned base-rate sample and consumes no stream value."""
    without = render_source(_make_spec(seed=2))
    with_flag = render_source(_make_spec(seed=2), keep_oversampled=True)
    assert isinstance(without, SourceResult)
    assert without.oversampled_periodic is None
    assert with_flag.oversampled_periodic is not None
    assert without.periodic.tobytes() == with_flag.periodic.tobytes()
    assert without.aspiration.tobytes() == with_flag.aspiration.tobytes()
