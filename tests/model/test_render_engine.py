"""Gate 3 engine suite: superposition, determinism, cadence identity, headroom.

Covers the model-v1 §2/§3.3/§16.1 requirements for ``klattwerk.model.render``:

- the §2.3 superposition identity, the load-bearing test of the chain's linearity:
  ``cascade(periodic + aspiration) = cascade(periodic) + cascade(aspiration)`` to
  floating-point tolerance, on a static and on a time-varying tract schedule. It fails if
  filter state is reused between stems, if the stems see different coefficient schedules,
  or if any hidden normalization exists in the path;
- the diagnostic stems are purely diagnostic: requesting them leaves the waveform
  bit-identical, and the post-tract stems sum to the returned waveform;
- ADR-006 static bit-identity through the whole engine: for a time-invariant tract the
  block cadence and the per-sample reference produce bit-identical waveforms, including
  when the constant arrives as a redundant multi-knot trajectory (the case that actually
  exercises the time-varying kernels);
- renders are bit-deterministic; output length is ``N_out`` on both stems and waveform;
- ``output_gain_db`` is an exact per-sample digital gain (§9);
- the §16.1 headroom policy: ``error`` is a structured ``HEADROOM_EXCEEDED`` refusal,
  ``warn`` warns and returns unchanged samples, ``allow`` is silent — no policy alters a
  sample;
- structured refusals for a malformed tract (wrong section count, unordered formants,
  out-of-range frequency) and for a nonfinite output (§14.4).

Thresholds print their achieved margin via ``_assert_within`` (visible with ``-s``).
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from klattwerk.model import constants
from klattwerk.model.errors import ModelError, ModelErrorCode
from klattwerk.model.render import RenderResult, render_voice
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


# --- Gate 3 engine thresholds --------------------------------------------------------------

#: §2.3 superposition, max |sum-of-stems - waveform| / max |waveform|. Pure float
#: reassociation across five second-order recursions; a state or schedule defect is O(1).
SUPERPOSITION_RELATIVE_LIMIT = 1e-10
#: §9 output-gain linearity, +20 dB against an exact factor of 10.
GAIN_LINEARITY_LIMIT = 1e-12

# --- fixture geometry ----------------------------------------------------------------------

F0_HZ = 123.4
DURATION_S = 0.0601
SAMPLE_RATE_HZ = 44100
FACTOR = 4

STATIC_FORMANTS_HZ = (500.0, 1500.0, 2500.0, 3500.0, 4500.0)
STATIC_BANDWIDTHS_HZ = (60.0, 90.0, 120.0, 175.0, 250.0)


def _tract(
    formants_hz: tuple[float, ...] = STATIC_FORMANTS_HZ,
    bandwidths_hz: tuple[float, ...] = STATIC_BANDWIDTHS_HZ,
    *,
    f1_trajectory: Trajectory | None = None,
) -> TractSpec:
    """A cascade tract; ``f1_trajectory`` overrides the first formant's frequency."""
    formants = []
    for i, (f_hz, b_hz) in enumerate(zip(formants_hz, bandwidths_hz, strict=True)):
        frequency = (
            f1_trajectory
            if i == 0 and f1_trajectory is not None
            else Trajectory.constant(f_hz)
        )
        formants.append(
            FormantSpec(frequency_hz=frequency, bandwidth_hz=Trajectory.constant(b_hz))
        )
    return TractSpec(topology="cascade", oral_formants=tuple(formants))


def _make_spec(
    *,
    seed: int = 0,
    output_gain_db: float = 0.0,
    headroom_policy: str = "error",
    tract: TractSpec | None = None,
    voicing_gain_db: float = -6.0,
    aspiration_gain_db: float = -24.0,
) -> VoiceSpec:
    """Build a resolved voice specification around the engine controls under test."""
    render = RenderSettings(
        sample_rate_hz=SAMPLE_RATE_HZ,
        duration_s=DURATION_S,
        source_oversample_factor=FACTOR,
        seed=int(seed),
        output_gain_db=Trajectory.constant(output_gain_db),
        headroom_policy=headroom_policy,
    )
    source = SourceSpec(
        f0_hz=Trajectory.constant(F0_HZ),
        open_quotient=Trajectory.constant(0.6),
        tilt_db_at_3khz=Trajectory.constant(6.0),
        voicing_gain_db=Trajectory.constant(voicing_gain_db),
        aspiration_gain_db=Trajectory.constant(aspiration_gain_db),
        jitter=JitterSpec(
            metric="local",
            target_pct=0.0,
            distribution="uniform",
            max_period_deviation_pct=10.0,
        ),
        shimmer=ShimmerSpec(
            metric="local",
            target_pct=0.0,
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
        tract=tract if tract is not None else _tract(),
        analysis_request=None,
    )


def _swept_f1() -> Trajectory:
    """A genuinely time-varying F1: 400 -> 700 Hz across the render."""
    return Trajectory(times_s=(0.0, DURATION_S), values=(400.0, 700.0))


# --- superposition and stems ---------------------------------------------------------------

@pytest.mark.parametrize("time_varying", (False, True), ids=("static", "swept"))
def test_superposition_identity(time_varying: bool) -> None:
    """``cascade(p + a) = cascade(p) + cascade(a)`` on the identical schedule (§2.3)."""
    tract = _tract(f1_trajectory=_swept_f1()) if time_varying else _tract()
    result = render_voice(_make_spec(tract=tract), keep_stems=True)
    assert result.stems is not None
    total = result.stems.periodic_posttract + result.stems.aspiration_posttract
    scale = float(np.max(np.abs(result.waveform)))
    assert scale > 0.0
    relative = float(np.max(np.abs(total - result.waveform))) / scale
    label = "swept" if time_varying else "static"
    _assert_within(f"superposition identity ({label})", relative, SUPERPOSITION_RELATIVE_LIMIT)


def test_stems_are_purely_diagnostic() -> None:
    """Requesting stems changes no waveform sample and no record (§2.3)."""
    without = render_voice(_make_spec(seed=5))
    with_stems = render_voice(_make_spec(seed=5), keep_stems=True)
    assert without.stems is None
    assert with_stems.stems is not None
    assert without.waveform.tobytes() == with_stems.waveform.tobytes()
    assert (
        with_stems.stems.periodic_pretract.tobytes()
        == with_stems.source.periodic.tobytes()
    )
    assert (
        with_stems.stems.aspiration_pretract.tobytes()
        == with_stems.source.aspiration.tobytes()
    )


# --- cadence identity, determinism, geometry -----------------------------------------------

def test_static_tract_is_bit_identical_across_cadences() -> None:
    """Block and per-sample cadences agree bit-exactly on a constant tract (ADR-006).

    Run twice: with true single-knot constants (the static-kernel path) and with a
    redundant two-knot constant F1 trajectory, which forces the time-varying kernels and
    is the case that actually exercises the ADR-006 static bit-identity guarantee.
    """
    block = render_voice(_make_spec(), cascade_mode="block")
    per_sample = render_voice(_make_spec(), cascade_mode="per_sample")
    assert block.waveform.tobytes() == per_sample.waveform.tobytes()
    assert block.cascade_mode == "block"
    assert per_sample.cascade_mode == "per_sample"

    redundant = Trajectory(times_s=(0.0, DURATION_S), values=(500.0, 500.0))
    tract = _tract(f1_trajectory=redundant)
    block_tv = render_voice(_make_spec(tract=tract), cascade_mode="block")
    per_sample_tv = render_voice(_make_spec(tract=tract), cascade_mode="per_sample")
    assert block_tv.waveform.tobytes() == per_sample_tv.waveform.tobytes()
    assert block_tv.waveform.tobytes() == block.waveform.tobytes()


def test_render_is_bit_deterministic_with_expected_geometry() -> None:
    """Same spec, same bits; waveform and stems are exactly ``N_out`` samples (§3.2)."""
    first = render_voice(_make_spec(seed=9))
    again = render_voice(_make_spec(seed=9))
    assert isinstance(first, RenderResult)
    assert first.waveform.tobytes() == again.waveform.tobytes()
    n_out = round(DURATION_S * SAMPLE_RATE_HZ)
    assert first.waveform.shape == (n_out,)
    assert first.source.periodic.shape == (n_out,)
    assert first.source.aspiration.shape == (n_out,)
    assert first.oversample_factor == FACTOR
    assert first.clipped_sample_count == 0


def test_output_gain_is_an_exact_digital_gain() -> None:
    """+20 dB of ``output_gain_db`` scales the waveform by exactly 10 (§9)."""
    base = render_voice(_make_spec(output_gain_db=-30.0))
    louder = render_voice(_make_spec(output_gain_db=-10.0))
    scale = float(np.max(np.abs(louder.waveform)))
    assert scale > 0.0
    relative = float(np.max(np.abs(base.waveform * 10.0 - louder.waveform))) / scale
    _assert_within("output gain +20 dB linearity", relative, GAIN_LINEARITY_LIMIT)


# --- headroom policy (§16.1) ---------------------------------------------------------------

def test_headroom_error_is_a_structured_refusal() -> None:
    """Over full scale under ``error``: HEADROOM_EXCEEDED with count and peak (§16.1)."""
    with pytest.raises(ModelError) as excinfo:
        render_voice(_make_spec(output_gain_db=60.0, headroom_policy="error"))
    assert excinfo.value.code is ModelErrorCode.HEADROOM_EXCEEDED
    assert excinfo.value.context["clipped_sample_count"] > 0
    assert excinfo.value.context["peak"] > 1.0


def test_headroom_warn_and_allow_never_change_samples() -> None:
    """``warn`` warns, ``allow`` is silent; both report the count, neither repairs."""
    with pytest.warns(RuntimeWarning, match="full scale"):
        warned = render_voice(_make_spec(output_gain_db=60.0, headroom_policy="warn"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        allowed = render_voice(_make_spec(output_gain_db=60.0, headroom_policy="allow"))
    assert warned.clipped_sample_count == allowed.clipped_sample_count > 0
    assert warned.waveform.tobytes() == allowed.waveform.tobytes()
    assert float(np.max(np.abs(warned.waveform))) > 1.0

    quiet = render_voice(_make_spec(output_gain_db=-90.0, headroom_policy="warn"))
    assert quiet.clipped_sample_count == 0


# --- structured refusals -------------------------------------------------------------------

def test_wrong_section_count_is_refused() -> None:
    """A tract without exactly five sections violates the frozen topology (§14)."""
    tract = TractSpec(
        topology="cascade",
        oral_formants=tuple(
            FormantSpec(
                frequency_hz=Trajectory.constant(f_hz),
                bandwidth_hz=Trajectory.constant(100.0),
            )
            for f_hz in (500.0, 1500.0, 2500.0)
        ),
    )
    with pytest.raises(ModelError) as excinfo:
        render_voice(_make_spec(tract=tract))
    assert excinfo.value.code is ModelErrorCode.FORMANT_ORDERING_VIOLATION


def test_unordered_formants_are_refused_at_any_resolved_time() -> None:
    """A swept F1 crossing F2 is FORMANT_ORDERING_VIOLATION (§4.4, §14.4)."""
    crossing = Trajectory(times_s=(0.0, DURATION_S), values=(400.0, 1600.0))
    with pytest.raises(ModelError) as excinfo:
        render_voice(_make_spec(tract=_tract(f1_trajectory=crossing)))
    assert excinfo.value.code is ModelErrorCode.FORMANT_ORDERING_VIOLATION


def test_out_of_range_formant_frequency_is_refused() -> None:
    """``F >= fs/2`` is INVALID_RESONATOR_FREQUENCY at validation time (§14.4)."""
    tract = _tract(formants_hz=(500.0, 1500.0, 2500.0, 3500.0, 23000.0))
    with pytest.raises(ModelError) as excinfo:
        render_voice(_make_spec(tract=tract))
    assert excinfo.value.code is ModelErrorCode.INVALID_RESONATOR_FREQUENCY


def test_nonfinite_output_is_a_structured_refusal() -> None:
    """An overflowing source gain is NONFINITE_SAMPLE, never a partial result (§14.4)."""
    with np.errstate(over="ignore", invalid="ignore"), pytest.raises(ModelError) as excinfo:
        render_voice(_make_spec(voicing_gain_db=6400.0))
    assert excinfo.value.code is ModelErrorCode.NONFINITE_SAMPLE


def test_invalid_cascade_mode_is_a_caller_bug() -> None:
    """An unknown cadence name raises TypeError, not a model refusal."""
    with pytest.raises(TypeError):
        render_voice(_make_spec(), cascade_mode="fast")
