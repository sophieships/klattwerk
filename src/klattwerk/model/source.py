"""The source-only renderer: everything up to, but not including, the formant cascade.

Realizes the periodic and aspiration stems of ``specs/model-v1.md`` §2 in the frozen tap
order of §2.2. The periodic path runs at the oversampled rate ``fs_os = M x fs``:

.. code-block:: text

    normalized pulse (per-cycle latched OQ_k, §7)        one value per oversampled sample
      -> per-cycle shimmer gain q_k (§7.3, §12)
      -> radiation g_r (1 - z^-1), applied exactly once (§8.1)
      -> per-sample voicing gain 10^(voicing_gain_db/20) (§9)
      -> spectral tilt, coefficient on the §3.3 block grid (§8.2)
      -> Kaiser FIR decimation to the base rate (§15)

and the aspiration path runs at the base rate from the start (§10.4): the ``aspiration``
named stream, mapped to unit-theoretical-variance noise, times the per-sample aspiration
gain. Generating aspiration at the final rate is deliberate — noise passed through the
decimator would no longer be white or unit-variance, so its gain contract would depend on
``M`` and on the decimator's noise bandwidth. The realized sample variance of a finite
render fluctuates around 1 and is never corrected: no mean removal, no RMS normalization,
no rescaling (§10.3). Nothing in this module normalizes, compresses, or limits (§9).

Resolution order is normative: **jitter before shimmer** (§11.7, §12.5), because jitter
fixes the complete-cycle count ``N`` that shimmer's finite deviate sequence is defined
over. Both resolution records are returned so the manifest can report what was *achieved*
on the realized finite sequence, not what was requested (§11.10, §12.6).

The oversampled periodic signal is generated over exactly the horizon the decimator
needs — the output instants plus the trailing group-delay guard of §15.4, oversampled
indices ``0 ... (N_out - 1) M + G`` — so decimation is exactly the documented convolution
with no trimming decision left to this module. Cycles overlapping the trailing guard are
guard cycles (§11.2): rendered normally, excluded from every perturbation metric.

A nonfinite value anywhere in the rendered signals is a structured refusal
(``NONFINITE_SAMPLE``, §14.4/§17) — never a partial result.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from klattwerk.spec.model import Trajectory, VoiceSpec

from .constants import TIME_VARYING_BLOCK_LEN
from .errors import ModelError, ModelErrorCode
from .perturbation import (
    JitterResolution,
    ShimmerResolution,
    resolve_jitter,
    resolve_shimmer,
)
from .pulse import apply_radiation, apply_tilt, normalized_pulse, tilt_pole
from .resample import decimate, design_decimator, oversampled_rate
from .rng import open_stream
from .schedule import CycleSchedule, PhaseIntegral

__all__ = ["SourceResult", "render_source"]

#: Reserved stream name of model-v1 §10.2 consumed by the aspiration path (§10.4).
#: Nothing else consumes it; one value per base-rate output sample, in order.
_ASPIRATION_STREAM_NAME: str = "aspiration"


@dataclass(frozen=True, slots=True)
class SourceResult:
    """The rendered source stems and the records needed to verify them.

    Attributes
    ----------
    periodic
        The periodic stem at the base rate, post-decimation: exactly
        ``N_out = round(duration_s * fs)`` float64 samples (§3.2), where output sample
        ``n`` corresponds to input time ``n / fs`` with no fractional residue (§15.4).
        The earliest samples carry the decimator's pre-ring in response to the source
        onset — declared startup behaviour, never masked by a fade.
    aspiration
        The aspiration stem at the base rate: unit-theoretical-variance noise from the
        ``aspiration`` named stream times the per-sample aspiration gain (§10.4). Never
        differentiated, never tilted, never variance-corrected. Bit-identical for a
        fixed seed regardless of the oversampling factor and of whether jitter or
        shimmer are enabled (§10.2). Same length as ``periodic``.
    schedule
        The resolved cycle schedule with both per-cycle multiplier sequences attached:
        every event carries its latched ``m_k``, ``OQ_k``, and ``q_k`` (§6). Its
        ``target_periods_s()`` / ``target_amplitudes()`` are the exact sequences the
        strict source-domain jitter and shimmer metrics are defined on.
    jitter
        The §11.10 jitter targeting record. Always populated by :func:`render_source`
        — for a zero target it records ``solved_scale = 0.0`` and an untouched stream
        (§11.7); ``None`` never occurs on this render path (the optional type admits
        diagnostic constructions outside it).
    shimmer
        The §12.6 shimmer targeting record; always populated, as above (§12.4).
    oversampled_periodic
        The pre-decimation periodic signal (post-tilt, at ``fs_os``), retained only
        when ``keep_oversampled=True`` for the §15 aliasing/convergence tests;
        otherwise ``None``. Purely diagnostic: retaining it changes no returned
        base-rate sample.
    """

    periodic: np.ndarray
    aspiration: np.ndarray
    schedule: CycleSchedule
    jitter: JitterResolution | None
    shimmer: ShimmerResolution | None
    oversampled_periodic: np.ndarray | None


def _db_to_gain(trajectory: Trajectory, times_s: np.ndarray) -> np.ndarray:
    """Per-sample linear gain from a dB trajectory (model-v1 §4.2, §9).

    Interpolation happens in the parameter's own physical unit — dB — and only then is
    each sample converted by ``g = 10^(dB / 20)``. Interpolating linearly in amplitude
    instead produces a different, nonconforming render (§4.2).

    Parameters
    ----------
    trajectory
        A gain trajectory in dB (``voicing_gain_db`` or ``aspiration_gain_db``).
    times_s
        Sample instants at the stage's own rate (§3.3: memoryless gains are evaluated
        per sample at every rate they apply at).

    Returns
    -------
    numpy.ndarray
        float64 linear gains, same shape as ``times_s``.
    """
    return 10.0 ** (np.asarray(trajectory.evaluate(times_s), dtype=np.float64) / 20.0)


def _attach_shimmer_gains(schedule: CycleSchedule, gains: np.ndarray) -> CycleSchedule:
    """Attach resolved shimmer multipliers to a schedule's events (§6, §12.5).

    :func:`~klattwerk.model.perturbation.resolve_jitter` returns its schedule with unit
    shimmer gains, because shimmer is resolved afterwards from that schedule's cycle
    count — amplitude moves no cycle boundary. This helper latches ``q_k`` onto each
    event by absolute cycle index without re-walking the schedule, so every event time,
    period, multiplier, and latched ``OQ_k`` is carried over bit-identically.

    Parameters
    ----------
    schedule
        The jitter-resolved schedule (unit shimmer gains).
    gains
        Multipliers ``q_k`` indexed by absolute cycle number; exactly one per scheduled
        cycle (:func:`~klattwerk.model.perturbation.resolve_shimmer` draws one deviate
        per event, targets then guards).

    Returns
    -------
    CycleSchedule
        The same schedule with ``shimmer_gain`` replaced on every event.
    """
    events = tuple(
        replace(event, shimmer_gain=float(gains[event.index])) for event in schedule.events
    )
    return replace(schedule, events=events)


def _sample_pulse_train(
    phase: PhaseIntegral, schedule: CycleSchedule, t_os: np.ndarray
) -> np.ndarray:
    """Sample the shimmered normalized pulse train at the oversampled instants (§5.5).

    For each sample instant ``t_n``, the containing cycle ``k`` (``t_k <= t_n <
    t_{k+1}``) is located on the monotone event sequence, the normalized cycle phase is
    ``phi = (Phi(t_n) - Mc_k) / m_k`` with ``Mc_k = sum_{j<k} m_j`` accumulated in the
    same ascending float64 order :func:`~klattwerk.model.schedule.build_schedule` uses,
    and the sample value is ``q_k * u(phi / OQ_k)`` (§7.3) with the cycle's latched
    quantities (§6). ``Phi`` is evaluated vectorized on the same code path the root
    solver used, so per-sample phase is consistent with the event times to the §5.4
    solver tolerance.

    Boundary conventions: a sample exactly at ``t_k`` belongs to cycle ``k``
    (``phi = 0``, where the pulse is identically zero). A sample landing exactly on the
    final event's end instant — possible only when the last cycle ends exactly on the
    generation horizon — evaluates in that cycle at ``phi ~ 1``, where the pulse is also
    identically zero, the same value the next cycle would assign it; the assignment is
    unobservable in the signal. Cycles containing no sample instant contribute nothing
    here but still counted as cycles and still consumed their stream values (§5.5).

    Parameters
    ----------
    phase
        The phase integral the schedule was built from.
    schedule
        Fully resolved schedule whose events carry ``m_k``, ``OQ_k``, and ``q_k``.
    t_os
        Oversampled sample instants ``n / fs_os``, ascending, within the schedule's
        coverage ``[0, horizon_s]``.

    Returns
    -------
    numpy.ndarray
        float64 pulse-train samples ``q_k * u(phi / OQ_k)``, same length as ``t_os``.
    """
    events = schedule.events
    n_events = len(events)
    start_times_s = np.fromiter(
        (event.start_time_s for event in events), dtype=np.float64, count=n_events
    )
    # Mc_k accumulated exactly as build_schedule accumulates its running target:
    # ascending plain float64 adds (§5.3 fixes accumulation order; a different order is
    # a different rounding).
    accumulated_cycles = np.empty(n_events, dtype=np.float64)
    running = 0.0
    for k, event in enumerate(events):
        accumulated_cycles[k] = running
        running += event.period_multiplier

    phi_abs = np.asarray(phase.accumulated_cycles(t_os), dtype=np.float64)

    # Contiguous sample ranges per cycle: samples with t_k <= t < t_{k+1}. A sample
    # exactly at a cycle start belongs to that cycle (side="left" split points).
    bounds = np.empty(n_events + 1, dtype=np.int64)
    bounds[0] = 0
    bounds[1:-1] = np.searchsorted(t_os, start_times_s[1:], side="left")
    bounds[-1] = t_os.size

    out = np.empty(t_os.size, dtype=np.float64)
    for k, event in enumerate(events):
        lo = int(bounds[k])
        hi = int(bounds[k + 1])
        if lo == hi:
            continue  # cycle with no sample instant inside it (§5.5)
        cycle_phase = (phi_abs[lo:hi] - accumulated_cycles[k]) / event.period_multiplier
        out[lo:hi] = event.shimmer_gain * normalized_pulse(cycle_phase, event.open_quotient)
    return out


def _apply_block_tilt(
    x: np.ndarray,
    tilt_db_at_3khz: Trajectory,
    sample_rate_hz: int,
    factor: int,
    fs_os: float,
) -> np.ndarray:
    """Apply the source tilt filter with its coefficient on the §3.3 block grid.

    One block grid governs the whole render, defined in base-rate time: block ``j``
    spans ``[8j/fs, 8(j+1)/fs)`` and its coefficient is evaluated at the block's
    MIDPOINT sample, index ``8j + 4`` — never the leading edge, whose half-block lag
    dominates the block path's error (§3.3). The tilt filter runs at ``fs_os``, so
    block ``j`` covers oversampled indices ``[8jM, 8(j+1)M)`` and holds the pole solved
    from the tilt trajectory value at ``t = (8j + 4)/fs`` (§4.2: interpolate in dB,
    convert to the pole afterwards; §8.2: the closed form, never a bisection).

    Filter state is carried continuously across every block boundary and coefficient
    update (§4.3, §8.2). Consecutive blocks with bit-equal poles are merged into a
    single :func:`~klattwerk.model.pulse.apply_tilt` call — bit-identical to per-block
    calls by that kernel's chunking contract — so a constant tilt trajectory costs one
    call and time-invariant parameters agree bit-exactly with a per-sample evaluation
    cadence (§3.3).

    Parameters
    ----------
    x
        Oversampled signal (post voicing gain), one-dimensional float64.
    tilt_db_at_3khz
        Tilt trajectory in dB at 3 kHz.
    sample_rate_hz
        Base rate ``fs`` defining the block grid.
    factor
        Oversampling factor ``M``.
    fs_os
        Oversampled rate the filter runs at.

    Returns
    -------
    numpy.ndarray
        The tilted signal, same length as ``x``.
    """
    block_len_os = TIME_VARYING_BLOCK_LEN * factor
    n_blocks = (x.size + block_len_os - 1) // block_len_os
    midpoint_offset = TIME_VARYING_BLOCK_LEN // 2  # midpoint sample index 8j + 4 (§3.3)
    midpoint_times_s = (
        np.arange(n_blocks, dtype=np.float64) * TIME_VARYING_BLOCK_LEN + midpoint_offset
    ) / float(sample_rate_hz)
    tilt_values_db = np.asarray(tilt_db_at_3khz.evaluate(midpoint_times_s), dtype=np.float64)

    # tilt_pole is a pure function of (T, fs_os): solving once per distinct trajectory
    # value is bit-identical to solving once per block, just cheaper.
    unique_values, inverse = np.unique(tilt_values_db, return_inverse=True)
    unique_poles = np.asarray(
        [tilt_pole(float(value), fs_os) for value in unique_values], dtype=np.float64
    )
    poles = unique_poles[inverse]

    y = np.empty_like(x)
    state = 0.0
    block = 0
    while block < n_blocks:
        run_end = block + 1
        while run_end < n_blocks and poles[run_end] == poles[block]:
            run_end += 1
        start = block * block_len_os
        stop = min(run_end * block_len_os, x.size)
        y[start:stop], state = apply_tilt(x[start:stop], float(poles[block]), zi=state)
        block = run_end
    return y


def _require_finite(stem: str, samples: np.ndarray) -> None:
    """Refuse the render if any sample is NaN or infinite (model-v1 §14.4, §17)."""
    finite = np.isfinite(samples)
    if bool(finite.all()):
        return
    first_bad = int(np.argmax(~finite))
    raise ModelError(
        ModelErrorCode.NONFINITE_SAMPLE,
        "nonfinite sample detected in the render path; the renderer fails rather than"
        " emitting a partial or corrupted signal (model-v1 §14.4)",
        {
            "stem": stem,
            "first_bad_index": first_bad,
            "value": float(samples[first_bad]),
            "n_nonfinite": int(samples.size - int(finite.sum())),
        },
    )


def render_source(
    spec: VoiceSpec,
    *,
    oversample_factor: int | None = None,
    keep_oversampled: bool = False,
) -> SourceResult:
    """Render the periodic and aspiration source stems of a validated voice spec.

    Follows the frozen tap order of model-v1 §2.2 exactly — pulse, shimmer, radiation
    (exactly once), voicing gain, tilt, decimate — with jitter resolved before shimmer
    (§11.7, §12.5). The oversampled periodic signal covers oversampled indices
    ``0 ... (N_out - 1) M + G`` (§15.4: the output instants plus the trailing
    group-delay guard), so :func:`~klattwerk.model.resample.decimate` yields exactly
    ``N_out`` base-rate samples with no ad-hoc trimming. Aspiration is generated at the
    base rate on purpose (§10.4), making its unit-variance-times-dB-gain contract
    independent of the oversampling machinery; its realized sample variance is never
    corrected (§10.3).

    Parameters
    ----------
    spec
        A fully validated ``klattwerk.voice/v1`` specification.
    oversample_factor
        Override for ``spec.render.source_oversample_factor``, used by the §15.5
        convergence comparison to render one voice at several factors. ``None`` (the
        default) uses the spec's factor. Must be one of the frozen factors {4, 8, 16};
        release-conformance policy for the development factor (§15.1) is enforced by
        the artifact layer, not here.
    keep_oversampled
        When ``True``, retain the pre-decimation (post-tilt) periodic signal in the
        result for the aliasing tests. Diagnostic only: it changes no returned
        base-rate sample and consumes no additional stream value.

    Returns
    -------
    SourceResult
        Base-rate stems, the fully latched cycle schedule, and both perturbation
        resolution records (always populated — they record what was achieved on the
        realized finite sequence, §11.10/§12.6).

    Raises
    ------
    ModelError
        ``UNSUPPORTED_SAMPLE_RATE`` / ``UNSUPPORTED_OVERSAMPLE_FACTOR`` for a rate or
        factor outside the frozen sets; ``DECIMATOR_COEFFICIENT_MISMATCH`` if the
        pinned decimator artifact fails verification (§15.3);
        ``NONFINITE_SAMPLE`` if any rendered sample is NaN or infinite (§14.4);
        ``NONPOSITIVE_INSTANTANEOUS_FREQUENCY``, ``CYCLE_SOLVE_NONCONVERGENT``, and
        ``NONPOSITIVE_PERIOD_MULTIPLIER`` propagated from scheduling (§5, §11.5);
        ``JITTER_TARGET_INFEASIBLE`` / ``JITTER_CYCLE_COUNT_UNSTABLE`` /
        ``JITTER_INSUFFICIENT_CYCLES`` and ``SHIMMER_TARGET_INFEASIBLE`` /
        ``SHIMMER_INSUFFICIENT_CYCLES`` / ``SHIMMER_METRIC_NONMONOTONE`` propagated
        from perturbation targeting (§11, §12) — a structured refusal, never a
        silently reduced target.
    """
    fs = int(spec.render.sample_rate_hz)
    factor = (
        spec.render.source_oversample_factor if oversample_factor is None else oversample_factor
    )
    fs_os = oversampled_rate(fs, factor)
    design = design_decimator(factor)

    # §3.2: N_out = round(duration_s * fs), half to even. The realization region and
    # every region-dependent quantity use duration_s exactly, never N_out / fs.
    duration_s = float(spec.render.duration_s)
    n_out = round(duration_s * float(fs))
    # §15.4: generate oversampled indices 0 ... (N_out - 1) M + G. The scheduling
    # horizon is the last generated instant; cycles overlapping the trailing guard are
    # guard cycles (§11.2).
    last_oversampled_index = (n_out - 1) * factor + design.group_delay_samples
    n_oversampled = last_oversampled_index + 1
    horizon_s = last_oversampled_index / float(fs_os)

    # Resolution order (§11.7, §12.5): jitter first — it fixes the cycle count shimmer's
    # finite sequence is defined over — then shimmer on the fixed schedule.
    phase = PhaseIntegral(spec.source.f0_hz, spec.source.flutter.amount_pct)
    schedule, jitter_resolution = resolve_jitter(phase, spec, horizon_s=horizon_s)
    shimmer_resolution = resolve_shimmer(schedule, spec)
    schedule = _attach_shimmer_gains(schedule, shimmer_resolution.gains)

    # Periodic path, at fs_os, in the frozen §2.2 tap order.
    t_os = np.arange(n_oversampled, dtype=np.float64) / float(fs_os)
    pulse_train = _sample_pulse_train(phase, schedule, t_os)
    radiated, _ = apply_radiation(pulse_train, float(fs_os))
    voiced = radiated * _db_to_gain(spec.source.voicing_gain_db, t_os)
    oversampled_periodic = _apply_block_tilt(
        voiced, spec.source.tilt_db_at_3khz, fs, factor, float(fs_os)
    )
    # §15.4 is the trim: with exactly (N_out - 1) M + G + 1 input samples the
    # convolution defines exactly N_out outputs, so no length decision exists here.
    periodic = decimate(oversampled_periodic, design)

    # Aspiration path, at the base rate from the start (§10.4): output sample j uses
    # the (j+1)-th stream value, times g_asp(t_j). Never differentiated (§2.2), never
    # tilted (§8.2), never variance-corrected (§10.3).
    t_base = np.arange(n_out, dtype=np.float64) / float(fs)
    noise = open_stream(spec.render.seed, _ASPIRATION_STREAM_NAME).unit_variance_noise(n_out)
    aspiration = noise * _db_to_gain(spec.source.aspiration_gain_db, t_base)

    # §14.4/§17: scan the whole render path, oversampled stage included, regardless of
    # keep_oversampled — the flag must not change behaviour in any way.
    _require_finite("oversampled_periodic", oversampled_periodic)
    _require_finite("periodic", periodic)
    _require_finite("aspiration", aspiration)

    return SourceResult(
        periodic=periodic,
        aspiration=aspiration,
        schedule=schedule,
        jitter=jitter_resolution,
        shimmer=shimmer_resolution,
        oversampled_periodic=oversampled_periodic if keep_oversampled else None,
    )
