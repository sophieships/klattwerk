"""The end-to-end conformance renderer: source stems through cascade to waveform.

Realizes the full ``cascade-klatt-v1`` chain of model-v1 §2.1 downstream of the source:

.. code-block:: text

    render_source()  ->  periodic stem + aspiration stem     (base rate, §2.2)
                              |
                          mix (+)                            (§2.1)
                              |
                     five-section cascade, ascending order   (§14, block cadence §3.3)
                              |
                     output gain 10^(output_gain_db/20)      (§9, per sample)
                              |
                     headroom policy                         (§16.1)

Everything from the mix point onward is linear, so the §2.3 superposition identity
``cascade(periodic + aspiration) = cascade(periodic) + cascade(aspiration)`` holds to
floating-point tolerance; the diagnostic four-stem mode renders both addends through the
identical coefficient schedule with independent zero initial state so that identity is
testable, and applies the same per-sample output gain so the two post-tract stems sum to
the returned waveform. Stems are diagnostic only: requesting them changes no waveform
sample and consumes no stream value.

The cascade coefficient cadence is the §3.3 midpoint block grid by default; the per-sample
scalar reference path is selectable and MUST agree bit-exactly for time-invariant tract
parameters (ADR-006 static bit-identity — for fully constant trajectories both cadences
resolve to the same static kernel call here). Memoryless gains are evaluated per sample.

The headroom policy (§16.1) never changes a sample value: ``error`` raises a structured
``HEADROOM_EXCEEDED`` refusal, ``warn`` emits a Python warning, ``allow`` is silent; all
three record the clipped-sample count. A nonfinite sample anywhere is ``NONFINITE_SAMPLE``
— never a partial result (§14.4).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from klattwerk.spec.model import TractSpec, Trajectory, VoiceSpec

from .constants import N_ORAL_FORMANTS
from .errors import ModelError, ModelErrorCode
from .resonator import cascade
from .source import SourceResult, render_source

__all__ = ["RenderResult", "RenderStems", "render_voice"]

#: Headroom policies of model-v1 §16.1; none of them changes a sample value.
_HEADROOM_POLICIES: tuple[str, ...] = ("error", "warn", "allow")


@dataclass(frozen=True, slots=True)
class RenderStems:
    """The four diagnostic stems of model-v1 §2.3, base rate, waveform-length.

    Attributes
    ----------
    periodic_pretract
        The periodic stem at the mix point (post-decimation, pre-cascade).
    aspiration_pretract
        The aspiration stem at the mix point.
    periodic_posttract
        The periodic stem through the identical cascade schedule from independent zero
        initial state, then the same per-sample output gain.
    aspiration_posttract
        Likewise for the aspiration stem. ``periodic_posttract + aspiration_posttract``
        equals the returned waveform to floating-point tolerance — the §2.3
        superposition identity; an exact-equality claim would be false because the
        cascade recursion sums its inputs sample by sample in a different order.
    """

    periodic_pretract: np.ndarray
    aspiration_pretract: np.ndarray
    periodic_posttract: np.ndarray
    aspiration_posttract: np.ndarray


@dataclass(frozen=True, slots=True)
class RenderResult:
    """A completed conformance render and the records needed to verify and report it.

    Attributes
    ----------
    waveform
        The rendered signal at the base rate, post output gain: exactly
        ``N_out = round(duration_s * fs)`` float64 samples, unnormalized (§16.1: nothing
        in the model normalizes, compresses, limits, dithers, or fades).
    source
        The full source-stage result: base-rate stems, resolved cycle schedule, and both
        perturbation resolution records (§11.10, §12.6) — manifest inputs, not
        recomputable from the waveform.
    stems
        The §2.3 diagnostic stems when requested, else ``None``.
    clipped_sample_count
        Count of samples with ``|sample| > 1.0`` after output gain. Always 0 when the
        policy is ``error`` (a nonzero count raised instead); recorded, never repaired,
        under ``warn`` and ``allow`` (§16.3).
    cascade_mode
        Which cascade cadence produced the waveform: ``"block"`` (§3.3 midpoint grid,
        the default that defines golden hashes) or ``"per_sample"`` (the permanent
        scalar reference), recorded for the manifest (§16.3).
    oversample_factor
        The source oversampling factor actually used (§15.1).
    """

    waveform: np.ndarray
    source: SourceResult
    stems: RenderStems | None
    clipped_sample_count: int
    cascade_mode: str
    oversample_factor: int


def _tract_schedules(
    tract: TractSpec, times_s: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve the cascade parameter schedules for the §3.3 cadence.

    Fully constant tracts resolve to static ``(5,)`` patterns so the cascade takes its
    single-call static kernel — bit-identical between cadences by construction, and the
    §3.3 note that a block cadence must not cost anything when nothing varies. Any
    time-varying trajectory resolves both arrays per sample to ``(n, 5)``; the cascade
    then evaluates coefficients on its own midpoint block grid (or per sample on the
    reference path).

    Parameters
    ----------
    tract
        The validated tract specification (five oral formants, cascade topology).
    times_s
        Base-rate sample instants ``n / fs``.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        ``(formants_hz, bandwidths_hz)``, each ``(5,)`` or ``(len(times_s), 5)``.
    """
    trajectories: list[tuple[Trajectory, Trajectory]] = [
        (formant.frequency_hz, formant.bandwidth_hz) for formant in tract.oral_formants
    ]
    static = all(
        len(freq.times_s) == 1 and len(band.times_s) == 1 for freq, band in trajectories
    )
    if static:
        formants = np.asarray([freq.values[0] for freq, _ in trajectories], dtype=np.float64)
        bandwidths = np.asarray([band.values[0] for _, band in trajectories], dtype=np.float64)
        return formants, bandwidths
    formants = np.column_stack([freq.evaluate(times_s) for freq, _ in trajectories])
    bandwidths = np.column_stack([band.evaluate(times_s) for _, band in trajectories])
    return formants, bandwidths


def _require_finite(stage: str, samples: np.ndarray) -> None:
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
            "stage": stage,
            "first_bad_index": first_bad,
            "value": float(samples[first_bad]),
        },
    )


def _apply_headroom_policy(policy: str, waveform: np.ndarray) -> int:
    """Run the §16.1 headroom policy; returns the clipped-sample count, changes nothing.

    ``error`` raises ``HEADROOM_EXCEEDED`` on the first over-full-scale sample; ``warn``
    emits a ``RuntimeWarning`` carrying the count and peak; ``allow`` is silent. No
    policy alters a sample value — the count is a report, not a repair.
    """
    if policy not in _HEADROOM_POLICIES:
        raise TypeError(
            f"headroom_policy must be one of {_HEADROOM_POLICIES}; got {policy!r}"
            " (the schema layer validates documents before the model runs)"
        )
    clipped = int(np.count_nonzero(np.abs(waveform) > 1.0))
    if clipped == 0:
        return 0
    peak = float(np.max(np.abs(waveform)))
    if policy == "error":
        raise ModelError(
            ModelErrorCode.HEADROOM_EXCEEDED,
            "waveform exceeds full scale under headroom_policy 'error'; the model never"
            " normalizes or limits — reduce output_gain_db (model-v1 §16.1)",
            {
                "clipped_sample_count": clipped,
                "peak": peak,
                "first_clipped_index": int(np.argmax(np.abs(waveform) > 1.0)),
            },
        )
    if policy == "warn":
        warnings.warn(
            f"waveform exceeds full scale: {clipped} samples, peak {peak:.6g}; samples"
            " are exported unchanged (headroom_policy 'warn', model-v1 §16.1)",
            RuntimeWarning,
            stacklevel=3,
        )
    return clipped


def render_voice(
    spec: VoiceSpec,
    *,
    oversample_factor: int | None = None,
    cascade_mode: str = "block",
    keep_stems: bool = False,
) -> RenderResult:
    """Render a validated voice specification end to end (model-v1 §2.1).

    Source stems from :func:`~klattwerk.model.source.render_source` are mixed at the
    base rate, passed through the frozen five-section ascending cascade with the §3.3
    coefficient cadence, scaled by the per-sample output gain, checked finite, and run
    through the headroom policy. No normalization, compression, limiting, dither, or
    fade exists anywhere in the path (§16.1).

    Parameters
    ----------
    spec
        A fully validated ``klattwerk.voice/v1`` specification.
    oversample_factor
        Override for ``spec.render.source_oversample_factor`` (convergence studies,
        §15.5); ``None`` uses the spec's factor. Release-conformance policy for the
        development factor is enforced by the artifact layer, not here (§15.1).
    cascade_mode
        ``"block"`` (default; §3.3 midpoint grid, defines golden hashes) or
        ``"per_sample"`` (the permanent scalar reference). Recorded in the result.
        For a fully constant tract both cadences take the identical static kernel.
    keep_stems
        When ``True``, additionally render the §2.3 diagnostic stems. Purely
        diagnostic: the returned waveform is bit-identical either way and no additional
        stream value is consumed.

    Returns
    -------
    RenderResult
        Waveform, source records, optional stems, and the headroom count.

    Raises
    ------
    ModelError
        Everything :func:`~klattwerk.model.source.render_source` raises; the §14.4
        section-validity codes (``INVALID_RESONATOR_FREQUENCY``,
        ``INVALID_RESONATOR_BANDWIDTH``, ``FORMANT_ORDERING_VIOLATION``,
        ``NONFINITE_COEFFICIENT``, ``UNSTABLE_FILTER``) from cascade validation;
        ``NONFINITE_SAMPLE`` anywhere in the path; ``HEADROOM_EXCEEDED`` under the
        ``error`` policy (§16.1).
    """
    if cascade_mode not in ("block", "per_sample"):
        raise TypeError(f"cascade_mode must be 'block' or 'per_sample'; got {cascade_mode!r}")
    if len(spec.tract.oral_formants) != N_ORAL_FORMANTS:
        raise ModelError(
            ModelErrorCode.FORMANT_ORDERING_VIOLATION,
            "cascade-klatt-v1 defines exactly five oral formant sections (model-v1 §14)",
            {"formant_sections": len(spec.tract.oral_formants)},
        )

    source = render_source(spec, oversample_factor=oversample_factor)
    factor = (
        spec.render.source_oversample_factor if oversample_factor is None else oversample_factor
    )
    fs = float(spec.render.sample_rate_hz)
    n_out = source.periodic.size
    times_s = np.arange(n_out, dtype=np.float64) / fs

    formants_hz, bandwidths_hz = _tract_schedules(spec.tract, times_s)
    output_gain = 10.0 ** (
        np.asarray(spec.render.output_gain_db.evaluate(times_s), dtype=np.float64) / 20.0
    )

    mixed = source.periodic + source.aspiration
    waveform = cascade(mixed, formants_hz, bandwidths_hz, fs, mode=cascade_mode) * output_gain
    _require_finite("output", waveform)
    clipped = _apply_headroom_policy(spec.render.headroom_policy, waveform)

    stems: RenderStems | None = None
    if keep_stems:
        stems = RenderStems(
            periodic_pretract=source.periodic.copy(),
            aspiration_pretract=source.aspiration.copy(),
            periodic_posttract=(
                cascade(source.periodic, formants_hz, bandwidths_hz, fs, mode=cascade_mode)
                * output_gain
            ),
            aspiration_posttract=(
                cascade(source.aspiration, formants_hz, bandwidths_hz, fs, mode=cascade_mode)
                * output_gain
            ),
        )

    return RenderResult(
        waveform=waveform,
        source=source,
        stems=stems,
        clipped_sample_count=clipped,
        cascade_mode=cascade_mode,
        oversample_factor=int(factor),
    )
