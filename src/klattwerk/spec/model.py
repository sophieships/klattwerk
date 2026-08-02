"""Frozen dataclasses for a validated ``klattwerk.voice/v1`` specification.

Instances are produced by :func:`klattwerk.spec.loader.load_voice_spec` from documents
that have already passed schema and semantic validation; every field is fully resolved
(defaults filled, scalars promoted to trajectories). The classes still validate their own
invariants defensively, and any refusal is a :class:`~klattwerk.spec.errors.SpecError`
with a stable code — never a bare exception.

Units are carried in field names (``_hz``, ``_db``, ``_s``, ``_pct``) or stated in the
docstring where a suffix would be misleading (``open_quotient`` is a dimensionless
fraction of a cycle).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from klattwerk.spec.errors import SpecError, SpecErrorCode

#: The only interpolation mode defined for klattwerk.voice/v1 (model-v1 §4.1 rule 6).
LINEAR = "linear"


@dataclass(frozen=True, slots=True)
class Trajectory:
    """An ordered set of ``(time_s, value)`` knots with frozen boundary semantics.

    Semantics (model-v1 §4.1): before the first knot the first value is held; after the
    last knot the last value is held; between knots interpolation is linear in the
    parameter's own physical unit. Knot times must be finite, unique, and strictly
    increasing; a constant is a single knot at ``t = 0``.

    Attributes
    ----------
    times_s
        Knot times in seconds from render start. Strictly increasing.
    values
        Knot values in the owning parameter's physical unit; same length as ``times_s``.
    interpolation
        Interpolation mode. Only ``"linear"`` exists in ``cascade-klatt-v1``.
    """

    times_s: tuple[float, ...]
    values: tuple[float, ...]
    interpolation: str = LINEAR

    def __post_init__(self) -> None:
        if self.interpolation != LINEAR:
            raise SpecError(
                SpecErrorCode.UNSUPPORTED_INTERPOLATION_MODE,
                "/interpolation",
                f"interpolation mode {self.interpolation!r} is not defined in"
                f" cascade-klatt-v1; only {LINEAR!r} exists",
                self.interpolation,
            )
        if len(self.times_s) == 0:
            raise SpecError(
                SpecErrorCode.EMPTY_TRAJECTORY,
                "/points",
                "a trajectory requires at least one knot",
                [],
            )
        if len(self.times_s) != len(self.values):
            raise SpecError(
                SpecErrorCode.MALFORMED_DOCUMENT,
                "/points",
                f"{len(self.times_s)} knot times but {len(self.values)} values",
                None,
            )
        for i, (t, v) in enumerate(zip(self.times_s, self.values, strict=True)):
            if not math.isfinite(t):
                raise SpecError(
                    SpecErrorCode.NONFINITE_VALUE,
                    f"/points/{i}/0",
                    "knot time must be finite",
                    t,
                )
            if not math.isfinite(v):
                raise SpecError(
                    SpecErrorCode.NONFINITE_VALUE,
                    f"/points/{i}/1",
                    "knot value must be finite",
                    v,
                )
        for i in range(1, len(self.times_s)):
            if not self.times_s[i] > self.times_s[i - 1]:
                raise SpecError(
                    SpecErrorCode.TRAJECTORY_TIMES_NOT_INCREASING,
                    f"/points/{i}/0",
                    f"knot times must be strictly increasing; got"
                    f" {self.times_s[i - 1]!r} followed by {self.times_s[i]!r}",
                    self.times_s[i],
                )

    @classmethod
    def constant(cls, value: float) -> Trajectory:
        """Build the constant trajectory: a single knot at ``t = 0``.

        Parameters
        ----------
        value
            Constant value in the owning parameter's physical unit.

        Returns
        -------
        Trajectory
            Trajectory holding ``value`` for all time.
        """
        return cls(times_s=(0.0,), values=(float(value),))

    @classmethod
    def from_document(cls, obj: float | Mapping[str, Any]) -> Trajectory:
        """Build from a document value: a bare scalar or an explicit trajectory object.

        Parameters
        ----------
        obj
            Either a number (constant) or a mapping with ``points`` and an optional
            ``interpolation`` key, as accepted by the voice schema.

        Returns
        -------
        Trajectory
            The equivalent trajectory. A scalar and a single knot at ``t = 0`` are
            semantically identical and produce equal instances.
        """
        if isinstance(obj, Mapping):
            points = obj["points"]
            return cls(
                times_s=tuple(float(p[0]) for p in points),
                values=tuple(float(p[1]) for p in points),
                interpolation=str(obj.get("interpolation", LINEAR)),
            )
        return cls.constant(float(obj))

    def to_document(self) -> dict[str, Any]:
        """Serialize to the explicit (resolved) document form.

        Returns
        -------
        dict
            ``{"interpolation": ..., "points": [[time_s, value], ...]}``.
        """
        return {
            "interpolation": self.interpolation,
            "points": [[t, v] for t, v in zip(self.times_s, self.values, strict=True)],
        }

    def evaluate(self, times: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Evaluate the trajectory at the given times.

        Implements the model-v1 §4.1 boundary semantics exactly: the first value is held
        before the first knot, the last value is held after the last knot, evaluation
        exactly on a knot returns that knot's value, and interpolation between knots is
        linear in the parameter's physical unit. A single-knot trajectory is constant
        everywhere.

        Parameters
        ----------
        times
            Evaluation instants in seconds from render start; scalar or array-like.

        Returns
        -------
        numpy.ndarray
            float64 values with the broadcast shape of ``times`` (0-d for scalar input).
        """
        t = np.asarray(times, dtype=np.float64)
        return np.asarray(np.interp(t, self.times_s, self.values))


@dataclass(frozen=True, slots=True)
class RenderSettings:
    """Render session parameters.

    Attributes
    ----------
    sample_rate_hz
        Output sample rate in Hz; 44100 or 48000.
    duration_s
        Logical render duration in seconds (0.05–60). The perturbation realization
        region is ``[0, duration_s]`` exactly.
    source_oversample_factor
        Periodic-path oversampling factor (dimensionless); 4, 8, or 16.
    seed
        User seed, an unsigned 64-bit integer; named PRNG streams derive from it.
    output_gain_db
        Unitless digital output gain trajectory in dB, applied after the cascade.
    headroom_policy
        ``"error"``, ``"warn"``, or ``"allow"`` when a sample exceeds full scale.
    """

    sample_rate_hz: int
    duration_s: float
    source_oversample_factor: int
    seed: int
    output_gain_db: Trajectory
    headroom_policy: str


@dataclass(frozen=True, slots=True)
class JitterSpec:
    """Local jitter control (model-v1 §11).

    Attributes
    ----------
    metric
        Metric identifier; only ``"local"`` (Praat local jitter) exists.
    target_pct
        Requested local jitter in percent (0–5); 0 disables the control.
    distribution
        Deviate distribution; only ``"uniform"`` exists.
    max_period_deviation_pct
        Maximum ``|m_k − 1|`` over target cycles, in percent of the baseline period.
    """

    metric: str
    target_pct: float
    distribution: str
    max_period_deviation_pct: float


@dataclass(frozen=True, slots=True)
class ShimmerSpec:
    """Local shimmer control (model-v1 §12).

    Attributes
    ----------
    metric
        Metric identifier; only ``"local"`` (Praat local shimmer) exists.
    target_pct
        Requested local shimmer in percent (0–20); 0 disables the control.
    distribution
        Multiplier distribution; only ``"log_uniform"`` exists.
    max_amplitude_deviation_pct
        Maximum ``|q_k − 1|`` over target cycles, in percent of the mean amplitude.
    """

    metric: str
    target_pct: float
    distribution: str
    max_amplitude_deviation_pct: float


@dataclass(frozen=True, slots=True)
class FlutterSpec:
    """Klatt three-sine flutter control (model-v1 §13).

    Attributes
    ----------
    model
        Flutter model identifier; only ``"klatt_1990_three_sine"`` exists.
    amount_pct
        Flutter amount ``FL`` in percent (0–100), the historical control form.
    """

    model: str
    amount_pct: float


@dataclass(frozen=True, slots=True)
class FormantSpec:
    """One cascade formant section.

    Attributes
    ----------
    frequency_hz
        Resonator pole frequency trajectory in Hz. The pole parameter is the target;
        a spectral peak of the full cascade is not required to sit exactly on it.
    bandwidth_hz
        Resonator pole bandwidth trajectory in Hz (10–1500).
    """

    frequency_hz: Trajectory
    bandwidth_hz: Trajectory


@dataclass(frozen=True, slots=True)
class SourceSpec:
    """Glottal source, noise, and perturbation controls.

    Attributes
    ----------
    f0_hz
        Baseline fundamental-frequency trajectory in Hz (50–500), before jitter and
        flutter are resolved.
    open_quotient
        Open-quotient trajectory, a dimensionless fraction of each cycle (0.20–0.90),
        latched once per cycle at the cycle-start instant.
    tilt_db_at_3khz
        Source-tilt trajectory: additional attenuation in dB at 3 kHz relative to DC
        (0–40); 0 bypasses the tilt filter exactly.
    voicing_gain_db
        Unitless digital voicing gain trajectory in dB (−120 to +24).
    aspiration_gain_db
        Unitless digital gain trajectory in dB (−120 to +24) applied to the
        unit-theoretical-variance noise source. A source gain, not a target HNR.
    jitter
        Local jitter control.
    shimmer
        Local shimmer control.
    flutter
        Deterministic three-sine flutter control.
    """

    f0_hz: Trajectory
    open_quotient: Trajectory
    tilt_db_at_3khz: Trajectory
    voicing_gain_db: Trajectory
    aspiration_gain_db: Trajectory
    jitter: JitterSpec
    shimmer: ShimmerSpec
    flutter: FlutterSpec


@dataclass(frozen=True, slots=True)
class TractSpec:
    """Vocal-tract filter: five cascade formant sections in ascending order.

    Attributes
    ----------
    topology
        Filter topology; only ``"cascade"`` exists in ``cascade-klatt-v1``.
    oral_formants
        Exactly five formant sections; ``F1 < F2 < F3 < F4 < F5`` holds strictly at
        every resolved time in the render.
    """

    topology: str
    oral_formants: tuple[FormantSpec, ...]


@dataclass(frozen=True, slots=True)
class AnalysisRequest:
    """Optional analysis hints; never target values.

    Attributes
    ----------
    profile
        Validation/analysis profile identifier, e.g. ``"mvp-voice-safe-v1"``.
    expected_voice_range
        Generic search-range label, e.g. ``"general_50_500_hz"``.
    """

    profile: str | None = None
    expected_voice_range: str | None = None


@dataclass(frozen=True, slots=True)
class VoiceSpec:
    """A fully validated, fully resolved voice specification.

    Attributes
    ----------
    schema_version
        Serialization contract identifier; always ``"klattwerk.voice/v1"``.
    model_version
        DSP semantics identifier; always ``"cascade-klatt-v1"``.
    render
        Render session parameters.
    source
        Glottal source, noise, and perturbation controls.
    tract
        Vocal-tract filter definition.
    analysis_request
        Optional analysis hints, or ``None`` when absent.
    """

    schema_version: str
    model_version: str
    render: RenderSettings
    source: SourceSpec
    tract: TractSpec
    analysis_request: AnalysisRequest | None = field(default=None)

    def to_document(self) -> dict[str, Any]:
        """Serialize back to the fully resolved document form.

        The result is a valid ``klattwerk.voice/v1`` document with every default filled
        and every trajectory explicit; feeding it to the canonicalizer yields the same
        canonical text (and hash) as the original source document.

        Returns
        -------
        dict
            Plain-JSON-types document.
        """
        doc: dict[str, Any] = {
            "schema_version": self.schema_version,
            "model_version": self.model_version,
            "render": {
                "sample_rate_hz": self.render.sample_rate_hz,
                "duration_s": self.render.duration_s,
                "source_oversample_factor": self.render.source_oversample_factor,
                "seed": self.render.seed,
                "output_gain_db": self.render.output_gain_db.to_document(),
                "headroom_policy": self.render.headroom_policy,
            },
            "source": {
                "f0_hz": self.source.f0_hz.to_document(),
                "open_quotient": self.source.open_quotient.to_document(),
                "tilt_db_at_3khz": self.source.tilt_db_at_3khz.to_document(),
                "voicing_gain_db": self.source.voicing_gain_db.to_document(),
                "aspiration_gain_db": self.source.aspiration_gain_db.to_document(),
                "jitter": {
                    "metric": self.source.jitter.metric,
                    "target_pct": self.source.jitter.target_pct,
                    "distribution": self.source.jitter.distribution,
                    "max_period_deviation_pct": self.source.jitter.max_period_deviation_pct,
                },
                "shimmer": {
                    "metric": self.source.shimmer.metric,
                    "target_pct": self.source.shimmer.target_pct,
                    "distribution": self.source.shimmer.distribution,
                    "max_amplitude_deviation_pct": (
                        self.source.shimmer.max_amplitude_deviation_pct
                    ),
                },
                "flutter": {
                    "model": self.source.flutter.model,
                    "amount_pct": self.source.flutter.amount_pct,
                },
            },
            "tract": {
                "topology": self.tract.topology,
                "oral_formants": [
                    {
                        "frequency_hz": f.frequency_hz.to_document(),
                        "bandwidth_hz": f.bandwidth_hz.to_document(),
                    }
                    for f in self.tract.oral_formants
                ],
            },
        }
        if self.analysis_request is not None:
            request: dict[str, Any] = {}
            if self.analysis_request.profile is not None:
                request["profile"] = self.analysis_request.profile
            if self.analysis_request.expected_voice_range is not None:
                request["expected_voice_range"] = self.analysis_request.expected_voice_range
            doc["analysis_request"] = request
        return doc
