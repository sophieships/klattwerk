"""Top-level orchestration: one call from samples to a complete analysis.

This module wires the individual estimators into a single pass and owns the
package's identifiability policy — the rules for when a dependent measure may
run at all and when it must come back inconclusive instead of guessing. The
analyzer is target-blind by construction: it receives only samples, a sample
rate, and an :class:`AnalysisProfile` of generic search ranges. No API in this
module accepts expected or reference parameter values.

Identifiability policy (normative, and documented only here)
------------------------------------------------------------
1. **Integrity first.** :func:`klattwerk_analysis.audio.integrity_report` runs
   before anything else. A ``"failed"`` report (empty signal or any non-finite
   sample) short-circuits *every* estimator: each estimate is returned with
   ``status="failed"`` and ``details["reason"] = "integrity_failed"``. No
   estimator ever sees corrupt audio, and no exception escapes for it.
2. **F0 seeds the cycle-domain measures.** F0 is tracked and summarized
   first. When the F0 summary is not ``"ok"``, cycle boundaries cannot be
   seeded, so jitter and shimmer are inconclusive with reason
   ``"f0_unavailable"``. Spectral tilt still runs, without the F0 prior
   (its harmonic sampling degrades to a smoothed periodogram); HNR and
   formants always run, because they need only the profile's search ranges,
   never an F0 value.
3. **Voicing floor.** When the F0 track's voiced fraction is below
   ``0.2`` (:data:`_MIN_VOICED_FRACTION`), the signal is dominantly unvoiced
   and cycle- or source-domain measures over the sparse voiced islands would
   be unrepresentative: jitter, shimmer, and tilt are inconclusive with
   reason ``"insufficient_voicing"``, even when a weak F0 number exists.
   (They are never run in that case — the demotion is decided up front, so
   the outcome cannot depend on what a misleading run would have returned.)
4. **Inconclusive is success.** Estimates demoted by this policy carry the
   orchestrator's method id and a machine-readable reason; they are ordinary
   results, not errors.

The ``analysis.json`` payload produced by :meth:`AnalysisResult.to_document`
is guaranteed free of NaN/Inf — it is validated against
``json.dumps(..., allow_nan=False)`` before being returned.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import IntegrityReport, integrity_report, load_wav
from .cycles import find_cycles
from .f0 import summarize_f0, track_f0
from .formants import FormantsResult, estimate_formants
from .hnr import hnr_track, summarize_hnr
from .perturbation import local_jitter_pct, local_shimmer_pct
from .result import ScalarEstimate, inconclusive
from .tilt import residual_tilt_db_at_3khz

__all__ = [
    "ANALYSIS_VERSION",
    "ANALYZER_NAME",
    "AnalysisProfile",
    "AnalysisResult",
    "analyze",
    "analyze_wav",
]

#: Version tag of the ``analysis.json`` document schema.
ANALYSIS_VERSION = "klattwerk.analysis/v1"

#: Name stamped into the document's ``analyzer`` block.
ANALYZER_NAME = "klattwerk-analysis"

#: Method id for estimates the orchestrator decided (short-circuited or
#: demoted) rather than any estimator producing.
_ORCHESTRATOR_METHOD = "orchestrator-policy-v1"

#: Voiced fraction below which jitter, shimmer, and tilt are demoted to
#: inconclusive with reason ``"insufficient_voicing"`` (policy point 3).
_MIN_VOICED_FRACTION = 0.2

#: Machine-readable reasons for policy-driven inconclusive/failed estimates.
_REASON_INTEGRITY = "integrity_failed"
_REASON_F0_UNAVAILABLE = "f0_unavailable"
_REASON_INSUFFICIENT_VOICING = "insufficient_voicing"


@dataclass(frozen=True)
class AnalysisProfile:
    """Generic search configuration for one analysis pass.

    The profile carries *ranges and counts only* — never expected parameter
    values. ``profile_name`` is a free-text label for reports and has, by
    contract, no effect on any estimate.

    Parameters
    ----------
    f0_min_hz : float, optional
        Lowest trackable fundamental, by default 50.0.
    f0_max_hz : float, optional
        Highest trackable fundamental, by default 500.0.
    n_formants : int, optional
        Number of formant slots to report, by default 5.
    formant_ceiling_hz : float, optional
        Highest admissible formant frequency, by default 5500.0.
    profile_name : str, optional
        Free-text label recorded in the document, by default ``"generic"``.
        Must have no effect on any estimate.
    """

    f0_min_hz: float = 50.0
    f0_max_hz: float = 500.0
    n_formants: int = 5
    formant_ceiling_hz: float = 5500.0
    profile_name: str = "generic"

    def to_document(self) -> dict:
        """Return a JSON-ready plain dict of the profile fields."""
        return {
            "f0_min_hz": float(self.f0_min_hz),
            "f0_max_hz": float(self.f0_max_hz),
            "n_formants": int(self.n_formants),
            "formant_ceiling_hz": float(self.formant_ceiling_hz),
            "profile_name": str(self.profile_name),
        }


@dataclass(frozen=True)
class AnalysisResult:
    """Complete output of one analysis pass over one signal.

    Parameters
    ----------
    integrity : IntegrityReport
        Signal health report; always present, always computed first.
    f0 : ScalarEstimate
        Fundamental-frequency summary in Hz.
    f0_voiced_fraction : float
        Fraction of F0 frames that are confidently voiced, in ``[0, 1]``
        (``0.0`` when integrity failed and no track was produced).
    jitter_local_pct : ScalarEstimate
        Praat local jitter in percent.
    shimmer_local_pct : ScalarEstimate
        Praat local shimmer in percent.
    hnr_db : ScalarEstimate
        Harmonics-to-noise ratio summary in dB.
    formants : FormantsResult
        Per-slot formant frequency and bandwidth estimates.
    tilt_db_at_3khz : ScalarEstimate
        Residual spectral tilt as attenuation at 3 kHz, in dB.
    profile : AnalysisProfile
        The profile the pass ran with, recorded for the document.
    sample_rate_hz : int
        Sample rate of the analyzed signal, recorded for the document.
    """

    integrity: IntegrityReport
    f0: ScalarEstimate
    f0_voiced_fraction: float
    jitter_local_pct: ScalarEstimate
    shimmer_local_pct: ScalarEstimate
    hnr_db: ScalarEstimate
    formants: FormantsResult
    tilt_db_at_3khz: ScalarEstimate
    profile: AnalysisProfile
    sample_rate_hz: int

    def to_document(self) -> dict:
        """Return the ``analysis.json`` payload as a plain dict.

        Returns
        -------
        dict
            The full document: schema version, analyzer identity, profile,
            input description, integrity report, and every estimate. Each
            estimate object carries ``value``/``unit``/``confidence``/
            ``status``/``method``/``details``.

        Raises
        ------
        ValueError
            If the document would contain NaN or Inf anywhere — the payload
            is validated against ``json.dumps(..., allow_nan=False)`` before
            being returned, so a non-finite number can never reach an
            archived document.
        """
        from . import __version__  # deferred: this module is imported by the package root

        document = {
            "analysis_version": ANALYSIS_VERSION,
            "analyzer": {"name": ANALYZER_NAME, "version": __version__},
            "profile": self.profile.to_document(),
            "input": {
                "sample_rate_hz": int(self.sample_rate_hz),
                "n_samples": int(self.integrity.n_samples),
                "duration_s": float(self.integrity.duration_s),
            },
            "integrity": self.integrity.to_document(),
            "f0_voiced_fraction": float(self.f0_voiced_fraction),
            "estimates": {
                "f0_hz": self.f0.to_document(),
                "jitter_local_pct": self.jitter_local_pct.to_document(),
                "shimmer_local_pct": self.shimmer_local_pct.to_document(),
                "hnr_db": self.hnr_db.to_document(),
                "formants": _formants_document(self.formants),
                "tilt_db_at_3khz": self.tilt_db_at_3khz.to_document(),
            },
        }
        # Enforce the no-NaN/Inf contract on the whole payload at the source.
        json.dumps(document, allow_nan=False)
        return document


def _formants_document(formants: FormantsResult) -> dict:
    """JSON-ready document for a :class:`FormantsResult`."""
    return {
        "frequencies_hz": [estimate.to_document() for estimate in formants.frequencies],
        "bandwidths_hz": [estimate.to_document() for estimate in formants.bandwidths],
        "status": formants.status,
        "details": dict(formants.details),
    }


def _failed_estimate(unit: str, reason: str) -> ScalarEstimate:
    """A ``"failed"`` estimate carrying the orchestrator's reason."""
    return ScalarEstimate(
        value=None,
        unit=unit,
        confidence=0.0,
        status="failed",
        method=_ORCHESTRATOR_METHOD,
        details={"reason": reason},
    )


def _failed_formants(n_formants: int, reason: str) -> FormantsResult:
    """A ``"failed"`` formants result with every slot short-circuited."""
    slot = _failed_estimate("hz", reason)
    slots = tuple(slot for _ in range(n_formants))
    return FormantsResult(
        frequencies=slots,
        bandwidths=slots,
        status="failed",
        details={"reason": reason},
    )


def _short_circuit_result(
    integrity: IntegrityReport, profile: AnalysisProfile, sample_rate_hz: int
) -> AnalysisResult:
    """Every estimate failed with reason ``"integrity_failed"`` (policy 1)."""
    return AnalysisResult(
        integrity=integrity,
        f0=_failed_estimate("hz", _REASON_INTEGRITY),
        f0_voiced_fraction=0.0,
        jitter_local_pct=_failed_estimate("percent", _REASON_INTEGRITY),
        shimmer_local_pct=_failed_estimate("percent", _REASON_INTEGRITY),
        hnr_db=_failed_estimate("db", _REASON_INTEGRITY),
        formants=_failed_formants(profile.n_formants, _REASON_INTEGRITY),
        tilt_db_at_3khz=_failed_estimate("db", _REASON_INTEGRITY),
        profile=profile,
        sample_rate_hz=sample_rate_hz,
    )


def analyze(
    samples: np.ndarray,
    sample_rate_hz: int,
    profile: AnalysisProfile | None = None,
) -> AnalysisResult:
    """Run the full target-blind analysis over a signal in memory.

    The orchestration order and every demotion rule are the identifiability
    policy in the module docstring; this function adds nothing beyond it.

    Parameters
    ----------
    samples : numpy.ndarray
        1-D mono signal, any absolute level. Never modified.
    sample_rate_hz : int
        Sample rate in Hz.
    profile : AnalysisProfile or None, optional
        Search configuration; ``None`` uses the generic defaults.

    Returns
    -------
    AnalysisResult
        All estimates, with policy-driven inconclusive/failed statuses in
        place of guesses wherever a prerequisite is unavailable.

    Raises
    ------
    ValueError
        For malformed arguments only (wrong array shape, non-positive or
        non-integer sample rate, an impossible profile range). Hard signals
        — silence, noise, corrupt samples — never raise.
    """
    active_profile = profile if profile is not None else AnalysisProfile()
    signal = np.asarray(samples, dtype=np.float64)

    # Policy 1: integrity first; a failed report short-circuits everything.
    integrity = integrity_report(signal, sample_rate_hz)
    if integrity.status == "failed":
        return _short_circuit_result(integrity, active_profile, int(sample_rate_hz))

    # Policy 2: F0 seeds the cycle-domain measures.
    f0_track = track_f0(
        signal,
        sample_rate_hz,
        f0_min_hz=active_profile.f0_min_hz,
        f0_max_hz=active_profile.f0_max_hz,
    )
    f0 = summarize_f0(f0_track)
    voiced_fraction = f0_track.voiced_fraction()
    f0_prior = f0.value if f0.status == "ok" else None

    if f0_prior is None:
        jitter = inconclusive(
            "percent",
            _ORCHESTRATOR_METHOD,
            _REASON_F0_UNAVAILABLE,
            f0_status=f0.status,
        )
        shimmer = inconclusive(
            "percent",
            _ORCHESTRATOR_METHOD,
            _REASON_F0_UNAVAILABLE,
            f0_status=f0.status,
        )
        if voiced_fraction < _MIN_VOICED_FRACTION:
            # Policy 3: dominantly unvoiced signal — no tilt either.
            tilt = inconclusive(
                "db",
                _ORCHESTRATOR_METHOD,
                _REASON_INSUFFICIENT_VOICING,
                voiced_fraction=voiced_fraction,
                min_voiced_fraction=_MIN_VOICED_FRACTION,
            )
        else:
            # Tilt can run without the F0 prior (periodogram envelope).
            tilt = residual_tilt_db_at_3khz(signal, sample_rate_hz, f0_hz=None)
    elif voiced_fraction < _MIN_VOICED_FRACTION:
        # Policy 3: a weak F0 number exists, but the voiced islands are too
        # sparse for representative cycle- or source-domain measures.
        demotion_details: dict[str, float | int | str] = {
            "voiced_fraction": voiced_fraction,
            "min_voiced_fraction": _MIN_VOICED_FRACTION,
        }
        jitter = inconclusive(
            "percent", _ORCHESTRATOR_METHOD, _REASON_INSUFFICIENT_VOICING, **demotion_details
        )
        shimmer = inconclusive(
            "percent", _ORCHESTRATOR_METHOD, _REASON_INSUFFICIENT_VOICING, **demotion_details
        )
        tilt = inconclusive(
            "db", _ORCHESTRATOR_METHOD, _REASON_INSUFFICIENT_VOICING, **demotion_details
        )
    else:
        cycles = find_cycles(signal, sample_rate_hz, f0_prior)
        jitter = local_jitter_pct(cycles)
        shimmer = local_shimmer_pct(cycles)
        tilt = residual_tilt_db_at_3khz(signal, sample_rate_hz, f0_hz=f0_prior)

    # HNR and formants need only the profile's ranges, never an F0 value;
    # the formant frame stretcher merely benefits from the prior when present.
    hnr = summarize_hnr(
        hnr_track(
            signal,
            sample_rate_hz,
            f0_min_hz=active_profile.f0_min_hz,
            f0_max_hz=active_profile.f0_max_hz,
        )
    )
    formants = estimate_formants(
        signal,
        sample_rate_hz,
        n_formants=active_profile.n_formants,
        ceiling_hz=active_profile.formant_ceiling_hz,
        f0_hz=f0_prior,
    )

    return AnalysisResult(
        integrity=integrity,
        f0=f0,
        f0_voiced_fraction=voiced_fraction,
        jitter_local_pct=jitter,
        shimmer_local_pct=shimmer,
        hnr_db=hnr,
        formants=formants,
        tilt_db_at_3khz=tilt,
        profile=active_profile,
        sample_rate_hz=int(sample_rate_hz),
    )


def analyze_wav(path: str | Path, profile: AnalysisProfile | None = None) -> AnalysisResult:
    """Load a mono WAV file and run the full analysis over it.

    Parameters
    ----------
    path : str or Path
        Path to the WAV file.
    profile : AnalysisProfile or None, optional
        Search configuration; ``None`` uses the generic defaults.

    Returns
    -------
    AnalysisResult
        The complete analysis at the file's native sample rate.

    Raises
    ------
    ValueError
        If the file is not mono (a malformed input under the contract).
    soundfile.LibsndfileError
        If the file cannot be read at all.
    """
    audio = load_wav(path)
    return analyze(audio.samples, audio.sample_rate_hz, profile=profile)
