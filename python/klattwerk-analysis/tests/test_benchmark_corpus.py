"""End-to-end benchmark of :func:`klattwerk_analysis.analyze` on a constructed corpus.

Every signal in this corpus is synthesized inside this file from first
principles, so every ground-truth value is known by construction and never
estimated:

- **Excitation** is a train of band-limited pulses. Each pulse is the same
  continuous-time kernel (a Hann-windowed sinc, cutoff below Nyquist)
  translated to an exact, sub-sample pulse time, so the realized period
  sequence *is* the generated one. Sub-sample placement matters: at these
  F0s one sample is 0.2-0.5 % of a period, and integer-grid pulses would
  floor the corpus's own jitter truth at the order of the quantities under
  test.
- **Jitter truth** is Praat's local jitter computed on the realized period
  sequence: ``100 * mean|T_k - T_{k-1}| / mean T_k``.
- **Shimmer truth** is Praat's local shimmer computed on the realized
  per-cycle amplitude factors: ``100 * mean|A_k - A_{k-1}| / mean A_k``.
  (The filter chain is linear and time-invariant, so each cycle's waveform
  scales with its pulse's amplitude factor.)
- **HNR truth** is exact by scaling: white noise is rescaled so that
  ``10 * log10(E_signal / E_noise)`` equals the target ratio precisely.
- **Formant truth** is the designed resonator poles: each second-order
  section has its pole pair placed at a chosen frequency/bandwidth via
  ``r = exp(-pi * B / fs)``, ``theta = 2 * pi * f / fs`` — the same
  pole-parameter convention the analyzer's LPC front end estimates.

Tolerances are end-to-end (analysis chain, not unit) and every threshold
assertion prints the achieved margin so drift is visible in the log.

Physical caveats encoded below rather than papered over:

- Jitter and shimmer are themselves aperiodicity, so on the perturbed
  condition the additive-noise ratio only *upper-bounds* measurable HNR;
  the strict +/-3 dB HNR check therefore runs on conditions whose only
  aperiodicity is the constructed additive noise (20 dB and 5 dB).
- The perturbed condition uses broader resonator bandwidths than the modal
  one: narrow resonances ring across cycle boundaries, and under jitter the
  overlapping tails genuinely shift waveform peaks cycle-to-cycle — the
  corpus must not manufacture extra perturbation the truth does not count.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np
import pytest
from scipy import signal as sps

from klattwerk_analysis import AnalysisResult, analyze

# --- Corpus construction ----------------------------------------------------

#: Half-width of the pulse kernel in samples; the Hann taper reaches zero here.
_KERNEL_HALF_WIDTH = 100

#: Kernel cutoff as a fraction of Nyquist (band-limited, no aliasing).
_KERNEL_CUTOFF = 0.9

#: mean|d| of iid zero-mean normals with std sigma is ``2 * sigma / sqrt(pi)``;
#: dividing a local-perturbation target by this yields the generator sigma.
_MEAN_ABS_DIFF_PER_SIGMA = 2.0 / math.sqrt(math.pi)

#: Modal three-formant pattern: (frequency_hz, bandwidth_hz) per resonator.
#: F3's bandwidth is kept at 100 Hz: with a flat-spectrum pulse source a
#: broader F3 produces a spectral peak too shallow for the analyzer's
#: prominence gate, and a gated slot carries no frequency to benchmark.
_MODAL_FORMANTS = ((500.0, 80.0), (1500.0, 120.0), (2500.0, 100.0))

#: Broader pattern for the perturbed condition (see module docstring).
_WIDE_FORMANTS = ((500.0, 150.0), (1500.0, 220.0), (2500.0, 280.0))


@dataclass(frozen=True)
class Truth:
    """Ground truth of one corpus condition, known by construction.

    ``None`` marks a quantity the condition does not pin down (e.g. jitter
    of a noise-only signal).
    """

    f0_hz: float | None
    jitter_pct: float | None
    shimmer_pct: float | None
    hnr_db: float | None
    formants: tuple[tuple[float, float], ...] | None
    voiced: bool


@dataclass(frozen=True)
class Condition:
    """One corpus signal with its sample rate and construction truth."""

    samples: np.ndarray
    sample_rate_hz: int
    truth: Truth


def _synthesize_voice(
    *,
    sample_rate_hz: int,
    duration_s: float,
    f0_hz: float,
    formants: tuple[tuple[float, float], ...],
    jitter_pct: float = 0.0,
    shimmer_pct: float = 0.0,
    hnr_db: float | None = None,
    source_rolloff: bool = False,
    seed: int = 0,
) -> Condition:
    """Build one voice-like signal with truth known by construction.

    Parameters
    ----------
    sample_rate_hz : int
        Output sample rate.
    duration_s : float
        Approximate signal duration in seconds.
    f0_hz : float
        Mean fundamental frequency of the generated period sequence.
    formants : tuple of (float, float)
        Resonator pole placements as ``(frequency_hz, bandwidth_hz)``.
    jitter_pct : float, optional
        Target Praat local jitter of the generated period sequence; the
        recorded truth is always the *realized* sequence's value.
    shimmer_pct : float, optional
        Target Praat local shimmer of the per-cycle amplitude factors; the
        recorded truth is the realized value.
    hnr_db : float or None, optional
        Exact harmonic-to-noise energy ratio of the mix; ``None`` adds no
        noise at all.
    source_rolloff : bool, optional
        Apply a two-stage one-pole low-pass to the excitation, mimicking a
        voiced source's spectral rolloff (concentrates energy at the low
        harmonics).
    seed : int, optional
        Seed for this condition's private generator.

    Returns
    -------
    Condition
        Samples plus the realized ground truth.
    """
    rng = np.random.default_rng(seed)
    fs = float(sample_rate_hz)
    n = int(round(duration_s * fs))
    half_width = _KERNEL_HALF_WIDTH
    mean_period_s = 1.0 / f0_hz
    last_start_s = (n - half_width - 2) / fs

    # Generate the exact pulse-time and period sequences.
    sigma_rel = (jitter_pct / 100.0) / _MEAN_ABS_DIFF_PER_SIGMA
    pulse_times_s: list[float] = []
    periods_s: list[float] = []
    t = (half_width + 2) / fs
    while True:
        pulse_times_s.append(t)
        deviation = float(np.clip(rng.standard_normal(), -3.0, 3.0)) if jitter_pct else 0.0
        period = mean_period_s * (1.0 + sigma_rel * deviation)
        if t + period > last_start_s:
            break
        periods_s.append(period)
        t += period
    times = np.asarray(pulse_times_s)
    periods = np.asarray(periods_s)

    # Per-cycle amplitude factors (clipped at 3 sigma: strictly positive).
    if shimmer_pct:
        amp_sigma = (shimmer_pct / 100.0) / _MEAN_ABS_DIFF_PER_SIGMA
        amplitudes = 1.0 + amp_sigma * np.clip(rng.standard_normal(times.size), -3.0, 3.0)
    else:
        amplitudes = np.ones(times.size)

    true_jitter = 100.0 * float(np.mean(np.abs(np.diff(periods)))) / float(np.mean(periods))
    true_shimmer = 100.0 * float(np.mean(np.abs(np.diff(amplitudes)))) / float(np.mean(amplitudes))
    true_f0 = float(periods.size / np.sum(periods))

    # Band-limited pulses at exact sub-sample positions.
    excitation = np.zeros(n, dtype=np.float64)
    cutoff = _KERNEL_CUTOFF
    for time_s, amplitude in zip(times, amplitudes, strict=True):
        center = time_s * fs
        first = max(int(np.ceil(center - half_width)), 0)
        last = min(int(np.floor(center + half_width)), n - 1)
        idx = np.arange(first, last + 1)
        offset = idx - center
        taper = 0.5 * (1.0 + np.cos(np.pi * offset / half_width))
        excitation[idx] += amplitude * cutoff * np.sinc(cutoff * offset) * taper

    if source_rolloff:
        pole = math.exp(-2.0 * math.pi * 300.0 / fs)
        for _ in range(2):
            excitation = sps.lfilter([1.0 - pole], [1.0, -pole], excitation)

    # Second-order resonator cascade with poles placed by design.
    x = excitation
    for frequency, bandwidth in formants:
        radius = math.exp(-math.pi * bandwidth / fs)
        theta = 2.0 * math.pi * frequency / fs
        x = sps.lfilter([1.0 - radius], [1.0, -2.0 * radius * math.cos(theta), radius * radius], x)

    x = 0.5 * x / float(np.max(np.abs(x)))
    if hnr_db is not None:
        noise = rng.standard_normal(n)
        noise *= math.sqrt(
            float(np.sum(np.square(x)))
            / (float(np.sum(np.square(noise))) * 10.0 ** (hnr_db / 10.0))
        )
        x = x + noise

    truth = Truth(
        f0_hz=true_f0,
        jitter_pct=true_jitter,
        shimmer_pct=true_shimmer,
        hnr_db=hnr_db,
        formants=formants,
        voiced=True,
    )
    return Condition(samples=x, sample_rate_hz=sample_rate_hz, truth=truth)


def _unvoiced_truth() -> Truth:
    return Truth(
        f0_hz=None, jitter_pct=None, shimmer_pct=None, hnr_db=None, formants=None, voiced=False
    )


def _build_corpus() -> dict[str, Condition]:
    """Construct every corpus condition. Truths are realized, not nominal."""
    rng = np.random.default_rng(2026)
    corpus: dict[str, Condition] = {
        "clean_modal_44100": _synthesize_voice(
            sample_rate_hz=44100,
            duration_s=1.2,
            f0_hz=120.0,
            formants=_MODAL_FORMANTS,
            hnr_db=40.0,
            seed=101,
        ),
        "clean_modal_48000": _synthesize_voice(
            sample_rate_hz=48000,
            duration_s=1.2,
            f0_hz=120.0,
            formants=_MODAL_FORMANTS,
            hnr_db=40.0,
            seed=102,
        ),
        "perturbed_44100": _synthesize_voice(
            sample_rate_hz=44100,
            duration_s=1.2,
            f0_hz=150.0,
            formants=_WIDE_FORMANTS,
            jitter_pct=1.0,
            shimmer_pct=5.0,
            hnr_db=20.0,
            source_rolloff=True,
            seed=103,
        ),
        "perturbed_48000": _synthesize_voice(
            sample_rate_hz=48000,
            duration_s=1.2,
            f0_hz=150.0,
            formants=_WIDE_FORMANTS,
            jitter_pct=1.0,
            shimmer_pct=5.0,
            hnr_db=20.0,
            source_rolloff=True,
            seed=104,
        ),
        "high_f0_44100": _synthesize_voice(
            sample_rate_hz=44100,
            duration_s=1.2,
            f0_hz=220.0,
            formants=_MODAL_FORMANTS,
            hnr_db=40.0,
            seed=105,
        ),
        # F0 90 keeps the octave-down candidate (45 Hz) outside the default
        # 50-500 Hz search range; the octave_risk conditions below put the
        # candidate *inside* the range on purpose.
        "breathy_44100": _synthesize_voice(
            sample_rate_hz=44100,
            duration_s=1.2,
            f0_hz=90.0,
            formants=_MODAL_FORMANTS,
            hnr_db=5.0,
            seed=106,
        ),
        "moderate_noise_44100": _synthesize_voice(
            sample_rate_hz=44100,
            duration_s=1.2,
            f0_hz=140.0,
            formants=_MODAL_FORMANTS,
            hnr_db=20.0,
            seed=107,
        ),
        # In-range-octave stress: F0 130 at 5 dB HNR keeps the octave-down
        # candidate (65 Hz) inside the default 50-500 Hz search range. The
        # analyzer must resolve the true F0 or abstain — a confident
        # submultiple would be a target-relevant failure. Only F0 and
        # document coherence are asserted on these conditions.
        "octave_risk_44100": _synthesize_voice(
            sample_rate_hz=44100,
            duration_s=1.2,
            f0_hz=130.0,
            formants=_MODAL_FORMANTS,
            hnr_db=5.0,
            seed=108,
        ),
        "octave_risk_48000": _synthesize_voice(
            sample_rate_hz=48000,
            duration_s=1.2,
            f0_hz=130.0,
            formants=_MODAL_FORMANTS,
            hnr_db=5.0,
            seed=109,
        ),
        "noise_only_44100": Condition(
            samples=0.1 * rng.standard_normal(44100),
            sample_rate_hz=44100,
            truth=_unvoiced_truth(),
        ),
        "silence_44100": Condition(
            samples=np.zeros(26460, dtype=np.float64),
            sample_rate_hz=44100,
            truth=_unvoiced_truth(),
        ),
    }
    return corpus


_VOICED_CONDITIONS = (
    "clean_modal_44100",
    "clean_modal_48000",
    "perturbed_44100",
    "perturbed_48000",
    "high_f0_44100",
    "breathy_44100",
    "moderate_noise_44100",
)
_UNVOICED_CONDITIONS = ("noise_only_44100", "silence_44100")
#: Only F0 and document coherence are asserted here (see _build_corpus note).
_OCTAVE_RISK_CONDITIONS = ("octave_risk_44100", "octave_risk_48000")
_ALL_CONDITIONS = _VOICED_CONDITIONS + _UNVOICED_CONDITIONS + _OCTAVE_RISK_CONDITIONS
_CLEAN_CONDITIONS = ("clean_modal_44100", "clean_modal_48000")
_PERTURBED_CONDITIONS = ("perturbed_44100", "perturbed_48000")
_HIGH_HNR_CONDITIONS = ("clean_modal_44100", "clean_modal_48000", "high_f0_44100")


@pytest.fixture(scope="module")
def corpus() -> dict[str, tuple[AnalysisResult, Truth]]:
    """Analyze every condition once; tests read from this shared table."""
    return {
        name: (analyze(condition.samples, condition.sample_rate_hz), condition.truth)
        for name, condition in _build_corpus().items()
    }


def _assert_close(
    name: str, quantity: str, truth: float, measured: float, tolerance: float, unit: str
) -> None:
    """Assert ``|measured - truth| <= tolerance`` and print the margin."""
    error = abs(measured - truth)
    print(
        f"[{name}] {quantity}: truth={truth:.4f} measured={measured:.4f} "
        f"error={error:.4f} tolerance={tolerance:.4f} margin={tolerance - error:.4f} {unit}"
    )
    assert error <= tolerance, (
        f"{name}: {quantity} measured {measured!r} vs truth {truth!r} "
        f"exceeds tolerance {tolerance!r} {unit}"
    )


# --- F0 ---------------------------------------------------------------------


@pytest.mark.parametrize("name", _VOICED_CONDITIONS)
def test_f0_within_one_percent_where_voiced(
    corpus: dict[str, tuple[AnalysisResult, Truth]], name: str
) -> None:
    result, truth = corpus[name]
    assert truth.f0_hz is not None
    assert result.f0.status == "ok", f"{name}: f0 came back {result.f0.status}"
    assert result.f0.value is not None
    _assert_close(name, "f0", truth.f0_hz, result.f0.value, 0.01 * truth.f0_hz, "hz")


@pytest.mark.parametrize("name", _UNVOICED_CONDITIONS)
def test_f0_inconclusive_without_voicing(
    corpus: dict[str, tuple[AnalysisResult, Truth]], name: str
) -> None:
    result, _ = corpus[name]
    print(f"[{name}] f0: status={result.f0.status} value={result.f0.value}")
    assert result.f0.status == "inconclusive"
    assert result.f0.value is None


@pytest.mark.parametrize("name", _OCTAVE_RISK_CONDITIONS)
def test_in_range_octave_resolves_true_f0_or_abstains(
    corpus: dict[str, tuple[AnalysisResult, Truth]], name: str
) -> None:
    """F0 130 Hz at 5 dB HNR with the octave-down candidate (65 Hz) inside
    the search range: the estimate must be the true F0 (within 2 %) or an
    abstention. A confident submultiple — 65, 43.3, or 32.5 Hz — would be a
    confidently wrong answer, the one outcome a blind analyzer must never
    produce. Other estimates on this condition are checked for coherence
    only.
    """
    result, truth = corpus[name]
    assert truth.f0_hz is not None
    f0 = result.f0
    print(f"[{name}] f0: truth={truth.f0_hz:.4f} status={f0.status} value={f0.value}")
    assert f0.status in ("ok", "inconclusive")
    if f0.status == "ok":
        assert f0.value is not None
        _assert_close(name, "f0", truth.f0_hz, f0.value, 0.02 * truth.f0_hz, "hz")
    if f0.value is not None:
        for divisor in (2, 3, 4):
            submultiple = truth.f0_hz / divisor
            distance = abs(f0.value - submultiple) / submultiple
            print(
                f"[{name}] f0 vs submultiple {submultiple:.2f} hz: "
                f"relative distance {distance:.4f} (floor 0.10)"
            )
            assert distance > 0.10, (
                f"{name}: f0 {f0.value!r} sits on the 1/{divisor} submultiple "
                f"({submultiple:.2f} hz) — a confident octave-type error"
            )


# --- Jitter and shimmer -----------------------------------------------------


@pytest.mark.parametrize("name", _CLEAN_CONDITIONS)
def test_clean_jitter_at_noise_floor(
    corpus: dict[str, tuple[AnalysisResult, Truth]], name: str
) -> None:
    result, _ = corpus[name]
    jitter = result.jitter_local_pct
    assert jitter.status == "ok"
    assert jitter.value is not None
    print(f"[{name}] jitter floor: measured={jitter.value:.5f} pct (limit 0.1)")
    assert jitter.value < 0.1


@pytest.mark.parametrize("name", _PERTURBED_CONDITIONS)
def test_perturbed_jitter_tracks_realized_truth(
    corpus: dict[str, tuple[AnalysisResult, Truth]], name: str
) -> None:
    result, truth = corpus[name]
    assert truth.jitter_pct is not None
    jitter = result.jitter_local_pct
    assert jitter.status == "ok"
    assert jitter.value is not None
    tolerance = max(0.15, 0.25 * truth.jitter_pct)
    _assert_close(name, "jitter", truth.jitter_pct, jitter.value, tolerance, "pct")


@pytest.mark.parametrize("name", _PERTURBED_CONDITIONS)
def test_perturbed_shimmer_tracks_realized_truth(
    corpus: dict[str, tuple[AnalysisResult, Truth]], name: str
) -> None:
    result, truth = corpus[name]
    assert truth.shimmer_pct is not None
    shimmer = result.shimmer_local_pct
    assert shimmer.status == "ok"
    assert shimmer.value is not None
    tolerance = max(1.0, 0.30 * truth.shimmer_pct)
    _assert_close(name, "shimmer", truth.shimmer_pct, shimmer.value, tolerance, "pct")


# --- HNR --------------------------------------------------------------------


@pytest.mark.parametrize("name", ("moderate_noise_44100", "breathy_44100"))
def test_hnr_within_3db_where_noise_is_the_only_aperiodicity(
    corpus: dict[str, tuple[AnalysisResult, Truth]], name: str
) -> None:
    result, truth = corpus[name]
    assert truth.hnr_db is not None
    hnr = result.hnr_db
    assert hnr.status == "ok"
    assert hnr.value is not None
    _assert_close(name, "hnr", truth.hnr_db, hnr.value, 3.0, "db")


@pytest.mark.parametrize("name", _HIGH_HNR_CONDITIONS)
def test_clean_hnr_reports_at_least_25db(
    corpus: dict[str, tuple[AnalysisResult, Truth]], name: str
) -> None:
    result, _ = corpus[name]
    hnr = result.hnr_db
    assert hnr.status == "ok"
    assert hnr.value is not None
    print(f"[{name}] hnr: measured={hnr.value:.2f} db (floor 25)")
    assert hnr.value >= 25.0


@pytest.mark.parametrize("name", _PERTURBED_CONDITIONS)
def test_perturbed_hnr_bounded_by_additive_ratio(
    corpus: dict[str, tuple[AnalysisResult, Truth]], name: str
) -> None:
    """Jitter and shimmer are aperiodicity too, so the additive-noise ratio
    only bounds measured HNR from above. 1 % local jitter alone decorrelates
    adjacent cycles at formant frequencies by a few percent, capping
    measurable HNR near 17 dB regardless of the additive noise — the honest
    check is one-sided plus a generous floor, with the deviation on record.
    """
    result, truth = corpus[name]
    assert truth.hnr_db is not None
    hnr = result.hnr_db
    assert hnr.status == "ok"
    assert hnr.value is not None
    deviation = hnr.value - truth.hnr_db
    print(
        f"[{name}] hnr: additive-noise truth={truth.hnr_db:.1f} measured={hnr.value:.2f} "
        f"deviation={deviation:+.2f} db (band [-8, +3])"
    )
    assert hnr.value <= truth.hnr_db + 3.0
    assert hnr.value >= truth.hnr_db - 8.0


# --- Formants ---------------------------------------------------------------


@pytest.mark.parametrize("name", _CLEAN_CONDITIONS)
def test_clean_modal_formants_within_5pct(
    corpus: dict[str, tuple[AnalysisResult, Truth]], name: str
) -> None:
    result, truth = corpus[name]
    assert truth.formants is not None
    for slot, (true_hz, _bandwidth) in enumerate(truth.formants):
        estimate = result.formants.frequencies[slot]
        assert estimate.status == "ok", f"{name}: F{slot + 1} came back {estimate.status}"
        assert estimate.value is not None
        _assert_close(name, f"F{slot + 1}", true_hz, estimate.value, 0.05 * true_hz, "hz")


# --- Document coherence across the whole corpus -----------------------------


def _iter_scalar_documents(document: dict) -> list[tuple[str, dict]]:
    """Every scalar-estimate sub-document in an analysis document."""
    estimates = document["estimates"]
    pairs = [
        (key, estimates[key])
        for key in ("f0_hz", "jitter_local_pct", "shimmer_local_pct", "hnr_db", "tilt_db_at_3khz")
    ]
    formants = estimates["formants"]
    pairs.extend(
        (f"formant_f{slot + 1}", entry) for slot, entry in enumerate(formants["frequencies_hz"])
    )
    pairs.extend(
        (f"formant_b{slot + 1}", entry) for slot, entry in enumerate(formants["bandwidths_hz"])
    )
    return pairs


@pytest.mark.parametrize("name", _ALL_CONDITIONS)
def test_status_and_confidence_coherent(
    corpus: dict[str, tuple[AnalysisResult, Truth]], name: str
) -> None:
    result, _ = corpus[name]
    document = result.to_document()
    assert document["integrity"]["status"] == "ok", name
    for key, estimate in _iter_scalar_documents(document):
        status = estimate["status"]
        confidence = estimate["confidence"]
        value = estimate["value"]
        assert status in ("ok", "inconclusive", "failed"), f"{name}/{key}: {status!r}"
        assert 0.0 <= confidence <= 1.0, f"{name}/{key}: confidence {confidence!r}"
        if status == "ok":
            assert value is not None, f"{name}/{key}: ok without a value"
            assert math.isfinite(value), f"{name}/{key}: non-finite value"
            assert confidence > 0.0, f"{name}/{key}: ok with zero confidence"
        if status == "failed":
            assert value is None, f"{name}/{key}: failed with a value"


@pytest.mark.parametrize("name", _ALL_CONDITIONS)
def test_document_round_trips_strict_json(
    corpus: dict[str, tuple[AnalysisResult, Truth]], name: str
) -> None:
    result, _ = corpus[name]
    document = result.to_document()
    serialized = json.dumps(document, allow_nan=False)
    assert json.loads(serialized) == document, name
