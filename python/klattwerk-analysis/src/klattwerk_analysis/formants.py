"""Formant frequency and bandwidth estimation from audio alone.

The estimator follows the classic Praat-style front end (Burg 1967 via
Childers 1978; Makhoul 1975; Boersma & Weenink's Praat manual, "Sound: To
Formant (burg)"):

1. Resample to twice the formant ceiling so the LPC model spends all of its
   poles below the ceiling instead of modeling irrelevant high-band energy.
2. Pre-emphasize (first difference with a documented mild coefficient — see
   ``_PRE_EMPHASIS_COEFFICIENT``) so the LPC error criterion weights high
   formants adequately against the low-frequency-heavy voiced source.
3. Frame-wise linear prediction by Burg's method (implemented here from the
   published recursion; SciPy ships no Burg estimator).
4. Roots of the prediction polynomial give per-frame formant candidates:
   frequency from the root angle, bandwidth from the root radius.
5. A Viterbi tracker assigns candidates to formant slots across frames by
   minimizing frequency-continuity + plausibility + bandwidth cost, and the
   per-slot medians over frames become the reported estimates.

Two honesty caveats are built in rather than papered over. First, LPC roots
are *estimates* of pole parameters — the magnitude-spectrum peak of a
resonator cascade need not sit exactly on any pole frequency, and nothing
here nudges roots toward spectral peaks. Second, LPC bandwidths are rough
(windowing, model-order and excitation effects all bias the root radius);
bandwidth estimates therefore carry reduced confidence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import combinations

import numpy as np
from scipy import signal as sps

from .result import ScalarEstimate, Status, inconclusive

__all__ = ["FormantsResult", "estimate_formants"]

_METHOD = "formants-burg-viterbi-v1"

#: First-difference pre-emphasis coefficient, deliberately milder than the
#: Praat convention ("from 50 Hz", i.e. about 0.97 at an 11 kHz rate). The
#: pre-emphasis FIR zero sits at ``z = a`` on the real axis; near the unit
#: circle it forces the pure-pole Burg fit to spend poles approximating a
#: zero, which measurably biases the lowest formant upward. A mild
#: coefficient still lifts the high band enough for the tracker while
#: keeping the zero deep inside the unit circle, where the model's extra
#: pole pairs absorb it without disturbing the formant poles.
_PRE_EMPHASIS_COEFFICIENT = 0.3

#: Extra pole pairs beyond one per formant. The classic order is
#: ``2 * n_formants + 2`` (one spare pair for source slope, Markel & Gray
#: 1976); two additional pairs are used here so that residual source shape
#: and the pre-emphasis zero are modeled by spare poles instead of pulling
#: the formant poles — without them the pole nearest the ceiling is
#: measurably biased. Order is therefore ``2 * n_formants + 6``.
_EXTRA_POLE_PAIRS = 3

#: Lowest admissible formant candidate; below this, roots model DC/source
#: slope rather than a vocal-tract resonance.
_MIN_FORMANT_HZ = 50.0

#: Candidates broader than this are dropped. True bandwidths can reach
#: 1500 Hz, but such resonances contribute almost no spectral peak and their
#: LPC roots are dominated by noise; 900 Hz is the generous end of the
#: customary 700–1000 Hz cutoff. The number of candidates dropped by this
#: rule is reported in ``details`` so the trade-off is visible when a very
#: broad true resonance may have been discarded.
_BANDWIDTH_CUTOFF_HZ = 900.0

#: Analysis frame length and hop. 50 ms captures several pitch periods for
#: any F0 at or above 60 Hz, keeping Burg's estimate stable on pulse-train
#: excitation; the frame is stretched to three periods when the caller
#: supplies a lower F0.
_FRAME_S = 0.05
_HOP_S = 0.0125

#: A frame participates only if its RMS reaches this fraction of the loudest
#: frame's RMS — silence and inter-utterance gaps carry no formant evidence.
_ENERGY_GATE_REL = 0.05

# Viterbi cost weights (dimensionless; frequencies compared in octaves).
# The bandwidth weight deliberately dominates the reference weight: a sharp
# pole is direct evidence of a resonance, while the nominal slot frequency
# is only a weak prior — otherwise a broad spurious pole sitting near a
# slot's nominal frequency can outbid a sharp true resonance further away.
_W_REF = 1.0  # deviation of a slot's candidate from its nominal frequency
_W_BW = 2.5  # bandwidth-to-frequency ratio: broad candidates are implausible
_W_MISS = 1.5  # per empty slot per frame
_W_JUMP = 2.0  # per octave of frame-to-frame movement within a slot
_W_TOGGLE = 0.5  # slot switching between filled and empty across frames

# Slot acceptance thresholds: a track must be present in at least half of the
# analyzed frames, span at least a few frames, and be stable (median absolute
# deviation relative to the median frequency).
_MIN_SLOT_FRAMES = 5
_MIN_SLOT_SUPPORT = 0.5
_MAX_SLOT_SPREAD = 0.15

#: Confidence is additionally discounted for tracks whose median bandwidth
#: exceeds this, decaying with the scale below. Spurious tracks from spare
#: LPC poles are broad (they model the spectral floor, not a peak), while a
#: genuinely broad resonance contributes so little spectral evidence that a
#: confident report would be dishonest anyway — such slots come out
#: inconclusive, which is the documented trade-off of admitting candidates
#: up to the bandwidth cutoff.
_BANDWIDTH_PENALTY_KNEE_HZ = 400.0
_BANDWIDTH_PENALTY_SCALE_HZ = 250.0

#: Minimum combined confidence for a slot to be reported "ok".
_MIN_SLOT_CONFIDENCE = 0.4

# --- Signal-evidence (spectral prominence) gate -----------------------------
# Track support and stability measure the *estimator's* consistency, not the
# signal's: spare Burg poles modeling a numerical floor are perfectly stable
# across frames, so a stable track is necessary but not sufficient evidence.
# Every "ok" slot must additionally show a prominent peak in the smoothed
# spectral envelope of the analyzed audio at the track's median frequency: a
# resonance, by the signal contract, is a pole pair, and a pole pair that
# leaves no local spectral maximum above its surroundings is not observable
# evidence — reporting it "ok" would be trusting the model over the data.

#: Half-width of the band in which the peak level is measured (stretched to
#: 0.75 * F0 when F0 is known so a harmonic always falls inside).
_EVIDENCE_PEAK_HALF_HZ = 150.0

#: How far to each side the flanking valleys are searched (stretched to
#: 2.5 * F0 when F0 is known so valleys always contain harmonics).
_EVIDENCE_SEARCH_HZ = 700.0

#: Required prominence: peak level minus the HIGHER of the two flanking
#: valley minima. Using the higher valley means a candidate on a monotone
#: spectral slope (one side above, one below) earns no prominence.
_EVIDENCE_MARGIN_DB = 6.0

#: Weaker prominence arm: broad but genuine resonances (bandwidths past
#: ~150 Hz, legal under the contract) leave shallow inter-formant dips, so
#: a peak that clears only this margin still passes IF both flanking
#: valleys dip at least ``_EVIDENCE_DIP_DB`` below it — a monotone slope or
#: one-sided shoulder never satisfies the two-sided dip condition.
_EVIDENCE_WEAK_MARGIN_DB = 3.5
_EVIDENCE_DIP_DB = 3.0

#: A peak more than this far below the evidence curve's global maximum is
#: in numerical-floor/window-leakage territory: measured phantom levels on
#: constructed formant-free inputs sit 160+ dB down, while the weakest
#: genuine near-ceiling formant of a five-resonator cascade measures about
#: 48 dB down. No voice-like pattern in the contract puts a real resonance
#: 70 dB below the spectral maximum of the pre-emphasized signal.
_EVIDENCE_DYNAMIC_RANGE_DB = 70.0

#: Tracks within this distance of the analysis ceiling are treated with
#: extra suspicion (band-edge artifacts of pre-emphasis, resampling, and
#: spare poles concentrate there) and must clear a higher margin.
_EVIDENCE_CEILING_GUARD_HZ = 300.0
_EVIDENCE_CEILING_MARGIN_DB = 10.0

#: Half-width of the moving-average smoothing applied to the Welch PSD when
#: no F0 is available. Deliberately light: heavier smoothing would merge
#: closely spaced formants. Without F0, harmonic combs make the gate more
#: permissive (deeper inter-harmonic valleys), never stricter, so it cannot
#: demote a true formant on that account.
_EVIDENCE_SMOOTH_HZ = 50.0

#: Cap on the segment length used for the evidence spectrum.
_EVIDENCE_MAX_SEGMENT_S = 2.0


@dataclass(frozen=True)
class FormantsResult:
    """Per-formant frequency and bandwidth estimates.

    Parameters
    ----------
    frequencies : tuple of ScalarEstimate
        One entry per requested formant, ascending, unit ``"hz"``. Slots the
        tracker could not support carry inconclusive estimates.
    bandwidths : tuple of ScalarEstimate
        Aligned with ``frequencies``, unit ``"hz"``. Confidence is reduced
        relative to the frequency estimate because LPC bandwidths are rough.
    status : Status
        ``"ok"`` only when every requested slot is ``"ok"``; otherwise
        ``"inconclusive"`` (or ``"failed"`` for unusable input).
    details : dict of str to float, int, or str
        Front-end configuration and tracking diagnostics.
    """

    frequencies: tuple[ScalarEstimate, ...]
    bandwidths: tuple[ScalarEstimate, ...]
    status: Status
    details: dict[str, float | int | str]


def _resample_to_target(
    x: np.ndarray, sample_rate_hz: int, target_hz: float
) -> tuple[np.ndarray, float]:
    """Resample ``x`` down to approximately ``target_hz``.

    The rate ratio is approximated by a rational number with denominator at
    most 1000 (``Fraction.limit_denominator``), which is exact for the
    supported 44100/48000 Hz inputs against integer targets and within 0.1%
    otherwise; the *achieved* rate is returned and used for all frequency
    conversions downstream. Anti-aliasing comes from
    :func:`scipy.signal.resample_poly`'s built-in Kaiser-windowed FIR.
    """
    ratio = Fraction(target_hz / sample_rate_hz).limit_denominator(1000)
    up, down = ratio.numerator, ratio.denominator
    if up >= down:
        # Never upsample: the native rate already meets the ceiling.
        return np.asarray(x, dtype=np.float64), float(sample_rate_hz)
    y = sps.resample_poly(np.asarray(x, dtype=np.float64), up, down)
    return y, sample_rate_hz * up / down


def _burg_lpc(x: np.ndarray, order: int) -> np.ndarray:
    """Linear-prediction coefficients by Burg's method.

    Implements the standard lattice recursion (Burg 1967; Makhoul 1975,
    "Linear prediction: a tutorial review", Proc. IEEE 63(4); Childers 1978):
    at each stage the reflection coefficient minimizes the sum of forward and
    backward prediction-error energies, and the coefficient vector is updated
    by the Levinson step. Unlike autocorrelation LPC, no data window is
    required — the recursion operates on the raw frame, which avoids the
    pole-radius (bandwidth) bias a taper would introduce.

    Parameters
    ----------
    x : numpy.ndarray
        1-D real frame, at least ``order + 1`` samples.
    order : int
        Prediction order ``p``.

    Returns
    -------
    numpy.ndarray
        Coefficients ``a[0..p]`` with ``a[0] == 1`` of the prediction-error
        filter ``A(z) = 1 + a[1] z^-1 + ... + a[p] z^-p``, i.e. the model
        ``x[n] = -sum_i a[i] x[n-i] + e[n]``.

    Raises
    ------
    ValueError
        If the frame is too short for the requested order.
    """
    frame = np.asarray(x, dtype=np.float64)
    if frame.ndim != 1:
        raise ValueError(f"frame must be 1-D, got {frame.ndim}-D")
    if order < 1:
        raise ValueError(f"order must be >= 1, got {order}")
    if frame.size <= order:
        raise ValueError(f"frame of {frame.size} samples cannot support order {order}")

    a = np.array([1.0])
    ef = frame.copy()  # forward prediction error
    eb = frame.copy()  # backward prediction error
    for _ in range(order):
        f = ef[1:]
        b = eb[:-1]
        den = float(np.dot(f, f) + np.dot(b, b))
        if den <= 0.0:
            # Errors annihilated (e.g. an all-zero frame): the remaining
            # reflection coefficients are zero and the recursion is done.
            break
        k = -2.0 * float(np.dot(f, b)) / den
        a = np.concatenate([a, [0.0]]) + k * np.concatenate([[0.0], a[::-1]])
        ef = f + k * b
        eb = b + k * f
    if a.size < order + 1:
        a = np.concatenate([a, np.zeros(order + 1 - a.size)])
    return a


def _pole_candidates(a: np.ndarray, sample_rate_hz: float) -> list[tuple[float, float]]:
    """Formant candidates from the roots of the prediction polynomial.

    Each complex-conjugate root pair contributes one candidate from its
    upper-half-plane member: frequency ``f = angle * fs / (2*pi)`` and
    bandwidth ``B = -(fs/pi) * ln|r|``. A root estimated marginally outside
    the unit circle is reflected to ``1/|r|`` (the minimum-phase equivalent
    with the same magnitude response), so its bandwidth stays positive.

    Returns candidates sorted by ascending frequency.
    """
    roots = np.roots(a)
    candidates: list[tuple[float, float]] = []
    for root in roots:
        if root.imag <= 0.0:
            continue  # keep one member per conjugate pair; real roots model slope
        magnitude = abs(root)
        if magnitude < 1e-12:
            continue
        if magnitude > 1.0:
            magnitude = 1.0 / magnitude
        frequency = math.atan2(root.imag, root.real) * sample_rate_hz / (2.0 * math.pi)
        bandwidth = -(sample_rate_hz / math.pi) * math.log(magnitude)
        candidates.append((frequency, bandwidth))
    candidates.sort(key=lambda c: c[0])
    return candidates


def _filter_candidates(
    candidates: list[tuple[float, float]], ceiling_hz: float
) -> tuple[list[tuple[float, float]], int]:
    """Drop out-of-band and over-broad candidates.

    Returns the kept candidates and the count dropped for excessive
    bandwidth (reported upward: a true but very broad resonance would be
    discarded here, which is the documented trade-off of the cutoff).
    """
    kept: list[tuple[float, float]] = []
    dropped_wide = 0
    for frequency, bandwidth in candidates:
        if frequency < _MIN_FORMANT_HZ or frequency >= ceiling_hz:
            continue
        if bandwidth > _BANDWIDTH_CUTOFF_HZ:
            dropped_wide += 1
            continue
        kept.append((frequency, bandwidth))
    return kept, dropped_wide


def _enumerate_assignments(n_candidates: int, n_slots: int) -> list[tuple[int, ...]]:
    """All maximal order-preserving assignments of candidates to slots.

    An assignment maps each slot to a candidate index or ``-1`` (empty).
    Candidates and slots are both frequency-ordered, so admissible mappings
    are monotone; maximality (``min(n_candidates, n_slots)`` slots filled)
    keeps the state space small — at most ``C(max(m, k), min(m, k))``
    states, a few dozen for realistic orders.
    """
    if n_candidates == 0:
        return [tuple([-1] * n_slots)]
    if n_candidates >= n_slots:
        return [tuple(chosen) for chosen in combinations(range(n_candidates), n_slots)]
    assignments: list[tuple[int, ...]] = []
    for filled_slots in combinations(range(n_slots), n_candidates):
        assignment = [-1] * n_slots
        for candidate_index, slot in enumerate(filled_slots):
            assignment[slot] = candidate_index
        assignments.append(tuple(assignment))
    return assignments


def _local_cost(
    candidates: list[tuple[float, float]], assignment: tuple[int, ...], ref_hz: list[float]
) -> float:
    """Within-frame plausibility cost of one slot assignment."""
    cost = 0.0
    for slot, candidate_index in enumerate(assignment):
        if candidate_index < 0:
            cost += _W_MISS
            continue
        frequency, bandwidth = candidates[candidate_index]
        cost += _W_REF * abs(math.log2(frequency / ref_hz[slot]))
        cost += _W_BW * (bandwidth / frequency)
    return cost


def _transition_cost(
    prev_candidates: list[tuple[float, float]],
    prev_assignment: tuple[int, ...],
    cur_candidates: list[tuple[float, float]],
    cur_assignment: tuple[int, ...],
) -> float:
    """Frame-to-frame continuity cost between two slot assignments."""
    cost = 0.0
    for slot in range(len(cur_assignment)):
        prev_index = prev_assignment[slot]
        cur_index = cur_assignment[slot]
        if prev_index >= 0 and cur_index >= 0:
            ratio = cur_candidates[cur_index][0] / prev_candidates[prev_index][0]
            cost += _W_JUMP * abs(math.log2(ratio))
        elif (prev_index >= 0) != (cur_index >= 0):
            cost += _W_TOGGLE
    return cost


def _viterbi_tracks(
    frame_candidates: list[list[tuple[float, float]]], n_slots: int, ref_hz: list[float]
) -> list[list[tuple[float, float]]]:
    """Minimum-cost slot tracks across frames by dynamic programming.

    Returns, per slot, the list of ``(frequency, bandwidth)`` pairs from the
    frames in which the optimal path fills that slot.
    """
    n_frames = len(frame_candidates)
    states = [_enumerate_assignments(len(cands), n_slots) for cands in frame_candidates]
    local = [
        [_local_cost(frame_candidates[t], s, ref_hz) for s in states[t]] for t in range(n_frames)
    ]

    costs = list(local[0])
    backpointers: list[list[int]] = []
    for t in range(1, n_frames):
        new_costs: list[float] = []
        pointers: list[int] = []
        for j, cur_state in enumerate(states[t]):
            best_cost = math.inf
            best_prev = 0
            for i, prev_state in enumerate(states[t - 1]):
                candidate_cost = costs[i] + _transition_cost(
                    frame_candidates[t - 1], prev_state, frame_candidates[t], cur_state
                )
                if candidate_cost < best_cost:
                    best_cost = candidate_cost
                    best_prev = i
            new_costs.append(best_cost + local[t][j])
            pointers.append(best_prev)
        costs = new_costs
        backpointers.append(pointers)

    # Backtrack the optimal path.
    path = [0] * n_frames
    path[-1] = int(np.argmin(costs))
    for t in range(n_frames - 2, -1, -1):
        path[t] = backpointers[t][path[t + 1]]

    tracks: list[list[tuple[float, float]]] = [[] for _ in range(n_slots)]
    for t in range(n_frames):
        assignment = states[t][path[t]]
        for slot, candidate_index in enumerate(assignment):
            if candidate_index >= 0:
                tracks[slot].append(frame_candidates[t][candidate_index])
    return tracks


def _evidence_spectrum(
    emphasized: np.ndarray, sample_rate_hz: float, f0_hz: float | None
) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed dB spectral envelope of the analyzed audio.

    This is the signal-evidence curve for the prominence gate. With a known
    F0 the envelope is sampled at harmonic peaks (comb-proof: valleys are
    read off the harmonic grid, not the empty space between lines); without
    F0 a lightly smoothed Welch PSD is used.
    """
    segment = emphasized
    max_len = int(_EVIDENCE_MAX_SEGMENT_S * sample_rate_hz)
    if segment.size > max_len:
        start = (segment.size - max_len) // 2
        segment = segment[start : start + max_len]

    if f0_hz is not None:
        window = np.hanning(segment.size)
        spectrum = np.abs(np.fft.rfft(segment * window))
        freqs = np.fft.rfftfreq(segment.size, 1.0 / sample_rate_hz)
        points_f: list[float] = []
        points_db: list[float] = []
        k = 1
        while k * f0_hz < 0.995 * sample_rate_hz / 2.0:
            target = k * f0_hz
            lo = int(np.searchsorted(freqs, target - 0.35 * f0_hz))
            hi = int(np.searchsorted(freqs, target + 0.35 * f0_hz))
            if hi > lo:
                index = lo + int(np.argmax(spectrum[lo:hi]))
                amplitude = float(spectrum[index])
                if amplitude > 0.0:
                    points_f.append(float(freqs[index]))
                    points_db.append(20.0 * math.log10(amplitude))
            k += 1
        return np.array(points_f), np.array(points_db)

    freqs, psd = sps.welch(segment, fs=sample_rate_hz, nperseg=min(2048, segment.size))
    if freqs.size >= 3:
        bin_hz = float(freqs[1] - freqs[0])
        half_bins = max(1, round(_EVIDENCE_SMOOTH_HZ / bin_hz))
        kernel = np.ones(2 * half_bins + 1) / (2 * half_bins + 1)
        psd = np.convolve(psd, kernel, mode="same")
    return freqs, 10.0 * np.log10(np.maximum(psd, 1e-300))


def _slot_evidence(
    evidence_freqs: np.ndarray,
    evidence_db: np.ndarray,
    slot_hz: float,
    f0_hz: float | None,
    sample_rate_hz: float,
) -> tuple[float, float, bool] | None:
    """Spectral evidence for a candidate frequency.

    Measures the peak level within a band around ``slot_hz`` against the
    flanking valley minima and the evidence curve's global maximum.

    Returns
    -------
    tuple of (float, float, bool) or None
        ``(depth_below_global_max_db, prominence_db, both_sides_dipped)``:
        prominence is the peak minus the HIGHER of the two valley minima (a
        monotone slope therefore earns nothing); ``both_sides_dipped`` is
        whether two valleys exist and each dips ``_EVIDENCE_DIP_DB`` below
        the peak. ``None`` when peak or valleys are unmeasurable — absence
        of evidence, which the caller treats as failing the gate.
    """
    if evidence_freqs.size == 0:
        return None
    half = _EVIDENCE_PEAK_HALF_HZ if f0_hz is None else max(_EVIDENCE_PEAK_HALF_HZ, 0.75 * f0_hz)
    search = _EVIDENCE_SEARCH_HZ if f0_hz is None else max(_EVIDENCE_SEARCH_HZ, 2.5 * f0_hz)
    low_limit = _MIN_FORMANT_HZ
    high_limit = 0.995 * sample_rate_hz / 2.0

    peak_mask = np.abs(evidence_freqs - slot_hz) <= half
    if not np.any(peak_mask):
        return None
    peak = float(np.max(evidence_db[peak_mask]))

    valleys: list[float] = []
    left_mask = (evidence_freqs >= max(low_limit, slot_hz - search)) & (
        evidence_freqs < slot_hz - half
    )
    if np.any(left_mask):
        valleys.append(float(np.min(evidence_db[left_mask])))
    right_mask = (evidence_freqs > slot_hz + half) & (
        evidence_freqs <= min(high_limit, slot_hz + search)
    )
    if np.any(right_mask):
        valleys.append(float(np.min(evidence_db[right_mask])))
    if not valleys:
        return None
    prominence = peak - max(valleys)
    both_sides_dipped = len(valleys) == 2 and all(v <= peak - _EVIDENCE_DIP_DB for v in valleys)
    depth = float(np.max(evidence_db)) - peak
    return depth, prominence, both_sides_dipped


def _slot_estimates(
    track: list[tuple[float, float]], slot: int, n_frames: int
) -> tuple[ScalarEstimate, ScalarEstimate]:
    """Collapse one slot's track to (frequency, bandwidth) estimates.

    The median is used over frames because LPC candidate tracks have outlier
    failure modes (candidate swaps, spurious roots) that a mean would
    absorb. Confidence combines support (fraction of frames the slot is
    filled), stability (median absolute deviation relative to the median
    frequency), and a bandwidth discount: broad tracks are how spare LPC
    poles masquerade as formants, so they cannot earn an "ok" report.
    """
    n_filled = len(track)
    support = n_filled / n_frames if n_frames else 0.0
    if n_filled < _MIN_SLOT_FRAMES or support < _MIN_SLOT_SUPPORT:
        weak = inconclusive(
            "hz",
            _METHOD,
            f"formant slot {slot + 1}: insufficient stable track support",
            slot=slot + 1,
            n_frames_filled=n_filled,
            support=round(support, 4),
        )
        return weak, weak
    frequencies = np.array([f for f, _ in track])
    bandwidths = np.array([b for _, b in track])
    median_f = float(np.median(frequencies))
    median_b = float(np.median(bandwidths))
    spread = float(np.median(np.abs(frequencies - median_f))) / median_f
    bandwidth_discount = math.exp(
        -max(0.0, median_b - _BANDWIDTH_PENALTY_KNEE_HZ) / _BANDWIDTH_PENALTY_SCALE_HZ
    )
    confidence = float(np.clip(support * math.exp(-spread / 0.1) * bandwidth_discount, 0.0, 1.0))
    if spread > _MAX_SLOT_SPREAD or confidence < _MIN_SLOT_CONFIDENCE:
        weak = inconclusive(
            "hz",
            _METHOD,
            f"formant slot {slot + 1}: track unstable or too weak to trust",
            slot=slot + 1,
            n_frames_filled=n_filled,
            support=round(support, 4),
            relative_spread=round(spread, 4),
            median_bandwidth_hz=round(median_b, 2),
            confidence_score=round(confidence, 4),
        )
        return weak, weak
    shared_details: dict[str, float | int | str] = {
        "slot": slot + 1,
        "n_frames_filled": n_filled,
        "support": round(support, 4),
        "relative_spread": round(spread, 4),
    }
    frequency_estimate = ScalarEstimate(
        value=median_f,
        unit="hz",
        confidence=confidence,
        status="ok",
        method=_METHOD,
        details=dict(shared_details),
    )
    bandwidth_estimate = ScalarEstimate(
        value=median_b,
        unit="hz",
        confidence=float(np.clip(0.5 * confidence, 0.0, 1.0)),
        method=_METHOD,
        status="ok",
        details={**shared_details, "note": "LPC bandwidths are rough; sanity only"},
    )
    return frequency_estimate, bandwidth_estimate


def _uniform_result(
    n_formants: int, status: Status, reason: str, details: dict[str, float | int | str]
) -> FormantsResult:
    """A result whose every slot shares one non-ok status (silence, etc.)."""
    if status == "failed":
        slot = ScalarEstimate(
            value=None,
            unit="hz",
            confidence=0.0,
            status="failed",
            method=_METHOD,
            details={"reason": reason},
        )
    else:
        slot = inconclusive("hz", _METHOD, reason)
    slots = tuple(slot for _ in range(n_formants))
    return FormantsResult(
        frequencies=slots,
        bandwidths=slots,
        status=status,
        details={"reason": reason, **details},
    )


def estimate_formants(
    x: np.ndarray,
    sample_rate_hz: int,
    *,
    n_formants: int = 5,
    ceiling_hz: float = 5500.0,
    f0_hz: float | None = None,
) -> FormantsResult:
    """Estimate formant frequencies and bandwidths from audio alone.

    Parameters
    ----------
    x : numpy.ndarray
        1-D float signal. Not modified.
    sample_rate_hz : int
        Sample rate in Hz.
    n_formants : int, optional
        Number of formant slots to report, by default 5. The LPC order is
        ``2 * n_formants + 6``: one pole pair per formant plus three spare
        pairs — the classic choice is one spare pair for source slope
        (Markel & Gray 1976); two more are used here so residual source
        shape and the pre-emphasis zero cannot pull the formant poles (see
        the module constants).
    ceiling_hz : float, optional
        Highest admissible formant frequency, by default 5500 Hz (the Praat
        convention for an adult female-range analysis). The signal is
        resampled to ``2 * ceiling_hz`` before analysis.
    f0_hz : float or None, optional
        Externally supplied fundamental, used only to stretch the analysis
        frame to at least three periods for low-pitched signals. The
        estimator never computes F0 itself.

    Returns
    -------
    FormantsResult
        Ascending per-slot estimates; unsupported slots are inconclusive.

    Raises
    ------
    ValueError
        For malformed arguments only (wrong shapes, non-positive rates,
        impossible ceilings). Hard signals — silence, noise, too-short
        input — yield inconclusive results, never exceptions.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"x must be 1-D, got {arr.ndim}-D")
    if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int):
        raise ValueError(f"sample_rate_hz must be an int, got {type(sample_rate_hz).__name__}")
    if sample_rate_hz <= 0:
        raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz}")
    if isinstance(n_formants, bool) or not isinstance(n_formants, int):
        raise ValueError(f"n_formants must be an int, got {type(n_formants).__name__}")
    if not 1 <= n_formants <= 9:
        raise ValueError(f"n_formants must be in [1, 9], got {n_formants}")
    if not math.isfinite(ceiling_hz) or not 100.0 < ceiling_hz <= sample_rate_hz / 2.0:
        raise ValueError(
            f"ceiling_hz must be in (100, sample_rate_hz/2], got {ceiling_hz!r} "
            f"at fs={sample_rate_hz}"
        )
    if f0_hz is not None and (not math.isfinite(f0_hz) or f0_hz <= 0.0):
        raise ValueError(f"f0_hz must be a positive finite number or None, got {f0_hz!r}")

    order = 2 * n_formants + 2 * _EXTRA_POLE_PAIRS
    base_details: dict[str, float | int | str] = {
        "ceiling_hz": float(ceiling_hz),
        "lpc_order": order,
        "pole_note": "LPC roots estimate pole parameters; peaks are not forced onto poles",
    }

    if arr.size == 0:
        return _uniform_result(n_formants, "inconclusive", "empty signal", base_details)
    if not np.all(np.isfinite(arr)):
        return _uniform_result(n_formants, "failed", "non-finite samples", base_details)
    if float(np.max(np.abs(arr))) == 0.0:
        return _uniform_result(n_formants, "inconclusive", "silent signal", base_details)

    # --- Front end: resample, pre-emphasize, frame. -------------------------
    work, fs2 = _resample_to_target(arr - float(np.mean(arr)), sample_rate_hz, 2.0 * ceiling_hz)
    coefficient = _PRE_EMPHASIS_COEFFICIENT
    emphasized = np.concatenate(
        ([work[0] * (1.0 - coefficient)], work[1:] - coefficient * work[:-1])
    )
    base_details.update(
        {
            "resampled_rate_hz": round(fs2, 3),
            "pre_emphasis_coefficient": coefficient,
        }
    )

    frame_s = _FRAME_S if f0_hz is None else max(_FRAME_S, 3.0 / f0_hz)
    frame_len = round(fs2 * frame_s)
    hop = max(1, round(fs2 * _HOP_S))
    if emphasized.size < frame_len or frame_len <= 3 * order:
        return _uniform_result(
            n_formants, "inconclusive", "signal too short for framing", base_details
        )

    starts = range(0, emphasized.size - frame_len + 1, hop)
    frames = [emphasized[s : s + frame_len] for s in starts]
    frame_rms = np.array([math.sqrt(float(np.mean(np.square(f)))) for f in frames])
    gate = max(1e-9, _ENERGY_GATE_REL * float(frame_rms.max()))
    active = [f for f, r in zip(frames, frame_rms, strict=True) if r >= gate]
    if not active:
        return _uniform_result(
            n_formants, "inconclusive", "no frames above energy gate", base_details
        )

    # --- Burg LPC and candidate extraction per frame. -----------------------
    frame_candidates: list[list[tuple[float, float]]] = []
    dropped_wide_total = 0
    for frame in active:
        a = _burg_lpc(frame - float(np.mean(frame)), order)
        kept, dropped_wide = _filter_candidates(_pole_candidates(a, fs2), ceiling_hz)
        dropped_wide_total += dropped_wide
        frame_candidates.append(kept)

    # --- Viterbi tracking and per-slot aggregation. -------------------------
    # Nominal slot frequencies evenly partition [0, ceiling] — the standard
    # reference pattern (for 5 slots at 5500 Hz: 550, 1650, ..., 4950 Hz).
    ref_hz = [(2 * k + 1) * ceiling_hz / (2 * n_formants) for k in range(n_formants)]
    tracks = _viterbi_tracks(frame_candidates, n_formants, ref_hz)

    n_frames = len(frame_candidates)
    frequencies: list[ScalarEstimate] = []
    bandwidths: list[ScalarEstimate] = []
    for slot in range(n_formants):
        frequency_estimate, bandwidth_estimate = _slot_estimates(tracks[slot], slot, n_frames)
        frequencies.append(frequency_estimate)
        bandwidths.append(bandwidth_estimate)

    # --- Signal-evidence gate (see the _EVIDENCE_* constants) ---------------
    # A stable track is evidence about the estimator; a spectral peak is
    # evidence about the signal. Every "ok" slot must show one.
    evidence_freqs, evidence_db = _evidence_spectrum(emphasized, fs2, f0_hz)
    for slot in range(n_formants):
        estimate = frequencies[slot]
        if estimate.status != "ok":
            continue
        assert estimate.value is not None
        evidence = _slot_evidence(evidence_freqs, evidence_db, estimate.value, f0_hz, fs2)
        near_ceiling = estimate.value >= ceiling_hz - _EVIDENCE_CEILING_GUARD_HZ
        supported = False
        if evidence is not None:
            depth, prominence, both_sides_dipped = evidence
            if depth <= _EVIDENCE_DYNAMIC_RANGE_DB:
                if near_ceiling:
                    supported = prominence >= _EVIDENCE_CEILING_MARGIN_DB
                else:
                    supported = prominence >= _EVIDENCE_MARGIN_DB or (
                        prominence >= _EVIDENCE_WEAK_MARGIN_DB and both_sides_dipped
                    )
        if not supported:
            diagnostics: dict[str, float | int | str] = {
                "slot": slot + 1,
                "candidate_hz": round(estimate.value, 2),
            }
            if evidence is None:
                diagnostics["prominence_db"] = "unmeasurable"
            else:
                diagnostics["prominence_db"] = round(evidence[1], 2)
                diagnostics["depth_below_max_db"] = round(evidence[0], 2)
            weak = inconclusive(
                "hz",
                _METHOD,
                f"formant slot {slot + 1}: no spectral prominence at candidate frequency",
                **diagnostics,
            )
            frequencies[slot] = weak
            bandwidths[slot] = weak
        else:
            assert evidence is not None  # supported implies evidence
            frequencies[slot] = replace(
                estimate, details={**estimate.details, "prominence_db": round(evidence[1], 2)}
            )

    # Enforce strict ascent among ok slots: an ok slot at or below its ok
    # predecessor contradicts the strictly-ascending pole contract, so the
    # later slot is demoted rather than reported as a confident value.
    previous_ok: float | None = None
    for slot in range(n_formants):
        estimate = frequencies[slot]
        if estimate.status != "ok":
            continue
        assert estimate.value is not None
        if previous_ok is not None and estimate.value <= previous_ok:
            weak = inconclusive(
                "hz",
                _METHOD,
                f"formant slot {slot + 1}: ordering violation against slot below",
                slot=slot + 1,
                candidate_hz=round(estimate.value, 3),
            )
            frequencies[slot] = weak
            bandwidths[slot] = weak
        else:
            previous_ok = estimate.value

    base_details.update(
        {
            "n_frames_analyzed": n_frames,
            "n_candidates_dropped_wide": dropped_wide_total,
            "bandwidth_cutoff_hz": _BANDWIDTH_CUTOFF_HZ,
        }
    )
    status: Status = "ok" if all(e.status == "ok" for e in frequencies) else "inconclusive"
    return FormantsResult(
        frequencies=tuple(frequencies),
        bandwidths=tuple(bandwidths),
        status=status,
        details=base_details,
    )
