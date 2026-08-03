"""Residual-source spectral-tilt estimation.

Blind tilt measurement from a final waveform faces a hard confound: the
observable spectrum is source spectrum x vocal-tract resonances x any extra
low-pass tilt, and only the product is observable. This estimator follows
the classical inverse-filtering route (Markel & Gray 1976; Alku's iterative
adaptive inverse filtering family): whiten the *formant structure* with an
LPC fit of the signal itself and read the tilt from the residual's spectral
envelope.

Construction, and how it cancels confounds as far as a blind method can:

1. Burg LPC is fitted on a pre-emphasized copy (so its poles chase formant
   peaks rather than global slope).
2. The inverse filtering is applied in the envelope domain: the spectral
   envelope of the *original* signal is sampled (harmonic amplitudes when
   F0 is known, a smoothed periodogram otherwise) and the dB magnitude
   response of each LPC pole pair is subtracted with a smooth weight
   ``w(B) = 1 / (1 + (B / 400 Hz)^4)``. Sharp pairs (formant peaks) are
   fully removed; broad pairs and real poles — where LPC parks spectral
   *slope*, including the tilt being measured — are left in place. This is
   numerically identical to filtering with the zero-phase inverse of the
   sharp pole pairs, but the smooth weight makes the whole pipeline a
   continuous function of the input: no hard bandwidth threshold can flip a
   pole in or out of the inverse filter between two nearly identical
   signals.
3. Because the pipeline is fixed, whatever rolloff the un-tilted source
   contributes appears as a near-constant offset in the fitted attenuation
   and cancels in differences between signals.

The corrected envelope is fitted over 300 Hz - 4.5 kHz with a single-
parameter member of the one-pole low-pass family,

    ``L(f) = -10 * beta * log10(1 + (f / fc)^2)``,  ``beta = 1.5`` (fixed),

i.e. a pole of fixed fractional order with cutoff ``fc`` as the only free
parameter. The plain one-pole member (``beta = 1``) saturates: its maximum
possible fall across the fit band (~22 dB) is regularly exceeded by the
composite envelope (source rolloff + inverse-filter leftovers + extra
tilt), which pins ``fc`` at the search bound and destroys difference
linearity; ``beta = 1.5`` keeps the ``fc``-to-attenuation map well
conditioned over the contract's tilt range. The reported value is the
model's attenuation at 3 kHz relative to DC,
``10 * beta * log10(1 + (3000 / fc)^2)`` in dB (positive = more
high-frequency loss).

Honest claim (part of the public contract): the absolute number is an
estimator-dependent *proxy* — the source's own rolloff biases it by a
roughly constant offset. The calibrated properties are monotonicity in the
true extra tilt and approximate linearity in tilt *differences* between
signals analyzed with this same pipeline; beyond roughly 25 dB of extra
tilt the estimate stays monotone but compresses. Confidence is capped
accordingly and the fit residual is recorded in the details.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import signal as sps
from scipy.optimize import minimize_scalar

from .formants import _burg_lpc, _resample_to_target
from .result import ScalarEstimate, inconclusive

__all__ = ["residual_tilt_db_at_3khz"]

_METHOD = "tilt-residual-onepole-v1"

#: Working band: analysis runs at 2 x 5500 Hz, matching the formant front
#: end, so the fit band sits safely below Nyquist.
_CEILING_HZ = 5500.0

#: LPC order for formant whitening: one pole pair per formant for up to
#: five formants plus one pair for slope (the classic 2 * 5 + 2; Markel &
#: Gray 1976). Kept at the classic order here — the spare pairs of the
#: formant tracker are not wanted, because spare pairs sharp enough to pass
#: the removal weight would subtract genuine tilt from the envelope.
_LPC_ORDER = 12

#: Pre-emphasis for the LPC fit only (Praat-style "from 50 Hz" at the
#: working rate). The envelope itself is measured on the original signal,
#: so this coefficient never touches the reported tilt directly.
_PRE_EMPHASIS_TURNOVER_HZ = 50.0

#: Smooth pole-removal weight ``w(B) = 1 / (1 + (B / knee)^power)``:
#: ~1 for sharp formant pairs, ~0 for broad slope/tilt pairs, with a soft
#: transition so the pipeline stays continuous in the input.
_REMOVAL_KNEE_HZ = 400.0
_REMOVAL_POWER = 4

#: Poles below this frequency model DC/source behavior, never a formant
#: peak worth whitening.
_ROOT_MIN_HZ = 90.0

#: Fit band and reference frequency of the reported attenuation. The top
#: stays below the working Nyquist and below the region where whitening of
#: near-ceiling resonances is least reliable.
_FIT_LOW_HZ = 300.0
_FIT_HIGH_HZ = 4500.0
_REF_HZ = 3000.0

#: Fixed slope exponent of the fitted one-pole-family law (see module
#: docstring for why the plain ``beta = 1`` member is unusable here).
_MODEL_BETA = 1.5

#: Search range for the model cutoff, in log10 Hz. The lower bound (20 Hz)
#: admits attenuations beyond 60 dB at 3 kHz for ``beta = 1.5``; the upper
#: bound (1 MHz) represents "no measurable tilt".
_LOG_FC_BOUNDS = (math.log10(20.0), 6.0)

#: Segment cap: tilt is a stationary property here, and 1.5 s of signal
#: bounds the FFT cost while leaving dense harmonic sampling.
_MAX_SEGMENT_S = 1.5
_MIN_SEGMENT_S = 0.15

#: Voicing gate used only when no F0 is supplied: the normalized
#: autocorrelation must peak at least this high somewhere in the 50-500 Hz
#: lag range for the signal to count as voiced.
_MIN_PERIODICITY = 0.25

# --- Honesty gates (envelope support, fit quality, saturation) --------------

#: An envelope point only counts as evidence if it stands above the local
#: leakage/noise floor by this margin. For the harmonic path the floor is
#: the inter-harmonic median next to each harmonic; for the Welch path it
#: is the median level just above the fit band (where a band-limited signal
#: has only floor). Points at the floor measure the floor, not the source.
_FLOOR_MARGIN_HARMONICS_DB = 10.0
_FLOOR_MARGIN_WELCH_DB = 6.0

#: Floor-estimation region for the Welch path (above the fit band, below
#: the resampler rolloff).
_WELCH_FLOOR_LOW_HZ = 4600.0
_WELCH_FLOOR_HIGH_FRACTION = 0.96  # of Nyquist

#: Supported envelope points must reach at least this frequency: the value
#: reported is attenuation AT 3 kHz, and a fit whose supported band ends
#: below ~3.5 kHz would extrapolate the reference point from one side.
_MIN_COVERAGE_HZ = 3500.0

#: Fits worse than this RMS mean the one-pole family does not describe the
#: envelope; the number would be a fit artifact. The Welch path is allowed
#: more residual because its band-averaged levels retain formant-peak
#: structure that the point-wise pole correction cannot fully match — a
#: known cost of not having F0, not a sign of a wrong tilt.
_MAX_FIT_RMS_DB = {"harmonics": 6.0, "welch": 15.0}

#: The fit band must carry a non-negligible share of the signal's spectral
#: power. A voiced source per the contract (F0 50-500 Hz, harmonics through
#: the band, tilt at most ~40 dB at 3 kHz) keeps far more than this
#: fraction of its power in 300-4500 Hz; a pure tone below the band leaves
#: only window leakage there (measured share ~1e-8), and fitting leakage
#: yields a dtype-dependent artifact.
_MIN_BAND_POWER_SHARE = 1e-5

#: A fitted cutoff within this many decades of either search bound is
#: saturated: the true optimum lies at or beyond the bound, so the reported
#: attenuation would be the cap, not a measurement.
_BOUND_GUARD_DECADES = 0.05


def _autocorrelation_peak(segment: np.ndarray, sample_rate_hz: float) -> float:
    """Peak of the normalized autocorrelation over 50-500 Hz lags."""
    z = segment - float(np.mean(segment))
    n = int(2 ** math.ceil(math.log2(2 * z.size)))
    spectrum = np.fft.rfft(z, n)
    acf = np.fft.irfft(spectrum * np.conj(spectrum), n)[: z.size]
    if acf[0] <= 0.0:
        return 0.0
    lag_min = max(2, int(sample_rate_hz / 500.0))
    lag_max = min(z.size - 1, int(math.ceil(sample_rate_hz / 50.0)))
    if lag_max <= lag_min:
        return 0.0
    return float(np.max(acf[lag_min : lag_max + 1]) / acf[0])


def _harmonic_levels(
    x: np.ndarray, sample_rate_hz: float, f0_hz: float
) -> tuple[np.ndarray, np.ndarray, int]:
    """Floor-gated envelope samples at harmonics of ``f0_hz`` in the fit band.

    Uses a single Hann-windowed FFT over the whole segment; each harmonic's
    amplitude is the magnitude maximum within +/- 0.35 * f0 of the nominal
    harmonic frequency (tolerating small F0 error), and the abscissa is the
    frequency of that maximum bin. A harmonic is kept only if it exceeds the
    adjacent inter-harmonic floor (median level around the midpoints at
    +/- 0.5 * f0) by ``_FLOOR_MARGIN_HARMONICS_DB`` — otherwise it measures
    window leakage or the noise floor, not the source.

    Returns ``(freqs, levels_db, n_dropped_at_floor)``.
    """
    window = np.hanning(x.size)
    spectrum = np.abs(np.fft.rfft(x * window))
    freqs = np.fft.rfftfreq(x.size, 1.0 / sample_rate_hz)

    def _band_stat(center: float, half: float, reduce_max: bool) -> float | None:
        lo = int(np.searchsorted(freqs, center - half))
        hi = int(np.searchsorted(freqs, center + half))
        if hi <= lo:
            return None
        values = spectrum[lo:hi]
        return float(np.max(values)) if reduce_max else float(np.median(values))

    points_f: list[float] = []
    points_db: list[float] = []
    n_dropped = 0
    for k in range(1, int(_FIT_HIGH_HZ / f0_hz) + 1):
        target = k * f0_hz
        if not _FIT_LOW_HZ <= target <= _FIT_HIGH_HZ:
            continue
        lo = int(np.searchsorted(freqs, target - 0.35 * f0_hz))
        hi = int(np.searchsorted(freqs, target + 0.35 * f0_hz))
        if hi <= lo:
            continue
        index = lo + int(np.argmax(spectrum[lo:hi]))
        amplitude = float(spectrum[index])
        if amplitude <= 0.0:
            n_dropped += 1
            continue
        floors = [
            f
            for f in (
                _band_stat(target - 0.5 * f0_hz, 0.15 * f0_hz, reduce_max=False),
                _band_stat(target + 0.5 * f0_hz, 0.15 * f0_hz, reduce_max=False),
            )
            if f is not None and f > 0.0
        ]
        if floors:
            floor_db = 20.0 * math.log10(max(floors))
            if 20.0 * math.log10(amplitude) < floor_db + _FLOOR_MARGIN_HARMONICS_DB:
                n_dropped += 1
                continue
        points_f.append(float(freqs[index]))
        points_db.append(20.0 * math.log10(amplitude))
    return np.array(points_f), np.array(points_db), n_dropped


def _welch_levels(
    x: np.ndarray, sample_rate_hz: float
) -> tuple[np.ndarray, np.ndarray, int]:
    """Floor-gated envelope samples from a smoothed periodogram (no F0).

    Welch PSD, then band-averaged levels at 25 log-spaced centers across the
    fit band (each band spans +/- 1/12 octave). The floor is estimated as
    the median level in the region above the fit band (where a band-limited
    or line signal has only floor); points not exceeding it by
    ``_FLOOR_MARGIN_WELCH_DB`` are dropped. If the floor region does not
    exist at this rate, no gating is applied.

    Returns ``(freqs, levels_db, n_dropped_at_floor)``.
    """
    nperseg = min(4096, max(256, x.size // 4))
    freqs, psd = sps.welch(x, fs=sample_rate_hz, nperseg=nperseg)

    floor_db: float | None = None
    floor_mask = (freqs >= _WELCH_FLOOR_LOW_HZ) & (
        freqs <= _WELCH_FLOOR_HIGH_FRACTION * sample_rate_hz / 2.0
    )
    if np.any(floor_mask):
        floor_power = float(np.median(psd[floor_mask]))
        if floor_power > 0.0:
            floor_db = 10.0 * math.log10(floor_power)

    centers = np.geomspace(_FIT_LOW_HZ, _FIT_HIGH_HZ, 25)
    points_f: list[float] = []
    points_db: list[float] = []
    n_dropped = 0
    for center in centers:
        mask = (freqs >= center * 2 ** (-1 / 12)) & (freqs <= center * 2 ** (1 / 12))
        if not np.any(mask):
            continue
        power = float(np.mean(psd[mask]))
        if power <= 0.0:
            n_dropped += 1
            continue
        level_db = 10.0 * math.log10(power)
        if floor_db is not None and level_db < floor_db + _FLOOR_MARGIN_WELCH_DB:
            n_dropped += 1
            continue
        points_f.append(float(center))
        points_db.append(level_db)
    return np.array(points_f), np.array(points_db), n_dropped


def _formant_envelope_correction(
    emphasized: np.ndarray, sample_rate_hz: float, freqs: np.ndarray
) -> tuple[np.ndarray, float]:
    """dB correction removing formant-like LPC pole pairs at ``freqs``.

    Fits Burg LPC on the pre-emphasized segment and accumulates, for each
    complex pole pair, its dB magnitude response weighted by the smooth
    removal weight (module docstring, step 2). Subtracting the returned
    correction from an envelope equals sampling the envelope of the signal
    filtered by the zero-phase inverse of the (soft-selected) formant
    pairs.

    Returns the correction and the summed removal weight (an effective
    count of pairs whitened, recorded as a diagnostic).
    """
    a = _burg_lpc(emphasized, _LPC_ORDER)
    z = np.exp(-2j * math.pi * freqs / sample_rate_hz)
    correction = np.zeros_like(freqs)
    total_weight = 0.0
    for root in np.roots(a):
        if root.imag <= 0.0:
            continue  # one member per conjugate pair; real roots model slope
        magnitude = abs(root)
        if magnitude < 1e-12:
            continue
        if magnitude > 1.0:
            # Reflect a marginally unstable estimate to its minimum-phase
            # equivalent (same magnitude response, positive bandwidth).
            root = root / (magnitude * magnitude)
            magnitude = 1.0 / magnitude
        frequency = math.atan2(root.imag, root.real) * sample_rate_hz / (2.0 * math.pi)
        if not _ROOT_MIN_HZ <= frequency < 0.99 * sample_rate_hz / 2.0:
            continue
        bandwidth = -(sample_rate_hz / math.pi) * math.log(magnitude)
        weight = 1.0 / (1.0 + (bandwidth / _REMOVAL_KNEE_HZ) ** _REMOVAL_POWER)
        pair_response_db = -20.0 * np.log10(np.abs((1.0 - root * z) * (1.0 - np.conj(root) * z)))
        correction += weight * pair_response_db
        total_weight += weight
    return correction, total_weight


def _fit_tilt_model(freqs: np.ndarray, levels_db: np.ndarray) -> tuple[float, float, float]:
    """Least-squares fit of ``C + L(f)`` (module docstring model).

    The offset ``C`` is profiled out in closed form (mean of the residual),
    leaving a smooth one-parameter problem in ``log10(fc)`` solved by
    bounded scalar minimization.

    Returns ``(fc_hz, attenuation_at_3khz_db, fit_rms_db)``.
    """

    def sse(log_fc: float) -> float:
        fc = 10.0**log_fc
        model = -10.0 * _MODEL_BETA * np.log10(1.0 + np.square(freqs / fc))
        residual = levels_db - model
        residual = residual - float(np.mean(residual))
        return float(np.dot(residual, residual))

    result = minimize_scalar(sse, bounds=_LOG_FC_BOUNDS, method="bounded")
    fc = 10.0 ** float(result.x)
    attenuation = 10.0 * _MODEL_BETA * math.log10(1.0 + (_REF_HZ / fc) ** 2)
    rms = math.sqrt(float(result.fun) / freqs.size)
    return fc, attenuation, rms


def residual_tilt_db_at_3khz(
    x: np.ndarray, sample_rate_hz: int, *, f0_hz: float | None = None
) -> ScalarEstimate:
    """Estimate extra low-pass spectral tilt as attenuation at 3 kHz.

    Parameters
    ----------
    x : numpy.ndarray
        1-D float signal. Not modified.
    sample_rate_hz : int
        Sample rate in Hz; must cover the fit band (at least 9000 Hz).
    f0_hz : float or None, optional
        Externally supplied fundamental. When given, the spectral envelope
        is sampled at harmonic frequencies (robust for line spectra); when
        absent, a smoothed Welch periodogram is used and a periodicity gate
        rejects unvoiced input.

    Returns
    -------
    ScalarEstimate
        Unit ``"db"``: the fitted model's attenuation at 3 kHz relative to
        DC (positive = more high-frequency loss). Absolute values are a
        proxy; differences between signals analyzed with this pipeline are
        the calibrated quantity (see module docstring). Silence, unvoiced,
        or too-short input yields ``inconclusive``.

    Raises
    ------
    ValueError
        For malformed arguments only, never for hard signals.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"x must be 1-D, got {arr.ndim}-D")
    if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int):
        raise ValueError(f"sample_rate_hz must be an int, got {type(sample_rate_hz).__name__}")
    if sample_rate_hz <= 0:
        raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz}")
    if sample_rate_hz < 2 * _FIT_HIGH_HZ:
        raise ValueError(
            f"sample_rate_hz must be at least {int(2 * _FIT_HIGH_HZ)} Hz to cover the "
            f"{_FIT_LOW_HZ:.0f}-{_FIT_HIGH_HZ:.0f} Hz fit band, got {sample_rate_hz}"
        )
    if f0_hz is not None and (not math.isfinite(f0_hz) or f0_hz <= 0.0):
        raise ValueError(f"f0_hz must be a positive finite number or None, got {f0_hz!r}")

    if arr.size == 0:
        return inconclusive("db", _METHOD, "empty signal")
    if not np.all(np.isfinite(arr)):
        return ScalarEstimate(
            value=None,
            unit="db",
            confidence=0.0,
            status="failed",
            method=_METHOD,
            details={"reason": "non-finite samples"},
        )
    if float(np.max(np.abs(arr))) == 0.0:
        return inconclusive("db", _METHOD, "silent signal")

    work, fs2 = _resample_to_target(arr - float(np.mean(arr)), sample_rate_hz, 2.0 * _CEILING_HZ)
    if work.size < int(_MIN_SEGMENT_S * fs2):
        return inconclusive("db", _METHOD, "signal too short for tilt analysis")

    # Central segment, capped: tilt is stationary in this signal domain and
    # the edges carry onset/offset transients.
    max_len = int(_MAX_SEGMENT_S * fs2)
    if work.size > max_len:
        start = (work.size - max_len) // 2
        work = work[start : start + max_len]
    if float(np.max(np.abs(work))) == 0.0:
        return inconclusive("db", _METHOD, "analyzed segment is silent")

    if f0_hz is None:
        periodicity = _autocorrelation_peak(work, fs2)
        if periodicity < _MIN_PERIODICITY:
            return inconclusive(
                "db",
                _METHOD,
                "no periodicity in 50-500 Hz range; tilt is defined for the voiced source",
                periodicity=round(periodicity, 4),
            )

    fc_bounds_details: dict[str, float] = {
        "fc_search_low_hz": round(10.0 ** _LOG_FC_BOUNDS[0], 3),
        "fc_search_high_hz": round(10.0 ** _LOG_FC_BOUNDS[1], 3),
    }

    # The fit band must actually contain signal, not just window leakage
    # from strong content below it (see _MIN_BAND_POWER_SHARE).
    power_spectrum = np.square(np.abs(np.fft.rfft(work)))
    power_freqs = np.fft.rfftfreq(work.size, 1.0 / fs2)
    total_mask = (power_freqs >= 50.0) & (power_freqs <= 0.98 * fs2 / 2.0)
    band_mask = (power_freqs >= _FIT_LOW_HZ) & (power_freqs <= _FIT_HIGH_HZ)
    total_power = float(np.sum(power_spectrum[total_mask]))
    band_share = float(np.sum(power_spectrum[band_mask])) / total_power if total_power else 0.0
    if band_share < _MIN_BAND_POWER_SHARE:
        return inconclusive(
            "db",
            _METHOD,
            f"fit band {_FIT_LOW_HZ:.0f}-{_FIT_HIGH_HZ:.0f} Hz carries a negligible share "
            "of signal power; any envelope there is leakage or noise floor",
            band_power_share=band_share,
            **fc_bounds_details,
        )

    # Envelope of the ORIGINAL signal (pre-emphasis never touches it).
    if f0_hz is not None:
        freqs, levels_db, n_dropped_floor = _harmonic_levels(work, fs2, f0_hz)
        spectrum_method = "harmonics"
    else:
        freqs, levels_db, n_dropped_floor = _welch_levels(work, fs2)
        spectrum_method = "welch"
    max_supported_hz = float(freqs.max()) if freqs.size else 0.0
    if freqs.size < 6 or max_supported_hz < _MIN_COVERAGE_HZ:
        return inconclusive(
            "db",
            _METHOD,
            "envelope support insufficient: too few points above the noise floor, "
            f"or supported band ends below {_MIN_COVERAGE_HZ:.0f} Hz",
            n_points=int(freqs.size),
            n_points_dropped_at_floor=n_dropped_floor,
            max_supported_hz=round(max_supported_hz, 2),
            spectrum=spectrum_method,
            **fc_bounds_details,
        )

    # Whiten formant structure only; slope/tilt poles stay (module note).
    coefficient = math.exp(-2.0 * math.pi * _PRE_EMPHASIS_TURNOVER_HZ / fs2)
    emphasized = np.concatenate(
        ([work[0] * (1.0 - coefficient)], work[1:] - coefficient * work[:-1])
    )
    correction, removed_weight = _formant_envelope_correction(emphasized, fs2, freqs)
    whitened_db = levels_db - correction

    fc, attenuation, fit_rms = _fit_tilt_model(freqs, whitened_db)

    # A cutoff at (or hugging) a search bound is not a measurement: the
    # optimizer ran out of range, and the reported attenuation would be the
    # cap. Likewise a fit the model family cannot describe.
    log_fc = math.log10(fc)
    if (
        log_fc <= _LOG_FC_BOUNDS[0] + _BOUND_GUARD_DECADES
        or log_fc >= _LOG_FC_BOUNDS[1] - _BOUND_GUARD_DECADES
    ):
        return inconclusive(
            "db",
            _METHOD,
            "fitted cutoff saturated at a search bound; attenuation would be the cap",
            fc_hz=round(fc, 3),
            saturated_attenuation_db=round(attenuation, 2),
            fit_rms_db=round(fit_rms, 4),
            n_points=int(freqs.size),
            spectrum=spectrum_method,
            **fc_bounds_details,
        )
    max_fit_rms = _MAX_FIT_RMS_DB[spectrum_method]
    if fit_rms > max_fit_rms:
        return inconclusive(
            "db",
            _METHOD,
            f"fit residual {fit_rms:.2f} dB exceeds {max_fit_rms:.0f} dB: the one-pole "
            "family does not describe this envelope",
            fc_hz=round(fc, 3),
            fit_rms_db=round(fit_rms, 4),
            n_points=int(freqs.size),
            spectrum=spectrum_method,
            **fc_bounds_details,
        )

    # Confidence: capped at 0.85 because the absolute value is a proxy (the
    # source's own rolloff is a near-constant additive bias); within the cap
    # it decays with the fit residual.
    confidence = float(np.clip(0.85 / (1.0 + (fit_rms / 3.0) ** 2), 0.0, 0.85))
    return ScalarEstimate(
        value=float(attenuation),
        unit="db",
        confidence=confidence,
        status="ok",
        method=_METHOD,
        details={
            "model": "L(f) = -10*beta*log10(1 + (f/fc)^2), beta = 1.5",
            "fc_hz": round(fc, 3),
            "fit_rms_db": round(fit_rms, 4),
            "n_points": int(freqs.size),
            "n_points_dropped_at_floor": n_dropped_floor,
            "fit_band_low_hz": _FIT_LOW_HZ,
            "fit_band_high_hz": _FIT_HIGH_HZ,
            "spectrum": spectrum_method,
            "formant_pairs_removed_effective": round(removed_weight, 3),
            **fc_bounds_details,
            "claim": (
                "absolute value is a proxy; monotone in true extra tilt, "
                "approximately linear in tilt differences, compressive above ~25 dB"
            ),
        },
    )
