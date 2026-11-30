"""Decimator conformance suite and the oversampling convergence study.

Covers model-v1 §15 and ADR-003 for the pinned Kaiser FIR decimators at the frozen
oversampling factors. Reference behaviour is derived independently in this module — a
direct DFT written here, analytic waveforms, ``numpy.convolve`` as an outside referee for
the §15.4 convolution, and this module's own SHA-256 hashing of the pinned artifacts.
No reference quantity is computed by the production code under test.

Convergence-study design (model-v1 §15.5, plan §11.7, ADR-003)
--------------------------------------------------------------
The test waveform is a KLGLOTT88-style glottal pulse train ``u(phi) = (27/4)(x^2 - x^3)``
at high F0 and small open quotient — a periodic train of narrow asymmetric pulses whose
closure is the hard event: the slope jumps from ``-27/4 * f0/OQ`` to zero in zero time,
which is precisely what a glottal closure looks like to the sampler in this model
(model-v1 §7.2). The waveform is defined once in continuous time and sampled analytically
at each of 4x, 8x, and 16x; time alignment between factors is inherent in the §15.4
``+G`` shift inside :func:`klattwerk.model.resample.decimate`, and nothing else is
aligned, fitted, or equalized (§15.5 forbids gain fits, phase equalizers, and spectral
corrections).

Two constructions that look sharper are deliberately excluded, and the reasons are part
of the study's design record:

- A continuous-time waveform with a true jump discontinuity (for example the analytic
  pulse derivative) is not admissible: point-sampling a jump folds its ~1/f spectral tail
  into the final band at the sampling step, before any filter runs, producing an
  irreducible ~-40 dB 8x-vs-16x floor no decimator can remove. The model itself never
  samples a jump — §7.2's closure discontinuity is in the derivative, and the sharpening
  to ~1/f happens in discrete time after sampling (§8.1).
- Rate-dependent processing (for example the §8.1 radiation first difference at each
  ``fs_os``) must not sit inside the compared pipelines: ``1 - z^-1`` carries a half
  oversampled-sample group delay, which differs between factors by ``(T_8 - T_16)/2 ≈
  0.65 us`` and would contribute ``2*pi*f*dt`` phase error (~-48 dB at 1 kHz) that swamps
  the resampling kernel being measured here. That observation is reported to the
  coordinator as a hazard for the eventual §15.5 render-level comparison.

The alias study measures the residual folded energy directly: the decimated output of a
periodic source is a line spectrum, so a least-squares line fit separates source
harmonics from folded alias lines exactly. F0 is chosen coprime with the sample rate so
folded lines never coincide with source harmonics. Decimator stopband leakage lines
(harmonics between ``fs/2`` and ``fs_os/2``) are omitted from the fit: they are bounded
by the measured >= 104 dB attenuation at ~1e-9 amplitude each (< -160 dB total energy),
three decades below the fitted sampling-fold clusters around multiples of ``fs_os``.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from klattwerk.model import resample
from klattwerk.model.constants import (
    DECIMATOR_GROUP_DELAY_SAMPLES,
    DECIMATOR_PASSBAND_EDGE,
    DECIMATOR_PASSBAND_RIPPLE_DB,
    DECIMATOR_STOPBAND_ATTENUATION_DB,
    DECIMATOR_STOPBAND_EDGE,
    DECIMATOR_TAP_COUNT,
    DEFAULT_SAMPLE_RATE_HZ,
    GLOTTAL_PULSE_NORMALIZATION,
    SUPPORTED_OVERSAMPLE_FACTORS,
)
from klattwerk.model.errors import ModelError, ModelErrorCode

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ARTIFACT_DIR = _REPO_ROOT / "fixtures" / "golden" / "decimator"

_FS = DEFAULT_SAMPLE_RATE_HZ

# Validation-profile thresholds (plan §11.7, ADR-003 "Required tests and evidence").
# These are aliasing/convergence-suite numbers, not frozen model constants, which is why
# they do not live in klattwerk.model.constants; reported to the coordinator in case a
# profile-constants module is wanted.
_CONVERGENCE_8X_VS_16X_MAX_DB = -70.0
_ALIAS_ENERGY_MAX_DB = -80.0

# Convergence-study stress point. F0 sits far above the §11.2 safe-domain ceiling of
# 220 Hz and OQ below its 0.35 floor, so the study covers strictly harder material than
# any conforming render. 497 = 7 * 71 is coprime with 48000, so folded alias lines never
# land on source harmonics (minimum measured line separation: 23 Hz at 4x, 43 Hz at 8x
# and 16x, against a 4 Hz analysis-window resolution).
_STUDY_F0_HZ = 497.0
_STUDY_OQ = 0.25
_STUDY_N_OUT = 24000  # 0.5 s at 48 kHz
# Declared edge trim for the convergence comparison (§15.5 allows trimming the declared
# edge region): 2400 base-rate samples (50 ms) at each end, ~35x the decimator's
# +-G/M ~ 68-sample base-rate support. Nothing else is trimmed.
_STUDY_TRIM = 2400
# Alias-study analysis window: 0.25 s inside the trimmed region.
_ALIAS_WINDOW = (2400, 14400)
# Sampling-fold images around m * fs_os fitted by the alias study. Pulse-train harmonic
# amplitudes fall as 1/k^2, so per-image energy falls as image^-4; images beyond the
# fourth carry < 0.5 % of the first image's energy.
_ALIAS_IMAGE_COUNT = 4


# --- independent reference helpers ------------------------------------------------------


def _reference_dft(taps: np.ndarray, freqs_cycles: np.ndarray) -> np.ndarray:
    """Directly evaluated DFT of a tap vector, written here as the independent referee.

    Parameters
    ----------
    taps
        FIR coefficient vector.
    freqs_cycles
        Frequencies in cycles per (oversampled) sample.

    Returns
    -------
    numpy.ndarray
        ``H(f) = sum_n taps[n] * exp(-2j*pi*f*n)``, complex128, evaluated in chunks so
        arbitrary dense grids stay within memory.
    """
    n = np.arange(taps.size, dtype=np.float64)
    out = np.empty(freqs_cycles.size, dtype=np.complex128)
    chunk = 512
    for lo in range(0, freqs_cycles.size, chunk):
        hi = min(lo + chunk, freqs_cycles.size)
        out[lo:hi] = np.exp(-2.0j * np.pi * np.outer(freqs_cycles[lo:hi], n)) @ taps
    return out


def _glottal_pulse_train(f0_hz: float, open_quotient: float, n: int, fs_os: float) -> np.ndarray:
    """Sample the continuous-time KLGLOTT88 pulse train analytically at ``fs_os``.

    The phase ``f0 * k / fs_os`` is evaluated so that coincident sample instants across
    oversampling factors (powers of two apart) produce bit-identical values: scaling by
    an exact power of two changes neither ``f0 * k`` nor the quotient's rounding.

    Parameters
    ----------
    f0_hz
        Fundamental frequency of the pulse train.
    open_quotient
        Open fraction of each cycle; the pulse is nonzero for phase in ``[0, OQ)``.
    n
        Number of samples to generate.
    fs_os
        Oversampled rate the waveform is sampled at.

    Returns
    -------
    numpy.ndarray
        ``u(phi) = (27/4) * (x^2 - x^3)`` with ``x = phi/OQ`` on the open phase, zero on
        the closed phase (model-v1 §7.2).
    """
    phi = (f0_hz * np.arange(n, dtype=np.float64)) / fs_os
    phi -= np.floor(phi)
    x = phi / open_quotient
    return np.where(x < 1.0, GLOTTAL_PULSE_NORMALIZATION * (x * x - x * x * x), 0.0)


def _brute_force_output_count(n_oversampled: int, factor: int, group_delay: int) -> int:
    """Count outputs by walking the §15.4 formula's index bound directly."""
    count = 0
    while count * factor + group_delay <= n_oversampled - 1:
        count += 1
    return count


def _fit_line_powers(
    y: np.ndarray, times_s: np.ndarray, freqs_hz: np.ndarray
) -> tuple[np.ndarray, float]:
    """Least-squares line-spectrum decomposition of a steady periodic signal.

    Parameters
    ----------
    y
        Signal segment.
    times_s
        Sample times of ``y`` in seconds.
    freqs_hz
        Line frequencies to fit. A DC column is always included.

    Returns
    -------
    tuple[numpy.ndarray, float]
        Per-line mean-square powers ``(a^2 + b^2)/2`` in ``freqs_hz`` order, and the
        mean-square power of the fit residual.
    """
    columns = [np.ones(times_s.size)]
    for f in freqs_hz:
        w = 2.0 * np.pi * f * times_s
        columns.append(np.cos(w))
        columns.append(np.sin(w))
    design = np.stack(columns, axis=1)
    coeffs = np.linalg.solve(design.T @ design, design.T @ y)
    residual = y - design @ coeffs
    pairs = coeffs[1:].reshape(-1, 2)
    powers = 0.5 * (pairs[:, 0] ** 2 + pairs[:, 1] ** 2)
    return powers, float(np.mean(residual**2))


def _alias_line_frequencies(factor: int) -> np.ndarray:
    """Folded in-band positions of study harmonics aliased by sampling at ``factor``.

    Harmonics within the measurement band of a multiple of ``fs_os`` fold straight into
    the decimator passband with no attenuation; because ``fs_os = factor * fs``, their
    decimated position equals their sampling-folded position.
    """
    band_top_hz = DECIMATOR_PASSBAND_EDGE * _FS
    fs_os = _FS * factor
    lines: list[float] = []
    for image in range(1, _ALIAS_IMAGE_COUNT + 1):
        centre = image * fs_os
        k_lo = math.ceil((centre - band_top_hz) / _STUDY_F0_HZ)
        k_hi = math.floor((centre + band_top_hz) / _STUDY_F0_HZ)
        for k in range(k_lo, k_hi + 1):
            folded = abs(k * _STUDY_F0_HZ - centre)
            if 1.0 < folded <= band_top_hz:
                lines.append(folded)
    return np.asarray(lines, dtype=np.float64)


# --- fixtures ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pinned_designs() -> dict[int, resample.DecimatorDesign]:
    """The pinned decimator for every frozen oversampling factor."""
    return {factor: resample.design_decimator(factor) for factor in SUPPORTED_OVERSAMPLE_FACTORS}


@pytest.fixture(scope="module")
def study_outputs(pinned_designs: dict[int, resample.DecimatorDesign]) -> dict[int, np.ndarray]:
    """Decimated stress waveform per factor, aligned solely by the documented +G shift."""
    outputs: dict[int, np.ndarray] = {}
    for factor, design in pinned_designs.items():
        n_os = (_STUDY_N_OUT - 1) * factor + design.group_delay_samples + 1
        wave = _glottal_pulse_train(_STUDY_F0_HZ, _STUDY_OQ, n_os, float(_FS * factor))
        y = resample.decimate(wave, design)
        assert y.size == _STUDY_N_OUT, "guard-contract length violated on the study path"
        outputs[factor] = y
    return outputs


# --- taps, symmetry, and group delay ----------------------------------------------------


@pytest.mark.parametrize("factor", SUPPORTED_OVERSAMPLE_FACTORS)
def test_taps_match_frozen_constants(
    factor: int, pinned_designs: dict[int, resample.DecimatorDesign]
) -> None:
    """Tap count, oddness, group delay, dtype, and unity DC gain match model-v1 §15.2."""
    design = pinned_designs[factor]
    assert design.taps.dtype == np.float64
    assert design.taps.size == DECIMATOR_TAP_COUNT[factor]
    assert design.taps.size % 2 == 1
    assert design.group_delay_samples == DECIMATOR_GROUP_DELAY_SAMPLES[factor]
    assert design.group_delay_samples == (design.taps.size - 1) // 2
    dc_error = abs(math.fsum(design.taps.tolist()) - 1.0)
    assert dc_error <= 1e-14, f"DC gain off unity by {dc_error:.3e}"


@pytest.mark.parametrize("factor", SUPPORTED_OVERSAMPLE_FACTORS)
def test_exact_linear_phase(
    factor: int, pinned_designs: dict[int, resample.DecimatorDesign]
) -> None:
    """Taps are bit-exactly symmetric and the measured phase is linear with integer delay.

    Rotating the measured response by ``exp(+2j*pi*f*G)`` must leave a purely real
    amplitude response: that demonstrates the documented integer group delay ``G`` from
    the response itself rather than from the coefficient layout alone.
    """
    design = pinned_designs[factor]
    assert np.array_equal(design.taps, design.taps[::-1]), "taps are not exactly symmetric"

    freqs = np.linspace(0.0, DECIMATOR_PASSBAND_EDGE / factor, 2001)
    response = _reference_dft(design.taps, freqs)
    rotated = response * np.exp(2.0j * np.pi * freqs * design.group_delay_samples)
    max_imag = float(np.max(np.abs(rotated.imag)))
    assert max_imag <= 1e-12, f"phase is not exactly linear: max |Im| = {max_imag:.3e}"


# --- frequency response -----------------------------------------------------------------


@pytest.mark.parametrize("factor", SUPPORTED_OVERSAMPLE_FACTORS)
def test_passband_ripple(factor: int, pinned_designs: dict[int, resample.DecimatorDesign]) -> None:
    """Passband ripple through 0.45*fs stays within the frozen 0.01 dB requirement.

    Grid: 6001 points from DC to the passband edge, ~98 points per ripple lobe (lobe
    scale ~1/L), so ripple extrema cannot slip between grid points.
    """
    design = pinned_designs[factor]
    freqs = np.linspace(0.0, DECIMATOR_PASSBAND_EDGE / factor, 6001)
    magnitude_db = 20.0 * np.log10(np.abs(_reference_dft(design.taps, freqs)))
    ripple_db = float(np.max(np.abs(magnitude_db)))
    print(
        f"[measured] M={factor}: passband ripple {ripple_db:.6e} dB "
        f"(limit {DECIMATOR_PASSBAND_RIPPLE_DB} dB)"
    )
    assert ripple_db <= DECIMATOR_PASSBAND_RIPPLE_DB, f"ripple {ripple_db:.6e} dB"


@pytest.mark.parametrize("factor", SUPPORTED_OVERSAMPLE_FACTORS)
def test_stopband_attenuation(
    factor: int, pinned_designs: dict[int, resample.DecimatorDesign]
) -> None:
    """Stopband attenuation from 0.50*fs to the oversampled Nyquist is >= 100 dB.

    Grid: 40001 points across the stopband, >= 39 points per sidelobe at M=16; the
    worst-case peak-sampling underestimate (~0.03 dB) is far below the measured margin.
    """
    design = pinned_designs[factor]
    freqs = np.linspace(DECIMATOR_STOPBAND_EDGE / factor, 0.5, 40001)
    magnitude_db = 20.0 * np.log10(np.abs(_reference_dft(design.taps, freqs)))
    attenuation_db = float(-np.max(magnitude_db))
    print(
        f"[measured] M={factor}: stopband attenuation {attenuation_db:.4f} dB "
        f"(floor {DECIMATOR_STOPBAND_ATTENUATION_DB} dB)"
    )
    assert attenuation_db >= DECIMATOR_STOPBAND_ATTENUATION_DB, f"{attenuation_db:.4f} dB"


# --- pinned artifact integrity ----------------------------------------------------------


@pytest.mark.parametrize("factor", SUPPORTED_OVERSAMPLE_FACTORS)
def test_pinned_artifact_digest_matches_index(
    factor: int, pinned_designs: dict[int, resample.DecimatorDesign]
) -> None:
    """This module's own hash of the artifact bytes agrees with index.json and the loader."""
    index = json.loads((_ARTIFACT_DIR / "index.json").read_text(encoding="utf-8"))
    entry = index["entries"][str(factor)]
    artifact_bytes = (_ARTIFACT_DIR / entry["file"]).read_bytes()
    assert len(artifact_bytes) == 8 * DECIMATOR_TAP_COUNT[factor]
    my_digest = hashlib.sha256(artifact_bytes).hexdigest()
    assert my_digest == entry["sha256"]
    assert pinned_designs[factor].sha256 == my_digest
    assert entry["tap_count"] == DECIMATOR_TAP_COUNT[factor]
    assert entry["group_delay_samples"] == DECIMATOR_GROUP_DELAY_SAMPLES[factor]


def test_corrupted_artifact_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A tampered or truncated artifact raises DECIMATOR_COEFFICIENT_MISMATCH, never loads."""
    index = json.loads((_ARTIFACT_DIR / "index.json").read_text(encoding="utf-8"))
    shutil.copy(_ARTIFACT_DIR / "index.json", tmp_path / "index.json")
    for factor in SUPPORTED_OVERSAMPLE_FACTORS:
        shutil.copy(_ARTIFACT_DIR / index["entries"][str(factor)]["file"], tmp_path)

    flipped = tmp_path / index["entries"]["8"]["file"]
    tampered = bytearray(flipped.read_bytes())
    tampered[-1] ^= 0x01
    flipped.write_bytes(bytes(tampered))

    truncated = tmp_path / index["entries"]["4"]["file"]
    truncated.write_bytes(truncated.read_bytes()[:-8])

    monkeypatch.setattr(resample, "_ARTIFACT_DIR", tmp_path)
    monkeypatch.setattr(resample, "_INDEX_PATH", tmp_path / "index.json")

    with pytest.raises(ModelError) as flipped_exc:
        resample.design_decimator(8)
    assert flipped_exc.value.code is ModelErrorCode.DECIMATOR_COEFFICIENT_MISMATCH

    with pytest.raises(ModelError) as truncated_exc:
        resample.design_decimator(4)
    assert truncated_exc.value.code is ModelErrorCode.DECIMATOR_COEFFICIENT_MISMATCH

    intact = resample.design_decimator(16)
    assert intact.taps.size == DECIMATOR_TAP_COUNT[16]


@pytest.mark.parametrize("factor", SUPPORTED_OVERSAMPLE_FACTORS)
def test_fresh_design_obeys_platform_policy(
    factor: int,
    pinned_designs: dict[int, resample.DecimatorDesign],
    reference_build: bool,
) -> None:
    """Run the exact drift detector only where exact design bytes are contractual.

    When a NumPy or SciPy upgrade moves ``sinc`` or the ``I0`` Bessel implementation,
    the reference build fails and a human decides what to do (model-v1 §15.3, ADR-003).
    Other supported platforms use the checked-in taps and prove a fresh design remains
    numerically equivalent without falsely claiming cross-platform transcendental bytes.
    """
    pinned = pinned_designs[factor]
    fresh = resample.design_decimator_from_spec(factor)
    assert fresh.group_delay_samples == pinned.group_delay_samples
    if reference_build:
        assert fresh.sha256 == pinned.sha256, (
            "regenerated Kaiser design no longer matches the pinned artifact: a dependency "
            "upgrade has moved the design math; escalate rather than re-pin silently"
        )
        assert np.array_equal(fresh.taps, pinned.taps)
    else:
        assert fresh.taps.size == pinned.taps.size
        assert np.array_equal(fresh.taps, fresh.taps[::-1])
        assert abs(math.fsum(fresh.taps.tolist()) - 1.0) <= 1e-14
        assert float(np.max(np.abs(fresh.taps - pinned.taps))) <= 1e-12


# --- decimation semantics ---------------------------------------------------------------


@pytest.mark.parametrize("factor", SUPPORTED_OVERSAMPLE_FACTORS)
def test_decimate_matches_independent_convolution(
    factor: int, pinned_designs: dict[int, resample.DecimatorDesign]
) -> None:
    """`decimate` equals the §15.4 formula evaluated by numpy.convolve as outside referee.

    ``periodic[n] = sum_i h[i] * x[n*M + G - i]`` is a full convolution sampled at
    ``n*M + G``, so ``np.convolve(x, h)[G::M]`` is an independent realization of the
    same normative formula.
    """
    design = pinned_designs[factor]
    rng = np.random.default_rng(0x5EED0801)
    x = rng.standard_normal(9000)
    y = resample.decimate(x, design)
    reference = np.convolve(x, design.taps)[design.group_delay_samples :: factor][: y.size]
    max_diff = float(np.max(np.abs(y - reference)))
    assert max_diff <= 1e-12, f"decimate deviates from the normative formula by {max_diff:.3e}"


@pytest.mark.parametrize("factor", SUPPORTED_OVERSAMPLE_FACTORS)
def test_output_length_matches_documented_formula(
    factor: int, pinned_designs: dict[int, resample.DecimatorDesign]
) -> None:
    """`decimated_length` and `decimate` agree with a brute-force count of the §15.4 bound."""
    design = pinned_designs[factor]
    g = design.group_delay_samples
    m = factor
    cases = [0, 1, g - 1, g, g + 1, g + 2, g + m, g + m + 1, g + 7 * m + 3, (37 - 1) * m + g + 1]
    for n_os in cases:
        expected = _brute_force_output_count(n_os, m, g)
        assert resample.decimated_length(n_os, m) == expected, f"n_os={n_os}"
    # The guard contract inverse: exactly N outputs from (N-1)*M + G + 1 inputs.
    assert resample.decimated_length((37 - 1) * m + g + 1, m) == 37
    for n_os in (g, g + 1, g + 5 * m + 2):
        out = resample.decimate(np.zeros(n_os), design)
        assert out.size == _brute_force_output_count(n_os, m, g)


@pytest.mark.parametrize("factor", SUPPORTED_OVERSAMPLE_FACTORS)
def test_bandlimited_signal_is_reproduced(
    factor: int, pinned_designs: dict[int, resample.DecimatorDesign]
) -> None:
    """Decimating a signal band-limited well below the final Nyquist reproduces it.

    A five-tone signal up to 0.40*fs, generated analytically at ``fs_os``, must come
    back as its analytic base-rate samples after the documented ``+G`` alignment alone.
    Tolerance: relative RMS <= 5e-6 (measured 3.1e-7 / 6.6e-7 / 7.2e-7 at M=4/8/16;
    the frozen 0.01 dB ripple requirement alone would admit 1.2e-3, so this is ~240x
    tighter), max absolute error <= 1e-5 against unit-order tones (measured <= 1.8e-6).
    The comparison starts at the first output whose tap window holds only real samples,
    so the declared onset pre-ring (§15.4) is not silently blended into the tolerance.
    """
    design = pinned_designs[factor]
    tones_hz = (700.3, 3203.7, 9587.1, 15111.9, 19207.3)
    amplitudes = (1.0, 0.7, 0.5, 0.4, 0.3)
    phases = (0.1, 1.3, 2.9, 4.1, 5.3)
    n_out = 4000
    g = design.group_delay_samples
    fs_os = float(_FS * factor)

    n_os = (n_out - 1) * factor + g + 1
    t_os = np.arange(n_os, dtype=np.float64) / fs_os
    x = np.zeros(n_os)
    for amp, f, ph in zip(amplitudes, tones_hz, phases, strict=True):
        x += amp * np.sin(2.0 * np.pi * f * t_os + ph)
    y = resample.decimate(x, design)

    first_full = math.ceil(g / factor) + 1
    t_base = np.arange(first_full, n_out, dtype=np.float64) / _FS
    reference = np.zeros(t_base.size)
    for amp, f, ph in zip(amplitudes, tones_hz, phases, strict=True):
        reference += amp * np.sin(2.0 * np.pi * f * t_base + ph)

    error = y[first_full:] - reference
    rel_rms = float(np.sqrt(np.mean(error**2) / np.mean(reference**2)))
    max_abs = float(np.max(np.abs(error)))
    print(f"[measured] M={factor}: reconstruction rel RMS {rel_rms:.3e}, max abs {max_abs:.3e}")
    assert rel_rms <= 5e-6, f"relative RMS reconstruction error {rel_rms:.3e}"
    assert max_abs <= 1e-5, f"max absolute reconstruction error {max_abs:.3e}"


# --- convergence study ------------------------------------------------------------------


def test_oversampling_convergence_8x_vs_16x(study_outputs: dict[int, np.ndarray]) -> None:
    """8x converges to the 16x reference within -70 dB; 4x is measured for the record.

    Normalized relative RMS difference over the declared analysis region, with the
    §15.4 ``+G`` shift as the only alignment — no gain fit, no phase equalizer, no
    spectral correction (§15.5, plan §11.7). Measured at the frozen stress point:
    8x vs 16x = -86.4 dB, 4x vs 16x = -74.0 dB; the ~12 dB step per factor doubling is
    the expected fourth-order fall of sampling-fold energy and is asserted as ordering.
    """
    lo, hi = _STUDY_TRIM, _STUDY_N_OUT - _STUDY_TRIM
    reference = study_outputs[16][lo:hi]
    reference_rms = float(np.sqrt(np.mean(reference**2)))
    diff_db: dict[int, float] = {}
    for factor in (4, 8):
        delta = study_outputs[factor][lo:hi] - reference
        diff_db[factor] = float(20.0 * np.log10(np.sqrt(np.mean(delta**2)) / reference_rms))
    print(
        f"[measured] convergence vs 16x reference at f0={_STUDY_F0_HZ} Hz, "
        f"OQ={_STUDY_OQ}: 8x {diff_db[8]:+.2f} dB, 4x {diff_db[4]:+.2f} dB "
        f"(threshold {_CONVERGENCE_8X_VS_16X_MAX_DB} dB applies to 8x)"
    )
    assert diff_db[8] <= _CONVERGENCE_8X_VS_16X_MAX_DB, (
        f"8x vs 16x normalized relative RMS {diff_db[8]:+.2f} dB exceeds "
        f"{_CONVERGENCE_8X_VS_16X_MAX_DB} dB"
    )
    assert diff_db[4] > diff_db[8], (
        "4x should converge more slowly than 8x; if not, the study is not measuring "
        f"the oversampling machinery (4x {diff_db[4]:+.2f} dB, 8x {diff_db[8]:+.2f} dB)"
    )


def test_residual_folded_alias_energy(study_outputs: dict[int, np.ndarray]) -> None:
    """Folded alias energy in the declared band is <= -80 dB at the 8x default.

    The declared measurement band is the decimator passband [0, 0.45*fs]. Source energy
    is the fitted power of the in-band harmonics; alias energy is the fitted power of
    the sampling-fold lines around multiples of ``fs_os``. Measured at the stress point:
    -73.3 dB at 4x, -85.5 dB at 8x, -97.6 dB at 16x — the 4x figure failing the -80 dB
    bar is the concrete reason 4x is development-only (ADR-003), and the monotone ladder
    is asserted.
    """
    lo, hi = _ALIAS_WINDOW
    times_s = np.arange(lo, hi, dtype=np.float64) / _FS
    band_top_hz = DECIMATOR_PASSBAND_EDGE * _FS
    n_primary_in_band = int(math.floor(band_top_hz / _STUDY_F0_HZ))
    n_primary_total = int(math.floor((_FS / 2) / _STUDY_F0_HZ))
    primary_hz = _STUDY_F0_HZ * np.arange(1, n_primary_total + 1, dtype=np.float64)

    alias_db: dict[int, float] = {}
    for factor in SUPPORTED_OVERSAMPLE_FACTORS:
        alias_hz = _alias_line_frequencies(factor)
        freqs = np.concatenate([primary_hz, alias_hz])
        min_separation = float(np.min(np.diff(np.sort(freqs))))
        assert min_separation >= 20.0, (
            f"line frequencies too close to separate ({min_separation:.1f} Hz); "
            "the study F0 no longer keeps alias lines off the harmonics"
        )
        powers, residual_power = _fit_line_powers(study_outputs[factor][lo:hi], times_s, freqs)
        source_power = float(np.sum(powers[:n_primary_in_band]))
        alias_power = float(np.sum(powers[n_primary_total:]))
        assert residual_power <= 0.25 * alias_power, (
            "line fit left more unexplained power than the alias estimate itself "
            f"(residual {residual_power:.3e}, alias {alias_power:.3e}); the alias "
            "measurement cannot be trusted"
        )
        alias_db[factor] = float(10.0 * np.log10(alias_power / source_power))

    print(
        f"[measured] folded alias energy in [0, {band_top_hz:.0f}] Hz relative to "
        f"in-band source energy: 4x {alias_db[4]:+.2f} dB, 8x {alias_db[8]:+.2f} dB, "
        f"16x {alias_db[16]:+.2f} dB (threshold {_ALIAS_ENERGY_MAX_DB} dB at 8x)"
    )
    assert alias_db[8] <= _ALIAS_ENERGY_MAX_DB, (
        f"8x folded alias energy {alias_db[8]:+.2f} dB exceeds {_ALIAS_ENERGY_MAX_DB} dB"
    )
    assert alias_db[16] < alias_db[8] < alias_db[4], (
        f"alias energy is not monotone in the oversampling factor: {alias_db}"
    )


# --- structured refusals ----------------------------------------------------------------


def test_unsupported_factor_and_rate_are_refused() -> None:
    """Out-of-set factors and rates raise the frozen ModelErrorCode members."""
    for call in (
        lambda: resample.design_decimator(3),
        lambda: resample.design_decimator_from_spec(5),
        lambda: resample.decimated_length(100, 7),
        lambda: resample.oversampled_rate(_FS, 2),
    ):
        with pytest.raises(ModelError) as exc:
            call()
        assert exc.value.code is ModelErrorCode.UNSUPPORTED_OVERSAMPLE_FACTOR

    with pytest.raises(ModelError) as rate_exc:
        resample.oversampled_rate(22050, 8)
    assert rate_exc.value.code is ModelErrorCode.UNSUPPORTED_SAMPLE_RATE

    assert resample.oversampled_rate(_FS, 8) == 8 * _FS


def test_decimate_rejects_non_one_dimensional_input(
    pinned_designs: dict[int, resample.DecimatorDesign],
) -> None:
    """`decimate` refuses shaped input instead of silently flattening it."""
    with pytest.raises(TypeError):
        resample.decimate(np.zeros((4, 4)), pinned_designs[8])
