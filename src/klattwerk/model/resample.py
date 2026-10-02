"""Deterministic Kaiser FIR decimation of the oversampled periodic source.

Realizes ``specs/model-v1.md`` §15 and ADR-003. The periodic source path runs at
``fs_os = M x fs`` and is brought back to the final rate by a linear-phase (symmetric,
odd-length) Kaiser-window FIR low-pass. The coefficient vector is a pinned repository
artifact rather than a run-time design:

- :func:`design_decimator_from_spec` regenerates the taps from the frozen design formula
  of model-v1 §15.2. Its output depends on the host math library's ``sinc`` and Bessel
  rounding in the last bits, which is exactly why it is not the render path.
- :func:`design_decimator` loads the checked-in coefficient artifact and verifies its
  SHA-256 against the artifact index, refusing loudly with
  :class:`~klattwerk.model.errors.ModelErrorCode` ``DECIMATOR_COEFFICIENT_MISMATCH`` on
  any disagreement (model-v1 §15.3, ADR-003). The failure is deliberate and must never be
  softened into a warning: a drifted Bessel implementation would otherwise silently
  change every render.
- :func:`decimate` applies the exact §15.4 convolution with integer group-delay
  compensation, so decimated output sample ``n`` corresponds to input time ``n / fs``
  with no fractional residue.

The pinned artifacts live in ``fixtures/golden/decimator/`` at the repository root:
one raw little-endian ``float64`` tap vector per oversampling factor, plus
``index.json`` recording each vector's SHA-256, tap count, and group delay.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import i0

from klattwerk._resources import locate_resource_dir

from .constants import (
    DECIMATOR_CUTOFF_EDGE,
    DECIMATOR_DESIGN_ATTENUATION_DB,
    DECIMATOR_GROUP_DELAY_SAMPLES,
    DECIMATOR_KAISER_BETA,
    DECIMATOR_PASSBAND_EDGE,
    DECIMATOR_STOPBAND_EDGE,
    DECIMATOR_TAP_COUNT,
    SUPPORTED_OVERSAMPLE_FACTORS,
    SUPPORTED_SAMPLE_RATES_HZ,
)
from .errors import ModelError, ModelErrorCode

__all__ = [
    "DecimatorDesign",
    "decimate",
    "decimated_length",
    "design_decimator",
    "design_decimator_from_spec",
    "oversampled_rate",
]

# Constants of the published Kaiser order estimate (model-v1 §15.2, tagged [T]:
# standard Kaiser window method). They are part of a transcribed published equation,
# cited here at the point of use; the project-owned design constants (edges, design
# attenuation, beta) live in ``constants.py``.
_KAISER_ORDER_OFFSET_DB: float = 7.95
_KAISER_ORDER_WIDTH_FACTOR: float = 2.285

#: Pinned coefficient artifacts (model-v1 §15.3), included in installed wheels.
_ARTIFACT_DIR: Path = locate_resource_dir("fixtures/golden/decimator")
_INDEX_PATH: Path = _ARTIFACT_DIR / "index.json"


@dataclass(frozen=True)
class DecimatorDesign:
    """A realized decimator for one oversampling factor.

    Attributes
    ----------
    factor
        Oversampling factor ``M`` the filter decimates by.
    taps
        Coefficient vector ``h``, ``float64``, length
        ``constants.DECIMATOR_TAP_COUNT[factor]`` (odd, symmetric). The array is marked
        read-only: these coefficients are frozen model semantics.
    group_delay_samples
        Integer group delay ``G = (L - 1) / 2`` in oversampled samples, equal to
        ``constants.DECIMATOR_GROUP_DELAY_SAMPLES[factor]``.
    sha256
        Hex SHA-256 digest of the taps serialized as raw little-endian ``float64``
        bytes — the exact content of the pinned artifact file.
    """

    factor: int
    taps: np.ndarray
    group_delay_samples: int
    sha256: str


def _require_supported_factor(factor: int) -> None:
    """Reject any oversampling factor outside the frozen model set."""
    if factor not in SUPPORTED_OVERSAMPLE_FACTORS:
        raise ModelError(
            ModelErrorCode.UNSUPPORTED_OVERSAMPLE_FACTOR,
            "oversample factor is not one of the frozen cascade-klatt-v1 factors",
            {"factor": factor, "supported": list(SUPPORTED_OVERSAMPLE_FACTORS)},
        )


def _taps_digest(taps: np.ndarray) -> str:
    """SHA-256 hex digest of a tap vector as raw little-endian float64 bytes."""
    return hashlib.sha256(taps.astype("<f8").tobytes()).hexdigest()


def _tap_count_from_order_estimate(factor: int) -> int:
    """Frozen Kaiser order estimate of model-v1 §15.2, forced to odd length.

    ``L0 = ceil((A_design - 7.95) / (2.285 * 2 * pi * (f_s - f_p))) + 1`` with the band
    edges in oversampled cycles/sample, then ``L = L0`` if odd else ``L0 + 1``.
    """
    passband_edge = DECIMATOR_PASSBAND_EDGE / factor
    stopband_edge = DECIMATOR_STOPBAND_EDGE / factor
    transition_width = stopband_edge - passband_edge
    numerator = DECIMATOR_DESIGN_ATTENUATION_DB - _KAISER_ORDER_OFFSET_DB
    denominator = _KAISER_ORDER_WIDTH_FACTOR * 2.0 * math.pi * transition_width
    tap_count = math.ceil(numerator / denominator) + 1
    return tap_count if tap_count % 2 == 1 else tap_count + 1


def design_decimator_from_spec(factor: int) -> DecimatorDesign:
    """Regenerate the decimator taps from the frozen Kaiser formula (model-v1 §15.2).

    This is the *design* path, not the render path: ``sinc`` and the modified Bessel
    function ``I0`` are library code, so two math libraries can disagree in the last
    bits. Renders load the pinned artifact via :func:`design_decimator` instead; this
    function exists to produce that artifact once and to let tests assert that a fresh
    design still matches the checked-in vector.

    Parameters
    ----------
    factor
        Oversampling factor, one of ``constants.SUPPORTED_OVERSAMPLE_FACTORS``.

    Returns
    -------
    DecimatorDesign
        Freshly designed filter with its digest computed from the realized taps.

    Raises
    ------
    ModelError
        ``UNSUPPORTED_OVERSAMPLE_FACTOR`` for a factor outside the frozen set;
        ``DECIMATOR_COEFFICIENT_MISMATCH`` if the regenerated tap count or group delay
        disagrees with the frozen values in ``constants.py`` (a mis-transcribed design
        formula, caught before it can produce a plausible-looking wrong filter).

    Notes
    -----
    The final normalization divides by the tap sum accumulated **in ascending index
    order in f64**. That accumulation order is normative (model-v1 §15.2): it determines
    the last bits of every coefficient, and therefore the artifact digest.
    """
    _require_supported_factor(factor)
    tap_count = _tap_count_from_order_estimate(factor)
    group_delay = (tap_count - 1) // 2
    expected_tap_count = DECIMATOR_TAP_COUNT[factor]
    expected_group_delay = DECIMATOR_GROUP_DELAY_SAMPLES[factor]
    if tap_count != expected_tap_count or group_delay != expected_group_delay:
        raise ModelError(
            ModelErrorCode.DECIMATOR_COEFFICIENT_MISMATCH,
            "regenerated Kaiser design disagrees with the frozen tap count or group delay",
            {
                "factor": factor,
                "tap_count": tap_count,
                "expected_tap_count": expected_tap_count,
                "group_delay_samples": group_delay,
                "expected_group_delay_samples": expected_group_delay,
            },
        )

    cutoff = DECIMATOR_CUTOFF_EDGE / factor
    nu = np.arange(tap_count, dtype=np.float64) - float(group_delay)
    window = i0(DECIMATOR_KAISER_BETA * np.sqrt(1.0 - (nu / group_delay) ** 2))
    window /= i0(DECIMATOR_KAISER_BETA)
    raw = 2.0 * cutoff * np.sinc(2.0 * cutoff * nu) * window

    # Normative accumulation order: ascending index, plain f64 adds (model-v1 §15.2).
    # Neither pairwise summation (np.sum) nor exact summation (math.fsum) is conforming.
    total = 0.0
    for value in raw.tolist():
        total += value
    taps = raw / total
    taps.setflags(write=False)

    return DecimatorDesign(
        factor=factor,
        taps=taps,
        group_delay_samples=group_delay,
        sha256=_taps_digest(taps),
    )


def _artifact_load_failure(message: str, context: dict[str, Any]) -> ModelError:
    """Uniform refusal for any defect in the pinned coefficient artifacts."""
    return ModelError(ModelErrorCode.DECIMATOR_COEFFICIENT_MISMATCH, message, context)


def _load_artifact_index() -> dict[str, Any]:
    """Read and structurally validate ``fixtures/golden/decimator/index.json``."""
    try:
        text = _INDEX_PATH.read_text(encoding="utf-8")
    except OSError as exc:
        raise _artifact_load_failure(
            "decimator coefficient index could not be read",
            {"path": str(_INDEX_PATH), "error": str(exc)},
        ) from exc
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        raise _artifact_load_failure(
            "decimator coefficient index is not valid JSON",
            {"path": str(_INDEX_PATH), "error": str(exc)},
        ) from exc
    entries = document.get("entries") if isinstance(document, dict) else None
    if not isinstance(entries, dict):
        raise _artifact_load_failure(
            "decimator coefficient index has no 'entries' mapping",
            {"path": str(_INDEX_PATH)},
        )
    return entries


def design_decimator(factor: int) -> DecimatorDesign:
    """Load the pinned coefficient artifact for ``factor``, verifying its SHA-256.

    This is the render path (model-v1 §15.3, ADR-003). The checked-in vector is the
    normative filter; a fresh design is only a cross-check. Every verification failure
    below raises ``DECIMATOR_COEFFICIENT_MISMATCH`` — the renderer fails loudly rather
    than silently changing every render, and this must never be relaxed to a warning.

    Parameters
    ----------
    factor
        Oversampling factor, one of ``constants.SUPPORTED_OVERSAMPLE_FACTORS``.

    Returns
    -------
    DecimatorDesign
        The pinned filter. ``taps`` is read-only ``float64`` in native byte order;
        ``sha256`` is the digest that was verified against the artifact index.

    Raises
    ------
    ModelError
        ``UNSUPPORTED_OVERSAMPLE_FACTOR`` for a factor outside the frozen set;
        ``DECIMATOR_COEFFICIENT_MISMATCH`` if the index or artifact is missing or
        unreadable, if the artifact's byte length disagrees with the frozen tap count,
        if the index entry disagrees with the frozen constants, or if the artifact's
        SHA-256 does not match the recorded digest.
    """
    _require_supported_factor(factor)
    expected_tap_count = DECIMATOR_TAP_COUNT[factor]
    expected_group_delay = DECIMATOR_GROUP_DELAY_SAMPLES[factor]

    entries = _load_artifact_index()
    entry = entries.get(str(factor))
    if not isinstance(entry, dict):
        raise _artifact_load_failure(
            "decimator coefficient index has no entry for this factor",
            {"path": str(_INDEX_PATH), "factor": factor},
        )
    if (
        entry.get("tap_count") != expected_tap_count
        or entry.get("group_delay_samples") != expected_group_delay
    ):
        raise _artifact_load_failure(
            "decimator coefficient index entry disagrees with the frozen constants",
            {
                "factor": factor,
                "index_tap_count": entry.get("tap_count"),
                "expected_tap_count": expected_tap_count,
                "index_group_delay_samples": entry.get("group_delay_samples"),
                "expected_group_delay_samples": expected_group_delay,
            },
        )
    file_name = entry.get("file")
    recorded_digest = entry.get("sha256")
    if not isinstance(file_name, str) or not isinstance(recorded_digest, str):
        raise _artifact_load_failure(
            "decimator coefficient index entry is missing 'file' or 'sha256'",
            {"path": str(_INDEX_PATH), "factor": factor},
        )

    artifact_path = _ARTIFACT_DIR / file_name
    try:
        data = artifact_path.read_bytes()
    except OSError as exc:
        raise _artifact_load_failure(
            "decimator coefficient artifact could not be read",
            {"path": str(artifact_path), "factor": factor, "error": str(exc)},
        ) from exc
    if len(data) != 8 * expected_tap_count:
        raise _artifact_load_failure(
            "decimator coefficient artifact has the wrong byte length",
            {
                "path": str(artifact_path),
                "factor": factor,
                "byte_length": len(data),
                "expected_byte_length": 8 * expected_tap_count,
            },
        )
    actual_digest = hashlib.sha256(data).hexdigest()
    if actual_digest != recorded_digest:
        raise _artifact_load_failure(
            "decimator coefficient artifact SHA-256 did not verify",
            {
                "path": str(artifact_path),
                "factor": factor,
                "sha256": actual_digest,
                "expected_sha256": recorded_digest,
            },
        )

    taps = np.frombuffer(data, dtype="<f8").astype(np.float64)
    taps.setflags(write=False)
    return DecimatorDesign(
        factor=factor,
        taps=taps,
        group_delay_samples=expected_group_delay,
        sha256=actual_digest,
    )


def decimated_length(n_oversampled: int, factor: int) -> int:
    """Exact number of base-rate outputs computable from ``n_oversampled`` input samples.

    Output sample ``n`` of :func:`decimate` reads oversampled indices up to
    ``n * factor + G`` (the ``i = 0`` tap of the §15.4 convolution), so the number of
    fully defined outputs is the count of ``n >= 0`` with ``n * factor + G <=
    n_oversampled - 1``:

    ``0`` if ``n_oversampled <= G``, else ``(n_oversampled - 1 - G) // factor + 1``.

    Trailing-guard contract (model-v1 §15.4): to obtain ``N_out`` output samples, the
    caller must supply exactly ``(N_out - 1) * factor + G + 1`` oversampled samples —
    the oversampled source must extend ``G`` samples beyond the last output instant
    ``(N_out - 1) * factor``. Cycles overlapping that trailing guard are guard cycles
    (model-v1 §11.2).

    Parameters
    ----------
    n_oversampled
        Length of the oversampled input signal, in samples.
    factor
        Oversampling factor, one of ``constants.SUPPORTED_OVERSAMPLE_FACTORS``.

    Returns
    -------
    int
        Exact output length; never an approximation.

    Raises
    ------
    ModelError
        ``UNSUPPORTED_OVERSAMPLE_FACTOR`` for a factor outside the frozen set.
    """
    _require_supported_factor(factor)
    group_delay = DECIMATOR_GROUP_DELAY_SAMPLES[factor]
    if n_oversampled <= group_delay:
        return 0
    return (n_oversampled - 1 - group_delay) // factor + 1


def decimate(x: np.ndarray, design: DecimatorDesign) -> np.ndarray:
    """Decimate an oversampled signal with exact linear-phase delay compensation.

    Implements model-v1 §15.4 exactly:

    ``periodic[n] = sum_{i=0}^{L-1} h[i] * x_os[n * factor + G - i]``

    with ``x_os`` treated as zero for negative indices — silence before render start,
    not padding. The ``+ G`` shift is exact delay compensation: because ``G`` is an
    integer number of oversampled samples, output sample ``n`` corresponds to input
    time ``n / fs`` with no fractional residue, so a decimated render stays time-aligned
    with an analytically predicted event schedule.

    The per-output accumulation runs over the taps in ascending index order in f64,
    mirroring the normative summation convention of the design normalization
    (model-v1 §15.2).

    Parameters
    ----------
    x
        One-dimensional oversampled signal. Converted to ``float64`` if needed. The
        caller must supply the trailing guard documented in :func:`decimated_length`;
        indices past ``len(x) - 1`` are never read.
    design
        Filter from :func:`design_decimator` (render path) or
        :func:`design_decimator_from_spec` (design cross-checks only).

    Returns
    -------
    numpy.ndarray
        ``float64`` array of length ``decimated_length(len(x), design.factor)``. For the
        earliest outputs the taps reach negative indices and read zeros, so the first
        samples carry the filter's pre-ring in response to the source onset — declared
        startup behaviour that must not be masked by a fade (model-v1 §15.4).

    Raises
    ------
    ModelError
        ``UNSUPPORTED_OVERSAMPLE_FACTOR`` if ``design.factor`` is outside the frozen set.
    TypeError
        If ``x`` is not one-dimensional.
    """
    signal = np.asarray(x, dtype=np.float64)
    if signal.ndim != 1:
        raise TypeError(f"decimate expects a one-dimensional signal, got ndim={signal.ndim}")

    factor = design.factor
    group_delay = design.group_delay_samples
    n_out = decimated_length(signal.size, factor)
    if n_out == 0:
        return np.zeros(0, dtype=np.float64)

    # Prepend G zeros so tap index i reads padded[n*factor + 2G - i]; the deepest
    # reach of the convolution is x_os[n*factor + G - (L-1)] = x_os[n*factor - G],
    # which is index n*factor in the padded array — never negative.
    padded = np.concatenate([np.zeros(group_delay, dtype=np.float64), signal])
    out = np.zeros(n_out, dtype=np.float64)
    last_output_span = (n_out - 1) * factor + 1
    top = 2 * group_delay
    for i, tap in enumerate(design.taps):
        start = top - i
        out += tap * padded[start : start + last_output_span : factor]
    return out


def oversampled_rate(sample_rate_hz: int, factor: int) -> int:
    """Oversampled rate ``fs_os = factor * fs`` for a supported rate and factor.

    Parameters
    ----------
    sample_rate_hz
        Final sample rate, one of ``constants.SUPPORTED_SAMPLE_RATES_HZ``.
    factor
        Oversampling factor, one of ``constants.SUPPORTED_OVERSAMPLE_FACTORS``.

    Returns
    -------
    int
        ``sample_rate_hz * factor``, exact in integer arithmetic.

    Raises
    ------
    ModelError
        ``UNSUPPORTED_SAMPLE_RATE`` or ``UNSUPPORTED_OVERSAMPLE_FACTOR`` for values
        outside the frozen model sets.
    """
    if sample_rate_hz not in SUPPORTED_SAMPLE_RATES_HZ:
        raise ModelError(
            ModelErrorCode.UNSUPPORTED_SAMPLE_RATE,
            "sample rate is not one of the frozen cascade-klatt-v1 rates",
            {"sample_rate_hz": sample_rate_hz, "supported": list(SUPPORTED_SAMPLE_RATES_HZ)},
        )
    _require_supported_factor(factor)
    return sample_rate_hz * factor
